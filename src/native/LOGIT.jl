# AKIVA and HIELOW, and the HieLoW data reader PARKCH and STRATEC share.
#
# Both SIF files declare one objective group `LIKE` holding one element whose
# external value is Bierlaire's hierarchical (nested) logit log-likelihood,
# `SUBROUTINE HIELOW`, appended to the file together with the estimation sample
# as Fortran `DATA` statements. AKIVA is a binary logit over 21 observations in
# 2 coefficients; HIELOW a two-level nest over 997 observations in 3.
#
# This file parses the tree and the sample out of the SIF file and builds a
# `ScalarNonlinearOracle` whose value, gradient and Hessian come from the
# native library (`exn_hielow_*`, csrc/). `test/native_verify.jl` compares the
# models against the Fortran.
#
# HIELOW writes its attributes as bare reals (`3.8712`), which Fortran loads in
# single precision, so `_hielow_float` rounds exactly those literals through
# Float32; parsed as Float64 they move the objective by about 1e-10. The
# library forms inclusive values by shifting by the maximum child utility, so
# nothing overflows; the Fortran instead clips utilities at log(1e308), which
# differs only for utilities above 709, out of reach of any sane iterate.

"""
    HieLoWData

The estimation sample and tree of one HieLoW problem, as the Fortran's `DATA`
statements declare it. Field names are the Fortran's: `arbre[i]` is node `i`'s
parent (`-1` at the root), `theta[i]` is `-1` for a leaf, `-2` for the root and
`k > 0` for a structural node scaled by `beta[k]`, `utcoef`/`utcara`/`utleng`
describe each node's elemental utility, `chosen[obs]` is the observed choice,
`caract[obs, :]` the attributes and `disp[obs, i]` the availability mask.
`children[i]` is derived from `arbre` for the inclusive-value sweep.
"""
struct HieLoWData
    nnoeud::Int
    ncoef::Int
    nobs::Int
    arbre::Vector{Int}
    theta::Vector{Int}
    utleng::Vector{Int}
    utcoef::Matrix{Int}
    utcara::Matrix{Int}
    chosen::Vector{Int}
    caract::Matrix{Float64}
    disp::Matrix{Bool}
    children::Vector{Vector{Int}}
end

# `DATA NAME(i) /v/` or `DATA NAME(i,j) /v/`, with or without space before `/`.
const _HIELOW_DATA_RE =
    r"^\s*DATA\s+([A-Z]+)\(\s*(\d+)\s*(?:,\s*(\d+)\s*)?\)\s*/\s*([^/]*?)\s*/"
# `DISP(i,j) = .FALSE.`
const _HIELOW_DISP_RE =
    r"^\s*DISP\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*=\s*\.(TRUE|FALSE)\."

"""
    _hielow_float(s) -> Float64

The value a Fortran `DATA` statement gives a `DOUBLE PRECISION` array for the
literal `s`, INCLUDING the precision loss Fortran's default typing imposes.

Three cases, and the third is the trap (see this file's header):
  * `52.9D0` -- a `D` exponent makes it a double-precision constant;
  * `26` -- an integer constant, converted to double exactly;
  * `3.8712` -- NO exponent letter, so it is a DEFAULT REAL (single precision)
    constant, rounded to `Float32` before being widened to double. AKIVA
    writes every attribute with `D0`; HIELOW writes all 5982 of them this way,
    so its sample is only single-precision accurate.
"""
function _hielow_float(s::AbstractString)
    if occursin('D', s) || occursin('d', s)
        return parse(Float64, replace(s, 'D' => 'e', 'd' => 'e'))
    end
    v = parse(Float64, s)
    # An integer constant converts to double exactly. A real constant with no
    # exponent letter is DEFAULT REAL -- single precision -- so round it.
    return any(c -> c in ('.', 'e', 'E'), s) ? Float64(Float32(v)) : v
end

"""
    hielow_parse(path) -> HieLoWData

Read the HieLoW tree and estimation sample out of the Fortran appended to a
SIF file. Only `PARAMETER`, `DATA` and the `DISP(i,j) = .FALSE.` overrides are
read; the function body is implemented in the native library.

Everything it needs is stated twice in the file (sizes in `PARAMETER`, entries
in `DATA`), so the two are cross-checked and a shortfall is an error rather
than a silently truncated sample.
"""
function hielow_parse(path::AbstractString)
    txt = read(path, String)
    par(name) = begin
        m = match(Regex("\\b" * name * "\\s*=\\s*(\\d+)"), txt)
        m === nothing && error("$path: no PARAMETER $name in the appended Fortran")
        parse(Int, m.captures[1])
    end
    nnoeud, nmaxut, nobs, ncarac, ncoef = par.(("NNOEUD", "NMAXUT", "NOBS", "NCARAC", "NCOEF"))

    arbre = zeros(Int, nnoeud)
    theta = zeros(Int, nnoeud)
    utleng = fill(-1, nnoeud)
    utcoef = zeros(Int, nnoeud, nmaxut)
    utcara = zeros(Int, nnoeud, nmaxut)
    chosen = zeros(Int, nobs)
    caract = fill(NaN, nobs, ncarac)
    disp = trues(nobs, nnoeud)          # `DATA DISP/NTOT*.TRUE./`
    seen = Dict("ARBRE" => 0, "THETA" => 0, "UTLENG" => 0, "CHOSEN" => 0, "CARACT" => 0)

    for ln in eachline(IOBuffer(txt))
        startswith(ln, "*") && continue
        m = match(_HIELOW_DATA_RE, ln)
        if m !== nothing
            name, i = m.captures[1], parse(Int, m.captures[2])
            j = m.captures[3] === nothing ? 0 : parse(Int, m.captures[3])
            v = m.captures[4]
            if name == "ARBRE"
                arbre[i] = parse(Int, v); seen[name] += 1
            elseif name == "THETA"
                theta[i] = parse(Int, v); seen[name] += 1
            elseif name == "UTLENG"
                utleng[i] = parse(Int, v); seen[name] += 1
            elseif name == "UTCOEF"
                utcoef[i, j] = parse(Int, v)
            elseif name == "UTCARA"
                utcara[i, j] = parse(Int, v)
            elseif name == "CHOSEN"
                chosen[i] = parse(Int, v); seen[name] += 1
            elseif name == "CARACT"
                caract[i, j] = _hielow_float(v); seen[name] += 1
            end
            continue
        end
        m = match(_HIELOW_DISP_RE, ln)
        m === nothing && continue
        disp[parse(Int, m.captures[1]), parse(Int, m.captures[2])] =
            m.captures[3] == "TRUE"
    end

    seen["ARBRE"] == nnoeud || error("$path: $(seen["ARBRE"]) of $nnoeud ARBRE entries")
    seen["THETA"] == nnoeud || error("$path: $(seen["THETA"]) of $nnoeud THETA entries")
    seen["UTLENG"] == nnoeud || error("$path: $(seen["UTLENG"]) of $nnoeud UTLENG entries")
    seen["CHOSEN"] == nobs || error("$path: $(seen["CHOSEN"]) of $nobs CHOSEN entries")
    seen["CARACT"] == nobs * ncarac ||
        error("$path: $(seen["CARACT"]) of $(nobs * ncarac) CARACT entries")
    any(isnan, caract) && error("$path: CARACT has holes after parsing")

    children = [Int[] for _ in 1:nnoeud]
    nroot = 0
    for i in 1:nnoeud
        if arbre[i] == -1
            nroot += 1
        else
            arbre[i] > i || error("$path: ARBRE($i) = $(arbre[i]) breaks parent > child")
            push!(children[arbre[i]], i)
        end
    end
    nroot == 1 || error("$path: $nroot roots in ARBRE")

    # Shapes the library relies on, checked rather than assumed. A non-leaf with
    # no available child would make its inclusive value log(0); the Fortran
    # would propagate -Inf, and rather than reproduce that quietly we refuse.
    for obs in 1:nobs, i in 1:nnoeud
        theta[i] == -1 && continue
        any(c -> disp[obs, c], children[i]) ||
            error("$path: node $i has no available child at observation $obs")
    end
    for obs in 1:nobs
        disp[obs, chosen[obs]] ||
            error("$path: observation $obs chose unavailable node $(chosen[obs])")
    end
    for i in 1:nnoeud
        0 <= utleng[i] <= nmaxut || error("$path: UTLENG($i) = $(utleng[i])")
        theta[i] <= ncoef || error("$path: THETA($i) = $(theta[i]) exceeds NCOEF")
    end

    return HieLoWData(nnoeud, ncoef, nobs, arbre, theta, utleng, utcoef, utcara,
                      chosen, caract, disp, children)
end

const _HIELOW_DATA_CACHE = Dict{String,HieLoWData}()

"Parsed sample for a problem name, cached: HIELOW's Fortran is ~10800 lines."
hielow_data(name::AbstractString) =
    get!(() -> hielow_parse(sif_problem_path(name)), _HIELOW_DATA_CACHE, String(name))

"""
    _hielow_native_model(name, P, d, idx, w, cst; T, backend) -> ExaModel

The model of a HieLoW problem (AKIVA, HIELOW, PARKCH, STRATEC): objective
`w * L(x[idx]) - cst`, `L` the hierarchical logit log-likelihood of the data `d`, evaluated
by the native library (exn_hielow_*), with the dense Hessian over the coefficients.
"""
function _hielow_native_model(name, P, d::HieLoWData, idx::NTuple{NC,Int}, w, cst;
                              T = Float64, backend = nothing) where {NC}
    L = _loader()
    T === Float64 || error("$name: the native library evaluates in Float64")
    A(v) = ExaModels.convert_array(v, backend)
    ar, th, ul = A(Int32.(d.arbre)), A(Int32.(d.theta)), A(Int32.(d.utleng))
    uc, ua, ch = A(Int32.(d.utcoef)), A(Int32.(d.utcara)), A(Int32.(d.chosen))
    ca, di = A(Float64.(d.caract)), A(UInt8.(d.disp))
    id32 = A(Int32[idx...])
    nn, nc, no, nm = d.nnoeud, d.ncoef, d.nobs, size(d.utcoef, 2)
    wf = Float64(w)
    hbuf = A(zeros(T, nc * (nc + 1) ÷ 2))
    hl(fn, xv, out::Ptr{Float64}) = ccall(_natfn(L, fn, xv), Cint,
        (Int64, Int64, Int64, Int64, Ptr{Int32}, Ptr{Int32}, Ptr{Int32}, Ptr{Int32}, Ptr{Int32}, Ptr{Int32},
         Ptr{Float64}, Ptr{UInt8}, Ptr{Int32}, Float64, Ptr{Float64}, Ptr{Float64}),
        nn, nc, no, nm, _natptr(ar), _natptr(th), _natptr(ul), _natptr(uc), _natptr(ua), _natptr(ch),
        _natptr(ca), _natptr(di), _natptr(id32), wf, _natptr(xv), out)
    hl(fn, xv, out::Base.RefValue{Float64}) = ccall(_natfn(L, fn, xv), Cint,
        (Int64, Int64, Int64, Int64, Ptr{Int32}, Ptr{Int32}, Ptr{Int32}, Ptr{Int32}, Ptr{Int32}, Ptr{Int32},
         Ptr{Float64}, Ptr{UInt8}, Ptr{Int32}, Float64, Ptr{Float64}, Ref{Float64}),
        nn, nc, no, nm, _natptr(ar), _natptr(th), _natptr(ul), _natptr(uc), _natptr(ua), _natptr(ch),
        _natptr(ca), _natptr(di), _natptr(id32), wf, _natptr(xv), out)

    f = xv -> (o = Ref(0.0); _natcheck(hl(:exn_hielow_obj, xv, o), :exn_hielow_obj); o[] - cst)
    grad! = (g, xv) -> (fill!(g, zero(eltype(g))); _natcheck(hl(:exn_hielow_grad, xv, _natptr(g)), :exn_hielow_grad); g)
    hess! = (vals, xv) -> (_natcheck(hl(:exn_hielow_hess, xv, _natptr(vals)), :exn_hielow_hess); vals)
    hvp! = (Hv, xv, v) -> (fill!(Hv, zero(eltype(Hv))); hess!(hbuf, xv); _nat_blockhv!(L, Hv, reshape(id32, nc, 1), hbuf, v, nc))

    n = length(P.varnames)
    hr = [max(idx[a], idx[b]) for a in 1:nc for b in 1:a]
    hc = [min(idx[a], idx[b]) for a in 1:nc for b in 1:a]
    c = ExaModels.ExaCore(T; backend)
    c, _ = ExaModels.add_var(c, n; start = P.x0, lvar = P.lvar, uvar = P.uvar)
    c = ExaModels.objective(c, ExaModels.ScalarNonlinearOracle(;
        nvar = n, f = f, grad! = grad!, hvp! = hvp!, hess! = hess!,
        hess_rows = hr, hess_cols = hc, adapt = Val(false)))
    return _finish_native(c)
end

"""
    logit_oracle_model(name; T = Float64, backend = nothing) -> ExaModel

Build AKIVA or HIELOW with its objective evaluated by the native library.

The variables and bounds come from `sif_decode(...; external = :defer)` and
the tree and sample from [`hielow_parse`](@ref). `T` must be `Float64`.
"""
function logit_oracle_model(name::AbstractString; T = Float64, backend = nothing)
    P = ExaModelsSIF.sif_decode(sif_problem_path(name); external = :defer)
    haskey(P.external_types, "LIKE") ||
        error("$name: expected a deferred LIKE element type, found " *
              "$(collect(keys(P.external_types)))")
    length(P.grouporder) == 1 ||
        error("$name: expected 1 group, found $(length(P.grouporder))")
    g = P.groups[only(P.grouporder)]
    (g.kind == 'N' && isempty(g.lin) && length(g.elems) == 1 && g.scale == 1 &&
     g.range_ === nothing) || error("$name: unexpected objective group shape")
    en, w = only(g.elems)
    e = P.elements[en]
    d = hielow_data(name)

    # BETA(i) of the Fortran is the element's i-th elemental variable B<i>.
    idx = ntuple(i -> e.varmap[Symbol(:B, i)], d.ncoef)
    length(unique(idx)) == d.ncoef ||
        error("$name: B1..B$(d.ncoef) do not map to distinct variables")

    return _hielow_native_model(name, P, d, idx, w, g.constant; T, backend)
end

"""
    akiva_model(; T = Float64, backend = nothing) -> ExaModel

AKIVA -- Ben-Akiva and Lerman's 21-observation binary logit in 2 coefficients
-- as a native `ExaModel`. See [`logit_oracle_model`](@ref).
"""
akiva_model(; kwargs...) = logit_oracle_model("AKIVA"; kwargs...)

"""
    hielow_model(; T = Float64, backend = nothing) -> ExaModel

HIELOW -- HieLoW's 997-observation two-level nested logit in 3 coefficients
(two taste coefficients and the nest scale `THE1`) -- as a native `ExaModel`.
See [`logit_oracle_model`](@ref).
"""
hielow_model(; kwargs...) = logit_oracle_model("HIELOW"; kwargs...)
