# SARO and SAROMM.
#
# Both SIF files append the same Fortran, `SAROFN`: one stage of a solar-plant
# model (six store-layer temperatures, three accumulated heat quantities, two
# mixing-valve controls), integrated by two classical RK4 steps over 12 h
# sample periods and driven by day-indexed weather and load data. One SIF
# stage owns eleven element values, F(1..9) and G(1..2), all functions of the
# same eleven variables and all produced by one call. Every constraint row is
# one such element plus one or two linear terms; SAROMM adds purely linear
# rows. The objective is linear in both problems.
#
# All rows go into one `VectorNonlinearOracle` whose stage values, Jacobians
# and Hessians come from the native library (`exn_saro_stages`, csrc/). This
# file decodes the SIF, reads the driving data out of the appended
# `BLOCK DATA SARCOM`, and assembles rows and sparsity patterns.
#
# Two properties of the reference matter when comparing against it. `SREQ`
# copies the driving data into implicitly typed scalars, which are single
# precision, so the tables here are stored Float32-rounded; with that rounding
# `cons` matches the Fortran to the last bit. And the SIF supplies no second
# derivatives, so CUTEst's Hessian is identically zero; `test/native_verify.jl`
# checks ours against a central difference of CUTEst's Jacobian instead.

# ---------------------------------------------------------------------------
# The per-day driving data (COMMON /SARDAT/, filled by BLOCK DATA SARCOM)

"""
    SAROTables

The eleven day-indexed driving signals of the S\"ar\"o model, one entry per
communication point (366 of them): ambient temperature `ta`, space-heating
return temperature `trsh`, heating power `psh`, the cubic coefficients
`h0..h3` of collector heat and `op0..op3` of collector mass flow.

Values are stored Float32-rounded, because `SREQ` assigns them to implicitly
typed (single precision) scalars -- see the header.
"""
struct SAROTables
    ta::Vector{Float64}
    trsh::Vector{Float64}
    psh::Vector{Float64}
    h0::Vector{Float64}
    h1::Vector{Float64}
    h2::Vector{Float64}
    h3::Vector{Float64}
    op0::Vector{Float64}
    op1::Vector{Float64}
    op2::Vector{Float64}
    op3::Vector{Float64}
end

# TA/TRSH/... are stored in COMMON as four consecutive chunks of 108, 108, 108
# and 42 entries; the names in BLOCK DATA are the chunks, the names in SREQ are
# the whole 366-long arrays.
const _SARO_CHUNKS = ("1", "2", "3", "4")

"Parse every `DATA name/.../` initializer out of `BLOCK DATA SARCOM`."
function _saro_data_statements(text::AbstractString)
    i = findfirst("BLOCK DATA SARCOM", text)
    i === nothing && error("SARO: no BLOCK DATA SARCOM in the SIF file")
    body = text[first(i):end]
    j = findfirst(r"\n {6}END\b", body)
    j === nothing && error("SARO: BLOCK DATA SARCOM is not terminated")
    body = body[1:first(j)]
    # drop comment lines, then drop Fortran columns 1-6 (label + continuation
    # mark) so the statements join into one stream
    buf = IOBuffer()
    for ln in eachsplit(body, '\n')
        (isempty(ln) || ln[1] == 'C' || ln[1] == 'c' || ln[1] == '*') && continue
        print(buf, length(ln) > 6 ? ln[7:end] : "")
    end
    joined = String(take!(buf))
    out = Dict{String,Vector{Float64}}()
    for m in eachmatch(r"DATA\s+([A-Z0-9]+)/([^/]+)/", joined)
        vals = Float64[]
        for tok in eachsplit(m.captures[2], ',')
            s = strip(tok)
            isempty(s) && continue
            push!(vals, parse(Float64, replace(s, 'D' => 'e', 'd' => 'e')))
        end
        out[m.captures[1]] = vals
    end
    return out
end

"""
    saro_tables(path) -> SAROTables

Read the `BLOCK DATA SARCOM` driving data appended to a SARO/SAROMM SIF file.

The four 108/108/108/42-long COMMON chunks of each signal are concatenated into
one 366-long vector and rounded through Float32, matching the implicit single
precision of the scalars `SREQ` copies them into.
"""
function saro_tables(path::AbstractString)
    d = _saro_data_statements(read(path, String))
    get1 = function (stem)
        v = Float64[]
        for ch in _SARO_CHUNKS
            k = stem * ch
            haskey(d, k) || error("SARO: BLOCK DATA has no array $k")
            append!(v, d[k])
        end
        length(v) == 366 || error("SARO: $stem has $(length(v)) entries, expected 366")
        # the Fortran rounds each value to single precision on assignment
        return Float64[Float64(Float32(z)) for z in v]
    end
    return SAROTables(get1("TA"), get1("TRSH"), get1("PSH"),
                      get1("H0"), get1("H1"), get1("H2"), get1("H3"),
                      get1("OP0"), get1("OP1"), get1("OP2"), get1("OP3"))
end

const _SARO_TABLE_CACHE = Dict{String,SAROTables}()
_saro_tables_cached(path::AbstractString) =
    get!(() -> saro_tables(path), _SARO_TABLE_CACHE, abspath(path))

"""
    saro_stage_data(tab, k, T) -> (da, db)

The two 11-tuples of driving data `SREQ` sees during SIF stage `k`, in the
order `(ta, trsh, psh, h0, h1, h2, h3, op0, op1, op2, op3)`.

`SRFG` splits a stage into two 12 h sample periods, `KK = 2(k-1)+1` and
`KK+1`, which both map to day `K = (KK-1) >> 1 + 1 = k`. The collector terms
are applied in the FIRST period only, at twice their daily mean (`H0 =
2*H0S(K)` when `2*(K-1) == KK-1`, zero otherwise), so `da` carries them and
`db` zeros them. Doubling is exact in binary, so it commutes with the stored
Float32 rounding.
"""
function saro_stage_data(tab::SAROTables, k::Int, ::Type{T}) where {T}
    ta, trsh, psh = T(tab.ta[k]), T(tab.trsh[k]), T(tab.psh[k])
    two = T(2)
    da = (ta, trsh, psh,
          two * T(tab.h0[k]), two * T(tab.h1[k]), two * T(tab.h2[k]), two * T(tab.h3[k]),
          two * T(tab.op0[k]), two * T(tab.op1[k]), two * T(tab.op2[k]), two * T(tab.op3[k]))
    z = zero(T)
    db = (ta, trsh, psh, z, z, z, z, z, z, z, z)
    return da, db
end

# ---------------------------------------------------------------------------
# Assembly: reading the SIF structure and wiring the oracle

"The eleven elemental variables of FTYPE/GTYPE, in SIF declaration order."
const SARO_EVARS = (:X1, :X2, :X3, :X4, :X5, :X6, :X7, :X8, :X9, :U1, :U2)

"""
    SAROStage

One SIF stage: the day index `k`, where its eleven variables live, and which
constraint row (if any) consumes each of the eleven element slots. A zero in
`rows` means the SIF never asks for that slot.
"""
struct SAROStage
    k::Int
    idx::NTuple{11,Int}
    rows::NTuple{11,Int}
end

"""
    saro_stages(P) -> (Vector{SAROStage}, connames, objterms)

Group the deferred FTYPE/GTYPE elements of a `sif_decode(...; external =
:defer)` problem by their `RK` parameter.

Every such element must have weight 1 in its row and `RIDX` in 1..9 (FTYPE) or
1..2 (GTYPE); elements sharing an `RK` must agree on their variable map, which
is what makes one stage evaluation serve all its rows. Anything else means the
SIF structure changed and is an error rather than a silent approximation.
"""
function saro_stages(P)
    connames = [g for g in P.grouporder if P.groups[g].kind != 'N']
    rowof = Dict(g => i for (i, g) in enumerate(connames))

    byk = Dict{Int,Tuple{NTuple{11,Int},Vector{Int}}}()
    order = Int[]
    for gn in connames
        g = P.groups[gn]
        length(g.elems) <= 1 ||
            error("SARO: row $gn holds $(length(g.elems)) elements; expected 0 or 1")
        isempty(g.elems) && continue
        en, wt = g.elems[1]
        wt == 1.0 || error("SARO: row $gn weights its element by $wt; expected 1")
        e = P.elements[en]
        et = isempty(e.etype) ? "" : e.etype
        base = et == "FTYPE" ? 0 : et == "GTYPE" ? 9 :
               error("SARO: element $en has unexpected type $et")
        ridx = Int(e.parvals[:RIDX])
        lim = base == 0 ? 9 : 2
        1 <= ridx <= lim || error("SARO: element $en has RIDX = $ridx, out of 1:$lim")
        k = Int(e.parvals[:RK])
        idx = ntuple(j -> e.varmap[SARO_EVARS[j]], Val(11))
        if haskey(byk, k)
            idx0, slots = byk[k]
            idx0 == idx || error("SARO: elements of stage $k disagree on their " *
                                 "variable map ($idx0 vs $idx)")
        else
            byk[k] = (idx, zeros(Int, 11))
            push!(order, k)
        end
        slots = byk[k][2]
        slot = base + ridx
        slots[slot] == 0 ||
            error("SARO: stage $k has two elements for slot $slot")
        slots[slot] = rowof[gn]
    end

    stages = [SAROStage(k, byk[k][1], ntuple(s -> byk[k][2][s], Val(11))) for k in order]

    # the objective: linear in both problems
    objterms = Tuple{Int,Float64}[]
    for gn in P.grouporder
        g = P.groups[gn]
        g.kind == 'N' || continue
        isempty(g.elems) ||
            error("SARO: objective group $gn has nonlinear elements")
        g.constant == 0.0 ||
            error("SARO: objective group $gn has constant $(g.constant)")
        g.scale == 1.0 || error("SARO: objective group $gn is scaled by $(g.scale)")
        for (j, a) in g.lin
            push!(objterms, (j, a))
        end
    end
    return stages, connames, objterms
end

"""
    saro_oracle_model(name; T = Float64, backend = nothing) -> ExaModel

Build SARO or SAROMM with its constraints evaluated by the native library.

All rows go into one `VectorNonlinearOracle` in SIF group order, so row `i` is
`sif_constraint_names(name)[i]`; each row's linear terms are added inside the
oracle, and the linear objective is an ordinary ExaModels expression. The
oracle adapts (`adapt = Val(true)`), so on a device backend its callbacks run
on host copies of `x` and `y`. `T` must be `Float64`.
"""
function saro_oracle_model(name::AbstractString; T = Float64, backend = nothing)
    L = _loader()
    T === Float64 || error("$name: the native library evaluates in Float64")

    path = sif_problem_path(name)
    P = ExaModelsSIF.sif_decode(path; external = :defer)
    for (tname, fn) in P.external_types
        (tname in ("FTYPE", "GTYPE") && fn === :SAROFN) || error(
            "$name: expected deferred FTYPE/GTYPE calling SAROFN, found " *
            "$tname => $fn")
    end
    all(==(1.0), P.varscale) || error("$name: variable scaling is not supported here")

    tab = _saro_tables_cached(path)
    stages, connames, objterms = saro_stages(P)
    isempty(stages) && error("$name: no FTYPE/GTYPE elements found")

    n = length(P.varnames)
    ncon = length(connames)

    # --- row bounds and linear parts, straight from the decode
    lcon = zeros(T, ncon)
    ucon = zeros(T, ncon)
    rconst = zeros(T, ncon)
    lrow = Int[]
    lcol = Int[]
    lval = T[]
    for (i, gn) in enumerate(connames)
        g = P.groups[gn]
        g.scale == 1.0 || error("$name: row $gn is scaled by $(g.scale)")
        g.range_ === nothing || error("$name: row $gn has a range")
        # CUTEst (and ExaModelsSIF's builder) fold a group's CONSTANT into the
        # row VALUE and leave the bound at zero, so `cons(x)` is the residual.
        rconst[i] = -T(g.constant)
        if g.kind == 'E'
            lcon[i] = zero(T); ucon[i] = zero(T)
        elseif g.kind == 'G'
            lcon[i] = zero(T); ucon[i] = T(Inf)
        elseif g.kind == 'L'
            lcon[i] = T(-Inf); ucon[i] = zero(T)
        else
            error("$name: row $gn has unexpected kind $(g.kind)")
        end
        for (j, a) in g.lin
            push!(lrow, i); push!(lcol, j); push!(lval, T(a))
        end
    end
    nlin = length(lval)

    # --- stage data, materialized once
    stagedata = [saro_stage_data(tab, s.k, T) for s in stages]
    nst = length(stages)

    # --- Jacobian sparsity: the linear entries, then 11 per element row.
    # Coordinate duplicates are summed by ExaModels, so overlap would be
    # harmless; in these two problems there is none (a row's linear variable
    # is X(i,k+1) or S(i,k), never one of the stage's own eleven).
    nj = nlin + 11 * sum(count(!=(0), s.rows) for s in stages)
    jr = Vector{Int}(undef, nj)
    jc = Vector{Int}(undef, nj)
    copyto!(view(jr, 1:nlin), lrow)
    copyto!(view(jc, 1:nlin), lcol)
    let p = nlin
        for s in stages, slot in 1:11
            r = s.rows[slot]
            r == 0 && continue
            for a in 1:11
                p += 1
                jr[p] = r
                jc[p] = s.idx[a]
            end
        end
    end

    # --- Hessian sparsity: the lower triangle of each stage's 11x11 block.
    hr = Vector{Int}(undef, 66 * nst)
    hc = Vector{Int}(undef, 66 * nst)
    let p = 0
        for s in stages, a in 1:11, b in 1:a
            p += 1
            i, j = s.idx[a], s.idx[b]
            hr[p], hc[p] = max(i, j), min(i, j)
        end
    end

    # All stages in one library call: values, Jacobians or weighted Hessians (exn_saro_stages).
    sidx = Int32[s.idx[k] for k in 1:11, s in stages]
    sda = Float64[d[1][k] for k in 1:11, d in stagedata]
    sdb = Float64[d[2][k] for k in 1:11, d in stagedata]
    stagecall(xv, V, J, W, H) = _natcheck(ccall(_exn(L, :exn_saro_stages), Cint,
        (Int64, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
        nst, sidx, sda, sdb, xv, V, J, W, H), :exn_saro_stages)
    nl = length(lval)
    length(lrow) == length(lcol) == nl || error("SARO: inconsistent linear part")
    nullp = Ptr{Float64}(C_NULL)
    V = zeros(11 * nst); Jb = zeros(121 * nst); Wb = zeros(11 * nst); Hb = zeros(66 * nst)

    f! = function (cv, xv)
        Base.require_one_based_indexing(cv, xv)
        copyto!(cv, rconst)
        for p in 1:nl
            cv[lrow[p]] += lval[p] * xv[lcol[p]]
        end
        stagecall(xv, pointer(V), nullp, nullp, nullp)
        for (si, s) in enumerate(stages), slot in 1:11
            r = s.rows[slot]
            r == 0 || (cv[r] += V[11 * (si - 1) + slot])
        end
        return cv
    end

    jac! = function (vals, xv)
        Base.require_one_based_indexing(vals, xv)
        for p in eachindex(lval)
            vals[p] = lval[p]
        end
        stagecall(xv, nullp, pointer(Jb), nullp, nullp)
        p = nlin
        for (si, s) in enumerate(stages), slot in 1:11
            s.rows[slot] == 0 && continue
            for a in 1:11
                vals[p += 1] = Jb[121 * (si - 1) + 11 * (slot - 1) + a]
            end
        end
        return vals
    end

    hess! = function (vals, xv, y)
        Base.require_one_based_indexing(vals, xv, y)
        for (si, s) in enumerate(stages), slot in 1:11
            r = s.rows[slot]
            Wb[11 * (si - 1) + slot] = r == 0 ? 0.0 : y[r]
        end
        stagecall(xv, nullp, nullp, pointer(Wb), pointer(Hb))
        copyto!(vals, 1, Hb, 1, 66 * nst)
        return vals
    end

    c = ExaModels.ExaCore(T; backend)
    c, x = ExaModels.add_var(c, n; start = P.x0, lvar = P.lvar, uvar = P.uvar)
    if !isempty(objterms)
        data = [(j = j, a = T(a)) for (j, a) in objterms]
        c, _ = ExaModels.add_obj(c, Base.Generator(d -> d.a * x[d.j], data))
    end
    vor = ExaModels.VectorNonlinearOracle(;
        nvar = n, ncon = ncon,
        jac_rows = jr, jac_cols = jc, hess_rows = hr, hess_cols = hc,
        lcon = lcon, ucon = ucon,
        f! = f!, jac! = jac!, hess! = hess!,
        adapt = Val(true))
    c = ExaModels.constraint(c, vor)
    return _finish_native(c)
end

"""
    saro_model(; T = Float64, backend = nothing) -> ExaModel

SARO: minimize the supplementary heat energy of the S\"ar\"o seasonal-store
solar plant over 365 stages, with the heat load bounded by `PSMAX` through the
slack variables' upper bound. See [`saro_oracle_model`](@ref).
"""
saro_model(; kwargs...) = saro_oracle_model("SARO"; kwargs...)

"""
    saromm_model(; T = Float64, backend = nothing) -> ExaModel

SAROMM: the min-max reformulation of [`saro_model`](@ref) -- minimize the
maximal supplementary heat load instead of bounding it. Same Fortran, same
elements; the extra `PSM` variables and the `FPSM`/`GPSM` rows are linear.
"""
saromm_model(; kwargs...) = saro_oracle_model("SAROMM"; kwargs...)
