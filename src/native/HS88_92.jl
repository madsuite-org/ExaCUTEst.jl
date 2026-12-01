# HS88, HS89, HS90, HS91, HS92: Hock and Schittkowski's time-optimal heat
# conduction problems, whose constraint element is external Fortran
# (`EVAL88` ... `EVAL92`).
#
# The five SIF files differ only in the number of variables, N = 2 to 6. The
# objective, `sum x_i^2`, is decoded SIF and becomes a SIMD generator. The one
# constraint row holds a single external element whose value, gradient and
# Hessian come from the `exn_hs88_*` entry points of the native library
# (csrc/). test/native_verify.jl compares the models against the compiled
# Fortran.

# The constraint row as a VectorNonlinearOracle over the native library
# (`exn_hs88_*`). The element touches every variable, so the Jacobian row is
# dense and the Hessian block is the full lower triangle.
function _hs88_constraint!(core, ::Val{N}, idx::NTuple{N,Int}, nvar::Int,
                           w::T, cst::T, lcon::T, ucon::T) where {N,T}
    L = _loader()
    T === Float64 || error("HS88-92: the native library evaluates in Float64")
    jr = ones(Int, N)
    jc = Int[idx[k] for k in 1:N]
    nh = (N * (N + 1)) ÷ 2
    hr = Vector{Int}(undef, nh)
    hc = Vector{Int}(undef, nh)
    let q = 0
        for a in 1:N, b in 1:a
            q += 1
            i, j = idx[a], idx[b]
            hr[q], hc[q] = max(i, j), min(i, j)
        end
    end
    id32 = ExaModels.convert_array(Int32[idx...], core.backend)   # on the model's backend
    vor = ExaModels.VectorNonlinearOracle(;
        nvar = nvar, ncon = 1,
        jac_rows = jr, jac_cols = jc, hess_rows = hr, hess_cols = hc,
        lcon = T[lcon], ucon = T[ucon],
        f! = _dense_out((cv, xv) -> begin
            rc = ccall(_natfn(L, :exn_hs88_cons, xv), Cint, (Int64, Ptr{Int32}, Float64, Float64, Ptr{Float64}, Ptr{Float64}),
                       N, _natptr(id32), w, cst, _natptr(xv), _natptr(cv))
            _natcheck(rc, :exn_hs88_cons)
            cv
        end),
        jac! = _dense_out((vals, xv) -> begin
            rc = ccall(_natfn(L, :exn_hs88_jac, xv), Cint, (Int64, Ptr{Int32}, Float64, Ptr{Float64}, Ptr{Float64}),
                       N, _natptr(id32), w, _natptr(xv), _natptr(vals))
            _natcheck(rc, :exn_hs88_jac)
            vals
        end),
        hess! = _dense_out((vals, xv, y) -> begin
            rc = ccall(_natfn(L, :exn_hs88_hess, xv), Cint, (Int64, Ptr{Int32}, Float64, Ptr{Float64}, Float64, Ptr{Float64}),
                       N, _natptr(id32), w, _natptr(xv), Float64(_nat_first(y)), _natptr(vals))
            _natcheck(rc, :exn_hs88_hess)
            vals
        end),
        adapt = Val(false))
    return ExaModels.constraint(core, vor)
end

"""
    hs88_92_model(name; T = Float64, backend = nothing) -> ExaModel

Build one of HS88, HS89, HS90, HS91, HS92 with the external Fortran replaced
by the native library. `T` must be `Float64`.

The objective (`sum x_i^2`) is read out of `sif_decode(...; external =
:defer)` and emitted as a SIMD ExaModels generator; the single `G` row, whose
only content is the external element, becomes a `VectorNonlinearOracle` over
the library. The structure is checked against the decode rather than assumed, so
a changed SIF errors instead of quietly building the wrong model.
"""
function hs88_92_model(name::AbstractString; T = Float64, backend = nothing,
                      kwargs...)
    p = _hs88_92_parts(name, T)
    core = ExaModels.ExaCore(T; backend)
    core, x = ExaModels.add_var(core, p.nvar; start = p.x0,
                                lvar = p.lvar, uvar = p.uvar)
    core, _ = ExaModels.add_obj(core,
                                Base.Generator(d -> d.a * x[d.j] * x[d.j], p.odata))
    core = _hs88_constraint!(core, Val(p.nvar), p.idx, p.nvar, p.w, p.cst,
                             zero(T), T(Inf))
    return _finish_native(core; kwargs...)
end

"""
    _hs88_92_parts(name, ::Type{T}) -> NamedTuple

Decode `name`, check that it has the HS88-HS92 shape, and return what the
builder needs: `nvar`, the `x0`/`lvar`/`uvar` vectors, the objective's `SQR`
elements as `(j, a)` data for one SIMD generator, the external element's
variable indices `idx`, and the constraint row's weight `w` and folded
constant `cst`.

The structure is checked against the decode rather than assumed, so a changed
SIF errors instead of quietly building the wrong model.
"""
function _hs88_92_parts(name::AbstractString, ::Type{T}) where {T}
    P = ExaModelsSIF.sif_decode(sif_problem_path(name); external = :defer)
    length(P.external_types) == 1 && haskey(P.external_types, "H") ||
        error("$name: expected exactly one deferred element type H, found " *
              "$(collect(keys(P.external_types)))")
    nvar = length(P.varnames)

    objnames = [g for g in P.grouporder if P.groups[g].kind == 'N']
    connames = [g for g in P.grouporder if P.groups[g].kind != 'N']
    length(objnames) == 1 && length(connames) == 1 ||
        error("$name: expected 1 objective group and 1 constraint group, got " *
              "$(length(objnames)) and $(length(connames))")

    # --- objective: the decoded SQR elements, as data for one SIMD generator
    og = P.groups[objnames[1]]
    isempty(og.lin) && og.constant == 0.0 && og.range_ === nothing ||
        error("$name: objective group $(objnames[1]) is not a plain sum of elements")
    odata = NamedTuple{(:j, :a),Tuple{Int,T}}[]
    for (en, w) in og.elems
        e = P.elements[en]
        e.etype == "SQR" ||
            error("$name: objective holds a $(e.etype) element; expected SQR")
        push!(odata, (j = e.varmap[:X], a = T(w / og.scale)))
    end
    isempty(odata) && error("$name: objective group has no elements")

    # --- constraint: the external element, whose value the library supplies
    g = P.groups[connames[1]]
    g.kind == 'G' || error("$name: expected a G-type constraint, got $(g.kind)")
    g.range_ === nothing ||
        error("$name: constraint $(connames[1]) carries a range; unexpected")
    isempty(g.lin) ||
        error("$name: constraint $(connames[1]) has a linear part; unexpected")
    length(g.elems) == 1 ||
        error("$name: constraint $(connames[1]) holds $(length(g.elems)) " *
              "elements; expected exactly 1")
    en, w = g.elems[1]
    e = P.elements[en]
    e.etype == "H" || error("$name: constraint element is a $(e.etype)")
    evars = P.eltypes["H"].evars
    length(evars) == nvar ||
        error("$name: element H has $(length(evars)) elemental variables but " *
              "the problem has $nvar")
    idx = Tuple(e.varmap[v] for v in evars)

    # Same rule as ExaModelsSIF's builder: the group constant is folded into
    # the row value, and a G row is bounded below by zero.
    s = g.scale
    return (nvar = nvar, x0 = P.x0, lvar = P.lvar, uvar = P.uvar, odata = odata,
            idx = idx, w = T(w / s), cst = T(-g.constant / s))
end

"""
    hs88_model(; T = Float64, backend = nothing, kwargs...) -> ExaModel

HS88 (2 variables) through [`hs88_92_model`](@ref).
"""
hs88_model(; kwargs...) = hs88_92_model("HS88"; kwargs...)

"""
    hs89_model(; T = Float64, backend = nothing, kwargs...) -> ExaModel

HS89 (3 variables) through [`hs88_92_model`](@ref).
"""
hs89_model(; kwargs...) = hs88_92_model("HS89"; kwargs...)

"""
    hs90_model(; T = Float64, backend = nothing, kwargs...) -> ExaModel

HS90 (4 variables) through [`hs88_92_model`](@ref).
"""
hs90_model(; kwargs...) = hs88_92_model("HS90"; kwargs...)

"""
    hs91_model(; T = Float64, backend = nothing, kwargs...) -> ExaModel

HS91 (5 variables) through [`hs88_92_model`](@ref).
"""
hs91_model(; kwargs...) = hs88_92_model("HS91"; kwargs...)

"""
    hs92_model(; T = Float64, backend = nothing, kwargs...) -> ExaModel

HS92 (6 variables) through [`hs88_92_model`](@ref).
"""
hs92_model(; kwargs...) = hs88_92_model("HS92"; kwargs...)
