# CAR2 and ORBIT2.
#
# Both SIF files append the same external Fortran, `COLLOC`: one row of a
# Hermite-type collocation discretization of dX/dT = Q * FSYS(X, U, T) over an
# interval [T, T1], i.e. the defect of equation ID at the interval midpoint.
# Only FSYS differs: CAR2 (NX = 4, NU = 2) is a point mass with linear friction
# COEFRI, ORBIT2 (NX = 6, NU = 3) a low-thrust orbit transfer under
# inverse-square gravity with linearly decreasing mass.
#
# The non-external part (linear objective, SQR/PROD elements, linear terms,
# constants) stays ordinary ExaModels SIMD expressions. The COLLOC terms are
# filled by one `ExaModels.add_eval` whose values, Jacobian and Hessian come
# from the native library (`exn_colloc_*`, csrc/). `add_eval` fills rows that
# already exist, so the constraint rows keep SIF declaration order;
# `ExaModels.constraint(core, ::VectorNonlinearOracle)` would append them.
# `test/native_verify.jl` compares both models against the Fortran.
#
# Two properties of the reference matter when comparing against it.
#
# 1. The SIF supplies no second derivatives for the COLLOC element, so CUTEst's
#    Hessian omits them. `element_hessian = true` (the default) gives the true
#    Hessian; `element_hessian = false` drops the COLLOC part and reproduces
#    CUTEst's Hessian.
#
# 2. SIFdecode stores the interval endpoints TN/TN1 with 11 significant digits,
#    and `TOR = TN1 - TN` cancels, so the reference's row values differ from the
#    exact SIF values by up to about 1e-8. `ref_param_rounding = true` rounds
#    TN/TN1 the same way and reproduces the Fortran's row values to rounding.

# ------------------------------------------------------- FSYS parameters

"""
    CarODE(fric)

Parameters of CAR2's FSYS: the friction coefficient `fric` (the element
parameter COEFRI).
"""
struct CarODE{R<:Real}
    fric::R
end

"""
    OrbitODE(hm, hv, hg, hf, p32)

Parameters of ORBIT2's FSYS: the mass, velocity, gravity and thrust scalings
and the exponent 1.5 of the gravity term.
"""
struct OrbitODE{R<:Real}
    hm::R
    hv::R
    hg::R
    hf::R
    p32::R
end

"""
    orbit2_ode(T = Float64)

The ORBIT2 `FSYS` with the scaling constants the Fortran computes for itself:
earth radius 6371 km, `MU = 9.81e-3 RT²`, initial orbit `R0 = RT + 150`,
`VORB = sqrt(MU/R0)`, spacecraft mass 3000 kg, `QT = 3.333`, `VG = 3.0`,
time scale 1. Written in the Fortran's association order.
"""
function orbit2_ode(::Type{T} = Float64) where {T}
    rt = T(6371)
    mu = T(981) / T(100000) * rt * rt     # 9.81D-3 * RT * RT
    r0 = rt + T(150)
    vorb = sqrt(mu / r0)
    m0 = T(3000)
    qt = T(3333) / T(1000)
    vg = T(3)
    ts = one(T)
    hm = ts * qt / m0
    hv = ts * vorb / r0
    hg = ts * mu / (vorb * r0 * r0)       # R0 ** 2 is an integer power
    hf = ts * qt * vg / (vorb * m0)
    return OrbitODE(hm, hv, hg, hf, T(3) / T(2))
end

# ------------------------------------------------- one SIF element instance

"""
    CollocElem{NX,NU,R}

One `Ktyp` element: where its `2*NX + NU + 1` elemental variables live in the
problem's variable vector, the interval endpoints `t`/`t1`, the equation index
`id`, the constraint row it lands in and the weight (element weight divided by
the group's scale) with which it enters that row.
"""
struct CollocElem{NX,NU,R<:Real}
    xi::NTuple{NX,Int}
    xf::NTuple{NX,Int}
    uv::NTuple{NU,Int}
    qv::Int
    t::R
    t1::R
    id::Int
    row::Int
    w::R
end

"The global index of this element's `k`-th local variable slot."
@inline function collocvar(e::CollocElem{NX,NU}, k::Int) where {NX,NU}
    k <= NX && return e.xi[k]
    k <= 2NX && return e.xf[k-NX]
    k <= 2NX + NU && return e.uv[k-2NX]
    return e.qv
end

# ------------------------------------------------------------------ assembly

"""
    _colloc_par(v, ref_rounding)

An interval endpoint as the element function should see it: the SIF's exact
value, or -- with `ref_rounding` -- rounded to the 11 significant decimal
digits SIFdecode's output format preserves. See the header, note 2.
"""
@inline _colloc_par(v::Real, ref_rounding::Bool) =
    ref_rounding ? round(v, sigdigits = 11) : v

"The element types these two SIFs use besides the external one."
const _COLLOC_PLAIN_ETYPES = ("SQR", "PROD")

"Bounds of one trivial-group constraint row (SIF kind, scale, RANGES)."
function _colloc_conbounds(g, ::Type{T}) where {T}
    s = g.scale
    s > 0.0 || error("non-positive scale $(s) on a trivial constraint group")
    r = g.range_ === nothing ? nothing : g.range_ / s
    if g.kind == 'E'
        r === nothing && return (zero(T), zero(T))
        return r >= 0 ? (zero(T), T(r)) : (T(r), zero(T))
    elseif g.kind == 'L'
        return (r === nothing ? T(-Inf) : T(-abs(r)), zero(T))
    elseif g.kind == 'G'
        return (zero(T), r === nothing ? T(Inf) : T(abs(r)))
    end
    error("unexpected constraint kind $(g.kind)")
end

"""
    _colloc_decode(name, sysfor, Val(NX), Val(NU); T, ref_param_rounding,
                   kwargs...) -> NamedTuple

Decode a `COLLOC`-family problem and sort its pieces into the buckets both
builders assemble from: the constraint bounds, the linear terms, constants,
SQR and PROD elements and objective terms of the non-external part, one
[`CollocElem`](@ref) per `Ktyp` element, and the FSYS `sysfor` returns for the
`COEFRI` parameters found.

Refuses anything it is not prepared to reproduce exactly -- a group type, an
unexpected element type, an objective element, internal variables, a QUADRATIC
section, a variable scale -- rather than quietly dropping it. `kwargs` go to
`ExaModelsSIF.sif_decode`, so a `-param` variant reaches the decode.
"""
function _colloc_decode(name::AbstractString, sysfor, ::Val{NX}, ::Val{NU};
                        T = Float64, ref_param_rounding::Bool = false,
                        kwargs...) where {NX,NU}
    P = ExaModelsSIF.sif_decode(sif_problem_path(name); external = :defer, kwargs...)
    tname = "Ktyp"
    haskey(P.external_types, tname) ||
        error("$name: expected a deferred $tname element type, found " *
              "$(collect(keys(P.external_types)))")
    length(P.external_types) == 1 ||
        error("$name: unexpected external types $(collect(keys(P.external_types)))")
    isempty(P.quad) ||
        error("$name: QUADRATIC section is not handled by colloc_model")
    all(==(1.0), P.varscale) ||
        error("$name: variable scales are not handled by colloc_model")

    et = P.eltypes[tname]
    isempty(et.ivars) ||
        error("$name: $tname declares internal variables $(et.ivars)")
    nv = 2NX + NU + 1
    length(et.evars) == nv ||
        error("$name: $tname has $(length(et.evars)) elemental variables, " *
              "expected $nv for NX=$NX, NU=$NU")

    nvar = length(P.varnames)
    connames = [gn for gn in P.grouporder if P.groups[gn].kind != 'N']
    rowof = Dict(gn => i for (i, gn) in enumerate(connames))
    ncon = length(connames)
    ncon > 0 || error("$name: no constraint rows")

    lcon = Vector{T}(undef, ncon)
    ucon = Vector{T}(undef, ncon)
    for (i, gn) in enumerate(connames)
        lcon[i], ucon[i] = _colloc_conbounds(P.groups[gn], T)
        lcon[i] <= -1e20 && (lcon[i] = T(-Inf))   # CUTEst's infinity threshold
        ucon[i] >= 1e20 && (ucon[i] = T(Inf))
    end

    # --- bucket the decode
    clin = NamedTuple{(:i, :j, :a),Tuple{Int,Int,T}}[]
    ccst = NamedTuple{(:i, :k),Tuple{Int,T}}[]
    csqr = NamedTuple{(:i, :j, :w),Tuple{Int,Int,T}}[]
    cprd = NamedTuple{(:i, :j, :k, :w),Tuple{Int,Int,Int,T}}[]
    olin = NamedTuple{(:j, :a),Tuple{Int,T}}[]
    objconst = zero(T)
    elems = CollocElem{NX,NU,T}[]
    coefri = Float64[]

    for gn in P.grouporder
        g = P.groups[gn]
        gt = g.gtype === nothing ? P.default_gtype : g.gtype
        (gt === nothing || gt == "TRIVIAL") ||
            error("$name: group $gn has group type $gt; colloc_model handles " *
                  "trivial groups only")
        iscon = g.kind != 'N'
        s = T(g.scale)
        if iscon
            i = rowof[gn]
            for (j, a) in g.lin
                push!(clin, (i = i, j = j, a = T(a) / s))
            end
            g.constant != 0.0 && push!(ccst, (i = i, k = -T(g.constant) / s))
        else
            for (j, a) in g.lin
                push!(olin, (j = j, a = T(a) / s))
            end
            objconst -= T(g.constant) / s
        end
        for (en, w0) in g.elems
            iscon || error("$name: objective group $gn carries element $en; " *
                           "colloc_model handles linear objectives only")
            i = rowof[gn]
            w = T(w0) / s
            e = P.elements[en]
            ten = isempty(e.etype) ? P.default_etype : e.etype
            if ten == tname
                push!(elems, CollocElem{NX,NU,T}(
                    ntuple(k -> e.varmap[Symbol("XI", k)], Val(NX)),
                    ntuple(k -> e.varmap[Symbol("XF", k)], Val(NX)),
                    ntuple(k -> e.varmap[Symbol("UV", k)], Val(NU)),
                    e.varmap[:QV1],
                    T(_colloc_par(e.parvals[:TN], ref_param_rounding)),
                    T(_colloc_par(e.parvals[:TN1], ref_param_rounding)),
                    Int(trunc(e.parvals[:ID])), i, w))
                haskey(e.parvals, :COEFRI) && push!(coefri, e.parvals[:COEFRI])
            elseif ten == "SQR"
                push!(csqr, (i = i, j = e.varmap[:X], w = w))
            elseif ten == "PROD"
                push!(cprd, (i = i, j = e.varmap[:X], k = e.varmap[:Y], w = w))
            else
                error("$name: element $en has type $ten; colloc_model handles " *
                      "$tname and $(_COLLOC_PLAIN_ETYPES)")
            end
        end
    end
    isempty(elems) && error("$name: no $tname elements found")
    for e in elems
        1 <= e.id <= NX ||
            error("$name: element ID $(e.id) outside 1:$NX")
    end

    # CAR2 passes the friction coefficient per element; it comes from one SIF
    # $-PARAMETER, so one FSYS serves the whole problem -- but check, rather
    # than read it off the first element and hope.
    isempty(coefri) || allequal(coefri) ||
        error("$name: COEFRI differs between elements " *
              "($(minimum(coefri)) .. $(maximum(coefri))); colloc_model " *
              "assumes one FSYS per problem")
    sys = sysfor(coefri)
    return (; P, nvar, ncon, lcon, ucon, clin, ccst, csqr, cprd, olin,
            objconst, elems, sys, nv)
end

"""
    _colloc_simd_core(T, backend, D) -> (core, x, con)

The non-external part of a decoded COLLOC-family problem as ordinary ExaModels
SIMD expressions: the linear objective, the group constants, the linear
constraint terms and the SQR/PROD elements, in SIF declaration order.

The constraint rows are declared by [`ExaModels.add_con`](@ref) before any of
them is filled, so row `i` is the `i`-th constraint group of the decode and a
later `add_eval` can fill rows that already exist.
"""
function _colloc_simd_core(::Type{T}, backend, D) where {T}
    (; P, nvar, ncon, lcon, ucon, clin, ccst, csqr, cprd, olin, objconst) = D
    # --- the SIMD part, filling rows by their SIF index
    c = ExaModels.ExaCore(T; backend)
    c, x = ExaModels.add_var(c, nvar; start = P.x0, lvar = P.lvar, uvar = P.uvar)
    c, con = ExaModels.add_con(c, ncon; lcon = lcon, ucon = ucon)
    isempty(ccst) ||
        ((c, _) = ExaModels.add_con!(c, con, Base.Generator(d -> d.i => d.k, ccst)))
    isempty(clin) ||
        ((c, _) = ExaModels.add_con!(c, con,
            Base.Generator(d -> d.i => d.a * x[d.j], clin)))
    isempty(csqr) ||
        ((c, _) = ExaModels.add_con!(c, con,
            Base.Generator(d -> d.i => d.w * x[d.j]^2, csqr)))
    isempty(cprd) ||
        ((c, _) = ExaModels.add_con!(c, con,
            Base.Generator(d -> d.i => d.w * x[d.j] * x[d.k], cprd)))
    isempty(olin) ||
        ((c, _) = ExaModels.add_obj(c, Base.Generator(d -> d.a * x[d.j], olin)))
    iszero(objconst) ||
        ((c, _) = ExaModels.add_obj(c, Base.Generator(d -> d.k, [(k = objconst,)])))
    return c, x, con
end

"""
    colloc_model(name, sysfor, Val(NX), Val(NU); T, backend,
                 element_hessian, ref_param_rounding, kwargs...) -> ExaModel

Build a `COLLOC`-family problem: the non-external part (linear objective,
SQR/PROD elements, linear terms, constants, group scales) as ordinary
ExaModels SIMD expressions in SIF declaration order, and the `Ktyp` elements
as one `ExaModels.add_eval` evaluated by the native library.

`sysfor` receives the `COEFRI` element parameters found in the decode (empty
if the element type has none) and returns the FSYS to use, so a problem whose
right-hand side carries a SIF `\$-PARAMETER` reads it from the data instead of
hardcoding it.

`element_hessian = true`, the default, includes the COLLOC second
derivatives; `false` drops them, matching CUTEst (header, note 1).
`ref_param_rounding = true` rounds TN/TN1 as the reference does (header,
note 2). `T` must be `Float64`.

Refuses anything in the decode it is not prepared to reproduce exactly: a
group type, an unexpected element type, an objective element, internal
variables, a QUADRATIC section, a variable scale.
"""
function colloc_model(name::AbstractString, sysfor, ::Val{NX}, ::Val{NU};
                      T = Float64, backend = nothing, element_hessian::Bool = true,
                      ref_param_rounding::Bool = false,
                      kwargs...) where {NX,NU}
    L = _loader()
    T === Float64 || error("$name: the native library evaluates in Float64")
    D = _colloc_decode(name, sysfor, Val(NX), Val(NU); T, ref_param_rounding,
                       kwargs...)
    (; elems, nv) = D
    sys = D.sys
    c, x, con = _colloc_simd_core(T, backend, D)

    # --- the external part, evaluated by the native library
    nel = length(elems)
    A(v) = ExaModels.convert_array(v, backend)
    sysid, sp = sys isa CarODE ? (Cint(1), Float64[sys.fric]) :
                sys isa OrbitODE ? (Cint(2), Float64[sys.hm, sys.hv, sys.hg, sys.hf, sys.p32]) :
                error("$name: no native COLLOC system for $(typeof(sys))")
    dsp = A(sp)
    idx = A(Int32[collocvar(e, k) for k in 1:nv, e in elems])
    tt = A(Float64[e.t for e in elems]); t1 = A(Float64[e.t1 for e in elems])
    eid = A(Int32[e.id for e in elems]); erow = A(Int32[e.row for e in elems]); ew = A(Float64[e.w for e in elems])
    cl(fn, xv, out) = ccall(_natfn(L, fn, xv), Cint,
        (Cint, Ptr{Float64}, Int64, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Ptr{Int32}, Ptr{Int32}, Ptr{Float64},
         Ptr{Float64}, Ptr{Float64}),
        sysid, _natptr(dsp), nel, _natptr(idx), _natptr(tt), _natptr(t1), _natptr(eid), _natptr(erow), _natptr(ew),
        _natptr(xv), _natptr(out))

    f! = _dense_out((res, xv) -> (fill!(res, zero(eltype(res))); _natcheck(cl(:exn_colloc_cons, xv, res), :exn_colloc_cons); nothing))
    jac! = _dense_out((vals, xv) -> (_natcheck(cl(:exn_colloc_jac, xv, vals), :exn_colloc_jac); nothing))
    hess! = _dense_out((vals, xv, y) -> begin
        rc = ccall(_natfn(L, :exn_colloc_hess, xv), Cint,
            (Cint, Ptr{Float64}, Int64, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Ptr{Int32}, Ptr{Int32}, Ptr{Float64},
             Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
            sysid, _natptr(dsp), nel, _natptr(idx), _natptr(tt), _natptr(t1), _natptr(eid), _natptr(erow), _natptr(ew),
            _natptr(xv), _natptr(y), _natptr(vals))
        _natcheck(rc, :exn_colloc_hess)
        nothing
    end)

    hstruct! = (rows, cols) -> begin
        for e in elems, a in 1:nv, b in 1:a
            i, j = collocvar(e, a), collocvar(e, b)
            push!(rows, max(i, j))
            push!(cols, min(i, j))
        end
    end
    c, _ = ExaModels.add_eval(c, (con,), (x,), f!;
        jac! = jac!,
        hess! = element_hessian ? hess! : nothing,
        nnzj = nv * nel,
        nnzh = element_hessian ? (nv * (nv + 1) ÷ 2) * nel : 0,
        jac_structure! = (rows, cols) -> begin
            for e in elems, k in 1:nv
                push!(rows, e.row)
                push!(cols, collocvar(e, k))
            end
        end,
        hess_structure! = element_hessian ? hstruct! : nothing,
        adapt = Val(false))

    return _finish_native(c)
end

"""
    car2_model(; T = Float64, backend = nothing, kwargs...) -> ExaModel

CAR2, the minimum-time traverse of a point mass with friction, with its
external `COLLOC` evaluated by the native library. `element_hessian` and `ref_param_rounding` are described
under [`colloc_model`](@ref); any other `kwargs` go to
`ExaModelsSIF.sif_decode`.
"""
car2_model(; T = Float64, backend = nothing, kwargs...) =
    colloc_model("CAR2", cf -> CarODE(T(only(unique(cf)))), Val(4), Val(2);
                 T, backend, kwargs...)

"""
    orbit2_model(; T = Float64, backend = nothing, kwargs...) -> ExaModel

ORBIT2, the minimum-time low-thrust orbit transfer, with its external
`COLLOC` evaluated by the native library. `element_hessian` and `ref_param_rounding` are described
under [`colloc_model`](@ref); any other `kwargs` go to
`ExaModelsSIF.sif_decode`.
"""
orbit2_model(; T = Float64, backend = nothing, kwargs...) =
    colloc_model("ORBIT2", _ -> orbit2_ode(T), Val(6), Val(3);
                 T, backend, kwargs...)
