# RAYBENDS and BLEACHNG.
#
# Both problems are objective-only with one external element type, so each
# becomes a `ScalarNonlinearOracle` whose value, gradient and Hessian come from
# the native library (`exn_raybends_*`, `exn_bleachng_*`, csrc/). This file
# decodes the SIF, checks its structure, and passes the element data to the
# library. `test/native_verify.jl` compares both models against the Fortran.
#
# RAYBENDS is the travel time of a ray along a cubic beta-spline through
# depth-varying slowness, one element per spline segment. Four constants in the
# Fortran value path are written without a `D0` exponent and so are read in
# single precision; the library rounds them through float (`single = true`),
# which matches CUTEst to rounding. `single = false` uses the double reading
# and differs from CUTEst by about 1e-6.
#
# BLEACHNG fits an ozone mass-transfer ODE to four batch experiments. The
# library solves the linear ODE in closed form instead of integrating it, so
# agreement with CUTEst is limited by ODESSA's 1e-12 tolerance. Two properties
# of the reference matter when comparing: its gradient with respect to QIN is
# wrong (the sensitivity equations hold Qout fixed although Qout = Qin), and it
# supplies no second derivatives, so CUTEst's Hessian is the Gauss-Newton part
# only. `test/native_verify.jl` checks those entries against finite differences.

# ===========================================================================
# RAYBENDS
# ===========================================================================

"The eight elemental variables of element type `TT`, in SIF declaration order."
const RAYBENDS_EVARS = (:X1, :X2, :X3, :X4, :Z1, :Z2, :Z3, :Z4)

"One SIF segment: where its eight elemental variables live, and its weight."
struct RaybendsElem
    idx::NTuple{8,Int}
    w::Float64
end

"""
    raybends_elements(P) -> Vector{RaybendsElem}

Read the segments out of a `sif_decode(...; external = :defer)` problem.

Every objective group must hold exactly one `TT` element and nothing else; the
group's `'SCALE'` divides the weight, which is where the factor 1/2 comes from.
Anything else means the SIF changed and is an error rather than a silent
approximation. Note the variable map is NOT injective -- `T(0)` has
`X1 = X2 = X3 = X(0)` -- so gradients must be scattered with `+=`, which is
exactly the chain rule for a repeated argument.
"""
function raybends_elements(P)
    els = RaybendsElem[]
    for gn in P.grouporder
        g = P.groups[gn]
        g.kind == 'N' || error("RAYBENDS: group $gn is a constraint; expected none")
        isempty(g.lin) || error("RAYBENDS: group $gn has linear terms")
        g.constant == 0.0 || error("RAYBENDS: group $gn has constant $(g.constant)")
        ExaModelsSIF.gtypename(P, g) === nothing ||
            error("RAYBENDS: group $gn has a group type; expected the trivial one")
        length(g.elems) == 1 ||
            error("RAYBENDS: group $gn holds $(length(g.elems)) elements; expected 1")
        en, w = g.elems[1]
        e = P.elements[en]
        et = ExaModelsSIF.eltypeof(P, e).name
        et == "TT" || error("RAYBENDS: element $en has type $et; expected TT")
        g.scale > 0.0 || error("RAYBENDS: group $gn has non-positive scale $(g.scale)")
        push!(els, RaybendsElem(ntuple(a -> e.varmap[RAYBENDS_EVARS[a]], Val(8)),
                                w / g.scale))
    end
    return els
end

# ===========================================================================
# BLEACHNG
# ===========================================================================

"The five elemental variables of element type `A`, in SIF declaration order."
const BLEACHNG_EVARS = (:kLa, :CO3g0, :CO3l0, :QIN, :CO3IN)

"""
    BleachngObs

One observation group: where its five elemental variables live, the element
parameters `(VOLGAS, VOLLIQ, H, T, REALID-1)`, the element weight divided by
the group scale, and the measurement that the group's constant carries.
"""
struct BleachngObs{S}
    idx::NTuple{5,Int}
    par::NTuple{5,S}
    w::S
    z::S
end

"""
    bleachng_groups(P, ::Type{S}) -> (Vector{BleachngObs{S}}, Vector{Tuple{S,Int,S}})

Split a `sif_decode(...; external = :defer)` problem into the groups that hold
an `A` element and the groups that are purely linear.

The second return value is `(a, j, z)` per linear group -- the linear
coefficient, the variable it multiplies and the group constant -- which stay a
normal SIMD ExaModels objective (`(a x_j - z)^2`); only the element groups need
the oracle. Every group must be of type `L2` with unit scale, hold at most one
element, and not mix an element with linear terms; otherwise the SIF changed.
"""
function bleachng_groups(P, ::Type{S}) where {S}
    obs = BleachngObs{S}[]
    lins = Tuple{S,Int,S}[]
    for gn in P.grouporder
        g = P.groups[gn]
        g.kind == 'N' || error("BLEACHNG: group $gn is a constraint; expected none")
        ExaModelsSIF.gtypename(P, g) == "L2" ||
            error("BLEACHNG: group $gn has group type " *
                  "$(ExaModelsSIF.gtypename(P, g)); expected L2")
        g.scale == 1.0 ||
            error("BLEACHNG: group $gn is scaled by $(g.scale); only 1 is handled")
        if isempty(g.elems)
            length(g.lin) == 1 ||
                error("BLEACHNG: linear group $gn has $(length(g.lin)) terms; expected 1")
            j, a = g.lin[1]
            push!(lins, (S(a), j, S(g.constant)))
        else
            length(g.elems) == 1 ||
                error("BLEACHNG: group $gn holds $(length(g.elems)) elements; expected 1")
            isempty(g.lin) ||
                error("BLEACHNG: group $gn mixes an element with linear terms")
            en, w = g.elems[1]
            e = P.elements[en]
            et = ExaModelsSIF.eltypeof(P, e).name
            et == "A" || error("BLEACHNG: element $en has type $et; expected A")
            id = e.parvals[:REALID]
            (id == 1.0 || id == 2.0) ||
                error("BLEACHNG: element $en has REALID = $id; expected 1 or 2")
            push!(obs, BleachngObs{S}(ntuple(a -> e.varmap[BLEACHNG_EVARS[a]], Val(5)),
                                      (S(e.parvals[:VOLGAS]), S(e.parvals[:VOLLIQ]),
                                       S(e.parvals[:H]), S(e.parvals[:T]), S(id - 1)),
                                      S(w), S(g.constant)))
        end
    end
    return obs, lins
end

# ===========================================================================
# Assembly
# ===========================================================================

"""
    _raybends_decode() -> (P, els)

Decode RAYBENDS, check that it has the shape every builder here assumes, and
read out one [`RaybendsElem`](@ref) per spline segment.
"""
function _raybends_decode()
    P = ExaModelsSIF.sif_decode(sif_problem_path("RAYBENDS"); external = :defer)
    for (tname, fn) in P.external_types
        (tname == "TT" && fn === :FVAL) ||
            error("RAYBENDS: expected deferred TT calling FVAL, found $tname => $fn")
    end
    all(==(1.0), P.varscale) || error("RAYBENDS: variable scaling is not supported here")
    els = raybends_elements(P)
    isempty(els) && error("RAYBENDS: no TT elements found")
    return P, els
end

"""
    _bleachng_decode(::Type{S}) -> (P, obs, lins)

Decode BLEACHNG, check that it has the shape every builder here assumes, and
split its groups into the observations that hold an `A` element and the purely
linear ones.
"""
function _bleachng_decode(::Type{S}) where {S}
    P = ExaModelsSIF.sif_decode(sif_problem_path("BLEACHNG"); external = :defer)
    for (tname, fn) in P.external_types
        (tname == "A" && fn === :FVAL) ||
            error("BLEACHNG: expected deferred A calling FVAL, found $tname => $fn")
    end
    all(==(1.0), P.varscale) || error("BLEACHNG: variable scaling is not supported here")
    obs, lins = bleachng_groups(P, S)
    isempty(obs) && error("BLEACHNG: no A elements found")
    return P, obs, lins
end

"""
    raybends_model(; T = Float64, backend = nothing, single = true) -> ExaModel

Build RAYBENDS with its objective evaluated by the native library.

One `ScalarNonlinearOracle` holds all 1026 spline segments, with an explicit
blockwise Hessian. Variables are in SIF declaration order
(`sif_variable_names("RAYBENDS")`), which is not CUTEst's order. `single`
selects how the Fortran's four single-precision constants are read; see the
header of this file. `T` must be `Float64`.
"""
function raybends_model(; T = Float64, backend = nothing, single::Bool = true)
    L = _loader()
    T === Float64 || error("RAYBENDS: the native library evaluates in Float64")
    P, els = _raybends_decode()
    n = length(P.varnames)
    ne = length(els)
    A(v) = ExaModels.convert_array(v, backend)
    idx = A(Int32[e.idx[a] for a in 1:8, e in els])
    w = A(Float64[e.w for e in els])
    sg = Cint(single)
    hbuf = A(zeros(T, 36 * ne))
    hr = Vector{Int}(undef, 36 * length(els))
    hc = Vector{Int}(undef, 36 * length(els))
    let p = 0
        for e in els, a in 1:8, b in 1:a
            p += 1
            I, J = e.idx[a], e.idx[b]
            hr[p], hc[p] = max(I, J), min(I, J)
        end
    end
    rb(name, xv, out::Ptr{Float64}) = ccall(_natfn(L, name, xv), Cint,
        (Int64, Ptr{Int32}, Ptr{Float64}, Cint, Ptr{Float64}, Ptr{Float64}),
        ne, _natptr(idx), _natptr(w), sg, _natptr(xv), out)
    rb(name, xv, out::Base.RefValue{Float64}) = ccall(_natfn(L, name, xv), Cint,
        (Int64, Ptr{Int32}, Ptr{Float64}, Cint, Ptr{Float64}, Ref{Float64}),
        ne, _natptr(idx), _natptr(w), sg, _natptr(xv), out)
    f = xv -> (o = Ref(0.0); _natcheck(rb(:exn_raybends_obj, xv, o), :exn_raybends_obj); o[])
    grad! = (g, xv) -> (fill!(g, zero(eltype(g))); _natcheck(rb(:exn_raybends_grad, xv, _natptr(g)), :exn_raybends_grad); g)
    hess! = (vals, xv) -> (_natcheck(rb(:exn_raybends_hess, xv, _natptr(vals)), :exn_raybends_hess); vals)
    hvp! = (Hv, xv, v) -> (fill!(Hv, zero(eltype(Hv))); hess!(hbuf, xv); _nat_blockhv!(L, Hv, idx, hbuf, v, 8))
    c = ExaModels.ExaCore(T; backend)
    c, _ = ExaModels.add_var(c, n; start = P.x0, lvar = P.lvar, uvar = P.uvar)
    c = ExaModels.objective(c, ExaModels.ScalarNonlinearOracle(;
        nvar = n, f = f, grad! = grad!, hvp! = hvp!, hess! = hess!,
        hess_rows = hr, hess_cols = hc, adapt = Val(false)))
    return _finish_native(c)
end

"""
    bleachng_model(; T = Float64, backend = nothing) -> ExaModel

Build BLEACHNG with its observation groups evaluated by the native library.

The 1602 observation groups go into one `ScalarNonlinearOracle`; the 1602
purely linear groups stay an ordinary SIMD ExaModels objective. Variables are
in SIF declaration order. `T` must be `Float64`.
"""
function bleachng_model(; T = Float64, backend = nothing)
    L = _loader()
    T === Float64 || error("BLEACHNG: the native library evaluates in Float64")
    P, obs, lins = _bleachng_decode(T)
    n = length(P.varnames)
    no = length(obs)
    A(v) = ExaModels.convert_array(v, backend)
    idx = A(Int32[o.idx[a] for a in 1:5, o in obs])
    par = A(Float64[o.par[a] for a in 1:5, o in obs])
    w = A(Float64[o.w for o in obs]); z = A(Float64[o.z for o in obs])
    hbuf = A(zeros(T, 15 * no))
    hr = Vector{Int}(undef, 15 * length(obs))
    hc = Vector{Int}(undef, 15 * length(obs))
    let p = 0
        for e in obs, a in 1:5, b in 1:a
            p += 1
            I, J = e.idx[a], e.idx[b]
            hr[p], hc[p] = max(I, J), min(I, J)
        end
    end
    bl(name, xv, out::Ptr{Float64}) = ccall(_natfn(L, name, xv), Cint,
        (Int64, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
        no, _natptr(idx), _natptr(par), _natptr(w), _natptr(z), _natptr(xv), out)
    bl(name, xv, out::Base.RefValue{Float64}) = ccall(_natfn(L, name, xv), Cint,
        (Int64, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ref{Float64}),
        no, _natptr(idx), _natptr(par), _natptr(w), _natptr(z), _natptr(xv), out)
    f = xv -> (o = Ref(0.0); _natcheck(bl(:exn_bleachng_obj, xv, o), :exn_bleachng_obj); o[])
    grad! = (g, xv) -> (fill!(g, zero(eltype(g))); _natcheck(bl(:exn_bleachng_grad, xv, _natptr(g)), :exn_bleachng_grad); g)
    hess! = (vals, xv) -> (_natcheck(bl(:exn_bleachng_hess, xv, _natptr(vals)), :exn_bleachng_hess); vals)
    hvp! = (Hv, xv, v) -> (fill!(Hv, zero(eltype(Hv))); hess!(hbuf, xv); _nat_blockhv!(L, Hv, idx, hbuf, v, 5))
    c = ExaModels.ExaCore(T; backend)
    c, x = ExaModels.add_var(c, n; start = P.x0, lvar = P.lvar, uvar = P.uvar)
    if !isempty(lins)
        data = [(a = l[1], j = l[2], z = l[3]) for l in lins]
        c, _ = ExaModels.add_obj(c, Base.Generator(d -> (d.a * x[d.j] - d.z)^2, data))
    end
    c = ExaModels.objective(c, ExaModels.ScalarNonlinearOracle(;
        nvar = n, f = f, grad! = grad!, hvp! = hvp!, hess! = hess!,
        hess_rows = hr, hess_cols = hc, adapt = Val(false)))
    return _finish_native(c)
end
