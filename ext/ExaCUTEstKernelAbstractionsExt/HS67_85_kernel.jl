# The KernelAbstractions half of src/native/HS67_85.jl: the kernel builders and their kernels.
# Moved here from that file unchanged.

using KernelAbstractions

@kernel function _hs_val_kernel!(cv, vals, @Const(x), idx, @Const(A), @Const(W),
                                 @Const(cst))
    @index(Global)
    out = vals(_hs_gather(x, idx))
    for i in eachindex(cv)
        acc = -cst[i]
        for j in axes(A, 2)
            acc += A[i, j] * x[j]
        end
        cv[i] = acc + _hs_slotval(W, i, out)
    end
end

@kernel function _hs_grad_kernel!(g, vals, @Const(x), idx, @Const(A), @Const(W))
    @index(Global)
    J = _slot_jac(vals, _hs_gather(x, idx))
    for a in eachindex(idx)
        j = idx[a]
        g[j] = A[1, j] + _hs_slotgrad(W, 1, J, a)
    end
end

# Dense by rows: slot (i - 1) * N + a holds row i's derivative in variable
# idx[a], which is the order `_hs_kernel_model` declares.
@kernel function _hs_jac_kernel!(jv, vals, @Const(x), idx, @Const(A), @Const(W))
    @index(Global)
    J = _slot_jac(vals, _hs_gather(x, idx))
    n = length(idx)
    for i in axes(W, 1)
        for a in eachindex(idx)
            jv[(i - 1) * n + a] = A[i, idx[a]] + _hs_slotgrad(W, i, J, a)
        end
    end
end

@kernel function _hs_hess_kernel!(hv, vals, @Const(x), idx, @Const(W), @Const(y),
                                  ns::Val)
    @index(Global)
    H = _slot_hess(vals, _hs_gather(x, idx), _hs_slotmults(W, y, ns))
    q = 0
    for a in eachindex(H), b in 1:a
        q += 1
        hv[q] = H[a][b]
    end
end

# One thread owns every entry of `Hv` it writes, because `idx` is a permutation
# of 1:nvar, so this assigns and needs no atomic and no preceding fill.
@kernel function _hs_hvp_kernel!(Hv, vals, @Const(x), idx, @Const(W), @Const(y),
                                 @Const(vv), ns::Val)
    @index(Global)
    H = _slot_hess(vals, _hs_gather(x, idx), _hs_slotmults(W, y, ns))
    vl = _hs_gather(vv, idx)
    for a in eachindex(H)
        acc = zero(eltype(Hv))
        for b in eachindex(vl)
            acc += H[a][b] * vl[b]
        end
        Hv[idx[a]] = acc
    end
end

"""
    _HS67Vals{S}(k, maxit)

HS67's value cascade as a callable value: `v -> hs67_elements(v, k; maxit)`,
with the constants and the iteration bound as fields.

A kernel argument has to be a bits type, which a closure over a keyword call
is not guaranteed to be; this is.
"""
struct _HS67Vals{S}
    k::NTuple{19,S}
    maxit::Int
end
@inline (f::_HS67Vals)(v) = hs67_elements(v, f.k; maxit = f.maxit)

"HS85's value cascade as a callable value; see [`_HS67Vals`](@ref)."
struct _HS85Vals end
@inline (::_HS85Vals)(v) = hs85_elements(v)

"""
    _hs_row_tables(objrow, conrows, nvar, ::Val{NS}, ::Type{T})
        -> (oA, oW, oC, cA, cW, cC)

The decoded rows as dense tables: `A[i, j]` is row i's linear coefficient for
variable j, `W[i, s]` its weight on element slot s, and `C[i]` its group
constant, which the row value carries with a minus sign. The objective is the
one-row block `(oA, oW, oC)`.
"""
function _hs_row_tables(objrow::HSRow, conrows::Vector{HSRow}, nvar::Int,
                        ::Val{NS}, ::Type{T}) where {NS,T}
    fill_rows = function (rows)
        A = zeros(T, length(rows), nvar)
        W = zeros(T, length(rows), NS)
        C = zeros(T, length(rows))
        for (i, row) in pairs(rows)
            for (j, a) in row.lin
                A[i, j] += T(a)
            end
            for (sl, w) in row.slots
                W[i, sl] += T(w)
            end
            C[i] = T(row.constant)
        end
        return A, W, C
    end
    oA, oW, oC = fill_rows([objrow])
    cA, cW, cC = fill_rows(conrows)
    return oA, oW, oC, cA, cW, cC
end

"""
    _hs_kernel_model(P, vals, slotof, evars, Val(NS); T, backend) -> ExaModel

Build an HS67/HS85-shaped model whose callbacks are KernelAbstractions kernels
over `vals`, with the row tables resident on `backend`.

Same shape as [`_hs_oracle_model`](@ref) -- one `ScalarNonlinearOracle`
objective and one `VectorNonlinearOracle` holding every constraint row in SIF
group order -- and the same derivatives, by [`_slot_jac`](@ref) and
[`_slot_hess`](@ref) over the same `vals`. It differs in declaring a dense
Jacobian and in supplying an explicit `hess!` for the objective, which is what
lets the objective's Hessian be assembled in one call on a device instead of
one `hvp!` per column.
"""
function _hs_kernel_model(P, vals, slotof, evars::NTuple{N,Symbol},
                          ::Val{NS}; T = Float64, backend = nothing) where {N,NS}
    all(==(1.0), P.varscale) || error("variable scaling is not supported here")
    objrow, conrows, connames, idx = _hs_rows(P, slotof, evars)
    nvar = length(P.varnames)
    ncon = length(conrows)
    _hs_check_indices(idx, nvar)

    lcon = zeros(T, ncon)
    ucon = zeros(T, ncon)
    for (i, gn) in pairs(connames)
        lo, hi = _hs_bounds(P.groups[gn], T)
        lcon[i] = lo <= -1e20 ? T(-Inf) : lo
        ucon[i] = hi >= 1e20 ? T(Inf) : hi
    end

    oAh, oWh, oCh, cAh, cWh, cCh =
        _hs_row_tables(objrow, conrows, nvar, Val(NS), T)
    cv = v -> ExaModels.convert_array(v, backend)
    oA, oW, oC = cv(oAh), cv(oWh), cv(oCh)
    cA, cW, cC = cv(cAh), cv(cWh), cv(cCh)
    # The objective carries no multiplier; the shared kernels take one anyway.
    one1 = cv(ones(T, 1))
    objbuf = cv(zeros(T, 1))
    ka = backend === nothing ? KernelAbstractions.CPU() : backend
    ns = Val(NS)
    sync = () -> KernelAbstractions.synchronize(ka)

    # One lower triangle of the nvar x nvar block every element shares, in the
    # order `_hs_hess_kernel!` writes it.
    hr = Int[]
    hc = Int[]
    for a in 1:N, b in 1:a
        push!(hr, max(idx[a], idx[b]))
        push!(hc, min(idx[a], idx[b]))
    end

    c = ExaModels.ExaCore(T; backend = backend)
    c, _ = ExaModels.add_var(c, nvar; start = P.x0, lvar = P.lvar, uvar = P.uvar)
    sor = ExaModels.ScalarNonlinearOracle(;
        nvar = nvar,
        f = xv -> begin
            _hs_val_kernel!(ka)(objbuf, vals, xv, idx, oA, oW, oC; ndrange = 1)
            sync()
            return sum(objbuf)
        end,
        grad! = (g, xv) -> begin
            _hs_grad_kernel!(ka)(g, vals, xv, idx, oA, oW; ndrange = 1)
            sync()
            return g
        end,
        hess! = (hv, xv) -> begin
            _hs_hess_kernel!(ka)(hv, vals, xv, idx, oW, one1, ns; ndrange = 1)
            sync()
            return hv
        end,
        hvp! = (Hv, xv, vv) -> begin
            _hs_hvp_kernel!(ka)(Hv, vals, xv, idx, oW, one1, vv, ns; ndrange = 1)
            sync()
            return Hv
        end,
        hess_rows = copy(hr), hess_cols = copy(hc), adapt = Val(false))
    c = ExaModels.objective(c, sor)

    if ncon > 0
        jr = Int[]
        jc = Int[]
        for i in 1:ncon, a in 1:N
            push!(jr, i)
            push!(jc, idx[a])
        end
        vor = ExaModels.VectorNonlinearOracle(;
            nvar = nvar, ncon = ncon,
            jac_rows = jr, jac_cols = jc, hess_rows = hr, hess_cols = hc,
            lcon = lcon, ucon = ucon,
            f! = (cvv, xv) -> begin
                _hs_val_kernel!(ka)(cvv, vals, xv, idx, cA, cW, cC; ndrange = 1)
                sync()
                return cvv
            end,
            jac! = (jv, xv) -> begin
                _hs_jac_kernel!(ka)(jv, vals, xv, idx, cA, cW; ndrange = 1)
                sync()
                return jv
            end,
            hess! = (hv, xv, y) -> begin
                _hs_hess_kernel!(ka)(hv, vals, xv, idx, cW, y, ns; ndrange = 1)
                sync()
                return hv
            end,
            hvp! = (Hv, xv, y, vv) -> begin
                _hs_hvp_kernel!(ka)(Hv, vals, xv, idx, cW, y, vv, ns; ndrange = 1)
                sync()
                return Hv
            end,
            adapt = Val(false))
        c = ExaModels.constraint(c, vor)
    end
    return ExaModels.ExaModel(c)
end

"""
    hs67_kernel_model(; T = Float64, backend = nothing, single_literals = true,
                      maxit = 64) -> ExaModel

HS67 with its callbacks as KernelAbstractions kernels over
[`hs67_elements`](@ref), the row tables resident on `backend`.

`backend = nothing` builds a host model that runs the same kernels on
KernelAbstractions' CPU backend; `backend = CUDABackend()` builds a device
model that never indexes a device array from the host, so it is usable with
`CUDA.allowscalar(false)`. [`hs67_model`](@ref) builds the same problem through
host loops and is the one verified against the Fortran directly.
"""
function hs67_kernel_model(; T = Float64, backend = nothing,
                           single_literals::Bool = true, maxit::Int = 64)
    P = ExaModelsSIF.sif_decode(sif_problem_path("HS67"); external = :defer)
    _hs67_check_types(P)
    vals = _HS67Vals(hs67_consts(T; single_literals), maxit)
    return _hs_kernel_model(P, vals, _hs67_slotof, HS67_EVARS, Val(8);
                            T, backend)
end

"""
    hs85_kernel_model(; T = Float64, backend = nothing) -> ExaModel

HS85 with its callbacks as KernelAbstractions kernels over
[`hs85_elements`](@ref); see [`hs67_kernel_model`](@ref) for what `backend`
buys and [`hs85_model`](@ref) for the host-loop builder.
"""
function hs85_kernel_model(; T = Float64, backend = nothing)
    P = ExaModelsSIF.sif_decode(sif_problem_path("HS85"); external = :defer)
    _hs85_check_types(P)
    return _hs_kernel_model(P, _HS85Vals(), _hs85_slotof, HS85_EVARS, Val(39);
                            T, backend)
end
