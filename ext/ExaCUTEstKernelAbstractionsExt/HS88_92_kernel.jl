# The KernelAbstractions half of src/native/HS88_92.jl: the kernel builders and their kernels.
# Moved here from that file unchanged.

using KernelAbstractions

@kernel function _hs88_cons_kernel!(cv, @Const(x), idx, @Const(mu2), @Const(s),
                                    @Const(r), t0, w, cst)
    i = @index(Global)
    c = HS88Constants(t0, mu2, s, r)
    cv[i] = w * hs88_eval(_hs88_gather(x, idx), c) + cst
end

@kernel function _hs88_jac_kernel!(vals, @Const(x), idx, @Const(mu2), @Const(s),
                                   @Const(r), t0, w)
    @index(Global)
    c = HS88Constants(t0, mu2, s, r)
    _, g = _hs88_valgrad(_hs88_gather(x, idx), c)
    for a in eachindex(g)
        vals[a] = w * g[a]
    end
end

# The row's Hessian contribution, y[1] * w * nabla^2 EVAL, as the lower
# triangle in the slot order the builder declares.
@kernel function _hs88_hess_kernel!(vals, @Const(x), idx, @Const(mu2), @Const(s),
                                    @Const(r), t0, w, @Const(mult))
    @index(Global)
    c = HS88Constants(t0, mu2, s, r)
    H = _hs88_hess(_hs88_gather(x, idx), c)
    sc = w * mult[1]
    q = 0
    for a in eachindex(H), b in 1:a
        q += 1
        vals[q] = sc * H[a][b]
    end
end

# (y[1] w nabla^2 EVAL) * v. One thread owns every entry of `Hv` it writes,
# because `idx` is a permutation of 1:nvar, so this assigns and needs no
# atomic and no preceding fill.
@kernel function _hs88_hvp_kernel!(Hv, @Const(x), idx, @Const(mu2), @Const(s),
                                   @Const(r), t0, w, @Const(mult), @Const(vv))
    @index(Global)
    c = HS88Constants(t0, mu2, s, r)
    H = _hs88_hess(_hs88_gather(x, idx), c)
    vl = _hs88_gather(vv, idx)
    sc = w * mult[1]
    for a in eachindex(H)
        acc = zero(eltype(Hv))
        for b in eachindex(vl)
            acc += H[a][b] * vl[b]
        end
        Hv[idx[a]] = sc * acc
    end
end

"""
    hs88_92_kernel_model(name; T = Float64, backend = nothing) -> ExaModel

Build one of HS88, HS89, HS90, HS91, HS92 with the external Fortran replaced by
[`hs88_eval`](@ref), evaluated by KernelAbstractions kernels with the
`MU`-derived constants resident on `backend`.

`backend = nothing` builds a host model that runs the same kernels on
KernelAbstractions' CPU backend; `backend = CUDABackend()` builds a device
model that never indexes a device array from the host, so it is usable with
`CUDA.allowscalar(false)`.

`prod = true` is the default because `hprod` on a device needs it here; see
the file header. [`hs88_92_model`](@ref) builds the same problem through host
loops and is the one verified against the Fortran directly.
"""
function hs88_92_kernel_model(name::AbstractString; T = Float64,
                              backend = nothing, prod::Bool = true, kwargs...)
    p = _hs88_92_parts(name, T)
    _hs88_check_indices(p.idx, p.nvar)
    cs = hs88_cached_constants(T)
    ka = backend === nothing ? KernelAbstractions.CPU() : backend
    cv = v -> ExaModels.convert_array(v, backend)
    mu2, sw, rr, t0 = cv(cs.mu2), cv(cs.s), cv(cs.r), cs.t0

    core = ExaModels.ExaCore(T; backend = backend)
    core, x = ExaModels.add_var(core, p.nvar; start = p.x0,
                                lvar = p.lvar, uvar = p.uvar)
    core, _ = ExaModels.add_obj(core,
                                Base.Generator(d -> d.a * x[d.j] * x[d.j], p.odata))
    core = _hs88_kernel_constraint!(core, ka, p.idx, p.nvar, p.w, p.cst,
                                    mu2, sw, rr, t0, zero(T), T(Inf))
    return ExaModels.ExaModel(core; prod = prod, kwargs...)
end

# Built behind a function barrier so the closures below see a concrete tuple
# length for `idx`, exactly as `_hs88_constraint!` does for the host builder.
function _hs88_kernel_constraint!(core, ka, idx::NTuple{N,Int}, nvar::Int,
                                  w::T, cst::T, mu2, sw, rr, t0,
                                  lcon::T, ucon::T) where {N,T}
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
    sync = () -> KernelAbstractions.synchronize(ka)
    vor = ExaModels.VectorNonlinearOracle(;
        nvar = nvar, ncon = 1,
        jac_rows = jr, jac_cols = jc, hess_rows = hr, hess_cols = hc,
        lcon = T[lcon], ucon = T[ucon],
        f! = (cv, xv) -> begin
            _hs88_cons_kernel!(ka)(cv, xv, idx, mu2, sw, rr, t0, w, cst;
                                   ndrange = 1)
            sync()
            return cv
        end,
        jac! = (vals, xv) -> begin
            _hs88_jac_kernel!(ka)(vals, xv, idx, mu2, sw, rr, t0, w; ndrange = 1)
            sync()
            return vals
        end,
        hess! = (vals, xv, yv) -> begin
            _hs88_hess_kernel!(ka)(vals, xv, idx, mu2, sw, rr, t0, w, yv;
                                   ndrange = 1)
            sync()
            return vals
        end,
        hvp! = (Hv, xv, yv, vv) -> begin
            _hs88_hvp_kernel!(ka)(Hv, xv, idx, mu2, sw, rr, t0, w, yv, vv;
                                  ndrange = 1)
            sync()
            return Hv
        end,
        adapt = Val(false))
    return ExaModels.constraint(core, vor)
end

"""
    hs88_kernel_model(; T = Float64, backend = nothing, kwargs...) -> ExaModel

HS88 (2 variables) through [`hs88_92_kernel_model`](@ref).
"""
hs88_kernel_model(; kwargs...) = hs88_92_kernel_model("HS88"; kwargs...)

"""
    hs89_kernel_model(; T = Float64, backend = nothing, kwargs...) -> ExaModel

HS89 (3 variables) through [`hs88_92_kernel_model`](@ref).
"""
hs89_kernel_model(; kwargs...) = hs88_92_kernel_model("HS89"; kwargs...)

"""
    hs90_kernel_model(; T = Float64, backend = nothing, kwargs...) -> ExaModel

HS90 (4 variables) through [`hs88_92_kernel_model`](@ref).
"""
hs90_kernel_model(; kwargs...) = hs88_92_kernel_model("HS90"; kwargs...)

"""
    hs91_kernel_model(; T = Float64, backend = nothing, kwargs...) -> ExaModel

HS91 (5 variables) through [`hs88_92_kernel_model`](@ref).
"""
hs91_kernel_model(; kwargs...) = hs88_92_kernel_model("HS91"; kwargs...)

"""
    hs92_kernel_model(; T = Float64, backend = nothing, kwargs...) -> ExaModel

HS92 (6 variables) through [`hs88_92_kernel_model`](@ref).
"""
hs92_kernel_model(; kwargs...) = hs88_92_kernel_model("HS92"; kwargs...)
