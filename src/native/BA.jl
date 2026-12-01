# BA-L*: bundle adjustment problems whose element function is external Fortran.
#
# The observations are read out of the decoded SIF and every callback calls the
# `exn_ba_*` entry points of the native library (csrc/). The library reproduces
# the Fortran as written, including its second camera coordinate, which uses
# `ex` where the Rodrigues formula has `ey`; `rodrigues = true` selects the
# textbook formula instead. test/native_verify.jl compares the models against
# the compiled Fortran.

"The twelve elemental variables, in the SIF's declaration order."
const BA_EVARS = (:RX, :RY, :RZ, :X, :Y, :Z, :TX, :TY, :TZ, :KA, :KB, :F)

"One observation: where its 12 variables live, which component, and its row."
struct BAObs{T}
    idx::NTuple{12,Int}
    yres::T
    w::T
    b::T
end

"""
    ba_observations(P, T = Float64) -> (Vector{BAObs{T}}, rows, isobj)

Read the observations out of a `sif_decode(...; external = :defer)` problem:
each row holds exactly one element of type `E`, whose twelve elemental
variables map to problem variables, with `YRES` selecting the component and
the observed pixel arriving as the row's group constant.
"""
function ba_observations(P, ::Type{T} = Float64) where {T}
    rows = [g for g in P.grouporder if P.groups[g].kind != 'N']
    isobj = isempty(rows)
    isobj && (rows = copy(P.grouporder))
    obs = Vector{BAObs{T}}(undef, length(rows))
    for (i, g) in enumerate(rows)
        grp = P.groups[g]
        length(grp.elems) == 1 ||
            error("$g holds $(length(grp.elems)) elements; expected exactly 1")
        en, w = grp.elems[1]
        e = P.elements[en]
        obs[i] = BAObs{T}(ntuple(k -> e.varmap[BA_EVARS[k]], 12),
                          e.parvals[:YRES], w, grp.constant)
    end
    return obs, rows, isobj
end

"""
    ba_oracle_model(name; T = Float64, backend = nothing, rodrigues = false) -> ExaModel

Build a BA-L* problem as an ExaModel whose callbacks call the native library
rather than compiled Fortran. `T` must be `Float64`.

The constrained variants (`BA-L1`, `BA-L16`, ...) have no objective and one
equality row per observation, so they become a `VectorNonlinearOracle`. The
`*LS` variants have no constraints and a sum-of-squared-residuals objective,
so they become a `ScalarNonlinearOracle`.

Needs no Fortran toolchain and no `sifdecoder`: the data comes from
`sif_decode(...; external = :defer)` and the functions from the native library.
That also makes `BA-L52` cheap to construct, where CUTEst spends ~1035 s
compiling it.
"""
function ba_oracle_model(name::AbstractString; T = Float64, backend = nothing,
                         rodrigues::Bool = false)
    L = _loader()
    T === Float64 || error("ba_oracle_model: the native library evaluates in Float64")
    P = ExaModelsSIF.sif_decode(sif_problem_path(name); external = :defer)
    obs, rows, isobj = ba_observations(P, T)
    n = length(P.varnames)
    nobs = length(obs)
    A(v) = ExaModels.convert_array(v, backend)
    idx = A(Int32[o.idx[k] for k in 1:12, o in obs])
    yres = A(Float64[o.yres for o in obs]); w = A(Float64[o.w for o in obs]); b = A(Float64[o.b for o in obs])
    rod = Cint(rodrigues)
    nhbuf = 78 * nobs
    hbuf = Ref(A(zeros(T, 0)))              # Hessian blocks, for hvp!

    c = ExaModels.ExaCore(T; backend)
    c, x = ExaModels.add_var(c, n; start = P.x0, lvar = P.lvar, uvar = P.uvar)

    hr = Vector{Int}(undef, 78 * nobs)
    hc = Vector{Int}(undef, 78 * nobs)
    let p = 0
        for o in obs, a in 1:12, a2 in 1:a
            p += 1
            i, j = o.idx[a], o.idx[a2]
            hr[p], hc[p] = max(i, j), min(i, j)
        end
    end

    # (nobs, idx, yres, w, b, rod, x, out) entry points. One method, bound once, so the
    # callbacks below capture it unboxed; sqobj writes its value into the host buffer obuf.
    obuf = zeros(Float64, 1)
    sq = let L = L, nobs = nobs, idx = idx, yres = yres, w = w, b = b, rod = rod
        (name, xv, out::Ptr{Float64}) -> ccall(_natfn(L, name, xv), Cint,
            (Int64, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Cint, Ptr{Float64}, Ptr{Float64}),
            nobs, _natptr(idx), _natptr(yres), _natptr(w), _natptr(b), rod, _natptr(xv), out)
    end
    if isobj
        f = xv -> (_natcheck(sq(:exn_ba_sqobj, xv, pointer(obuf)), :exn_ba_sqobj); obuf[1])
        grad! = (g, xv) -> (fill!(g, zero(eltype(g))); _natcheck(sq(:exn_ba_sqgrad, xv, _natptr(g)), :exn_ba_sqgrad); g)
        hess! = (vals, xv) -> (_natcheck(sq(:exn_ba_sqhess, xv, _natptr(vals)), :exn_ba_sqhess); vals)
        hvp! = (Hv, xv, v) -> (fill!(Hv, zero(eltype(Hv))); hb = _scratch!(hbuf, nhbuf); hess!(hb, xv); _nat_blockhv!(L, Hv, idx, hb, v, 12))
        sor = ExaModels.ScalarNonlinearOracle(;
            nvar = n, f = f, grad! = grad!, hvp! = hvp!, hess! = hess!,
            hess_rows = hr, hess_cols = hc, adapt = Val(false))
        c = ExaModels.objective(c, sor)
    else
        jr = Vector{Int}(undef, 12 * nobs)
        jc = Vector{Int}(undef, 12 * nobs)
        let p = 0
            for (i, o) in enumerate(obs), a in 1:12
                p += 1
                jr[p], jc[p] = i, o.idx[a]
            end
        end
        conhess! = _dense_out((vals, xv, y) -> begin
            rc = ccall(_natfn(L, :exn_ba_conhess, xv), Cint,
                       (Int64, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Cint, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
                       nobs, _natptr(idx), _natptr(yres), _natptr(w), rod, _natptr(xv), _natptr(y), _natptr(vals))
            _natcheck(rc, :exn_ba_conhess)
            vals
        end)
        vor = ExaModels.VectorNonlinearOracle(;
            nvar = n, ncon = nobs,
            jac_rows = jr, jac_cols = jc, hess_rows = hr, hess_cols = hc,
            lcon = zeros(T, nobs), ucon = zeros(T, nobs),
            f! = _dense_out((cv, xv) -> (_natcheck(sq(:exn_ba_cons, xv, _natptr(cv)), :exn_ba_cons); cv)),
            jac! = _dense_out((vals, xv) -> begin
                rc = ccall(_natfn(L, :exn_ba_jac, xv), Cint,
                           (Int64, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Cint, Ptr{Float64}, Ptr{Float64}),
                           nobs, _natptr(idx), _natptr(yres), _natptr(w), rod, _natptr(xv), _natptr(vals))
                _natcheck(rc, :exn_ba_jac)
                vals
            end),
            hess! = conhess!,
            hvp! = (Hv, xv, y, v) -> (fill!(Hv, zero(eltype(Hv))); hb = _scratch!(hbuf, nhbuf); conhess!(hb, xv, y); _nat_blockhv!(L, Hv, idx, hb, v, 12)),
            adapt = Val(false))
        c = ExaModels.constraint(c, vor)
    end
    return _finish_native(c)
end
