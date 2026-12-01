# JIMACK: the stored energy of a nonlinear elastic block, whose element
# function is external Fortran appended to JIMACK.SIF.
#
# The box [-1,1]x[-1,1]x[0,DELTA] is meshed with N x N x M trilinear hexahedra
# (N = 12, M = 6: 864 elements and 3549 variables, the deformed position of
# every grid node). Each element owns the 24 nodal values of its 8 vertices and
# returns a Gauss-quadrature approximation of the energy over its cell. The
# geometry that does not depend on the variables (shape-function gradients and
# taper constants at each quadrature point) is built here from the decoded
# SIF; the element values and derivatives come from the `exn_jimack_*` entry
# points of the native library (csrc/).
#
# Three properties of the Fortran are part of the definition and are
# reproduced:
#
#  1. The quadrature loop tests K1 where it should test J1 and I1, so there are
#     only two distinct quadrature points, the cell centre shifted by
#     -(DELX,DELY,DELZ) and by +(DELX,DELY,DELZ), each visited four times.
#  2. DELY is set to DX rather than HALFW*DY, so the quadrature points sit
#     outside the cell in y.
#  3. The GLOBALS constants DELTA = 0.1, EPS = 0.01 and W = 0.577350269189 are
#     bare literals, so gfortran rounds them through Float32. With that reading
#     (`fortran_literals = :single`, the default) the objective matches CUTEst
#     bit for bit; reading them as Float64 is off by 1.5e-8 relative.
#
# CUTEst stores the reciprocal group scale 1/17280 to 11 digits in OUTSDIF.d,
# so every CUTEst quantity for this problem is (1 - 6.4e-12) times the exactly
# scaled one. This model divides by 17280. test/native_verify.jl compares the
# model against the compiled Fortran and accounts for that factor.

"""
    JIMACK_EVARS

The 24 elemental variables of SIF element type `INTEGRAL`, ordered
`(AX, AY, AZ) x (LLL, LLU, LUL, LUU, ULL, ULU, UUL, UUU)`: vertex names in
lexicographic order with L < U (z fastest, x slowest), which is the order in
which the Fortran accumulates `grad u`. It is not the SIF's declaration order,
so the variables are gathered by name.
"""
const JIMACK_EVARS = (
    :AXLLL, :AXLLU, :AXLUL, :AXLUU, :AXULL, :AXULU, :AXUUL, :AXUUU,
    :AYLLL, :AYLLU, :AYLUL, :AYLUU, :AYULL, :AYULU, :AYUUL, :AYUUU,
    :AZLLL, :AZLLU, :AZLUL, :AZLUU, :AZULL, :AZULU, :AZUUL, :AZUUU,
)

"""
    JimackElement{T}

Everything one SIF `INTEGRAL` element needs that does NOT depend on the
variables.

`idx` holds the global index of each of [`JIMACK_EVARS`](@ref). `g1`/`g2` are
the shape-function gradients `G(vertex, dir)` at the two distinct quadrature
points, laid out as `(GX[1..8], GY[1..8], GZ[1..8])` over the vertices in the
order of [`JIMACK_EVARS`](@ref). `c1`/`c2` are the quadrature point's taper
constants `(0.45/V^2, 3.1*V^2, 3*log(V^2))`.

Two quadrature points, not eight: see the file header.
"""
struct JimackElement{T}
    idx::NTuple{24,Int}
    g1::NTuple{24,T}
    g2::NTuple{24,T}
    c1::NTuple{3,T}
    c2::NTuple{3,T}
end

# ---------------------------------------------------------------------------
# Building the per-element geometry

"""
    jimack_gauss(sgn, ...) -> (g, c)

The shape-function gradients and taper constants of one quadrature point: the
`PSI` calls of `IPHI` plus the `V`-dependent scalars of its energy, for the
cell-centre offset `sgn * (DELX, DELY, DELZ)` with `sgn = -1` or `+1`.

`g` is ordered `(GX[1..8], GY[1..8], GZ[1..8])` over the vertices in the
order of [`JIMACK_EVARS`](@ref). `PSI` ignores the vertex coordinates it is handed
and uses only the SIGNED cell widths (`DX` at a lower vertex, `-DX` at an
upper one) and the scaled origins `SXL = XL/DX` / `SXU = -XU/DX`, which is why
only those appear here.
"""
function jimack_gauss(sgn::Int, xmid::T, ymid::T, zmid::T,
                      delx::T, dely::T, delz::T, dx::T, dy::T, dz::T,
                      sxl::T, sxu::T, syl::T, syu::T, szl::T, szu::T,
                      epsv::T, delta::T) where {T}
    x = sgn < 0 ? xmid - delx : xmid + delx
    y = sgn < 0 ? ymid - dely : ymid + dely
    z = sgn < 0 ? zmid - delz : zmid + delz

    one_ = one(T)
    gx = Vector{T}(undef, 8)
    gy = Vector{T}(undef, 8)
    gz = Vector{T}(undef, 8)
    for v in 1:8
        # name order: x slowest, z fastest; 0 = lower (L), 1 = upper (U)
        vi = ((v - 1) >> 2) & 1
        vj = ((v - 1) >> 1) & 1
        vk = (v - 1) & 1
        dxv = vi == 0 ? dx : -dx
        dyv = vj == 0 ? dy : -dy
        dzv = vk == 0 ? dz : -dz
        sxv = vi == 0 ? sxl : sxu
        syv = vj == 0 ? syl : syu
        szv = vk == 0 ? szl : szu

        ex = x / dxv
        ey = y / dyv
        ez = z / dzv
        axy = one_ + szv
        axz = one_ + syv
        ayz = one_ + sxv
        ax = axy * axz
        ay = axy * ayz
        az = axz * ayz
        gx[v] = (-ax + axy * ey + axz * ez - ey * ez) / dxv
        gy[v] = (-ay + axy * ex + ayz * ez - ex * ez) / dyv
        gz[v] = (-az + axz * ex + ayz * ey - ex * ey) / dzv
    end

    vv = one_ - epsv * z / delta
    v2 = vv * vv
    c = (T(0.45) / v2, T(3.1) * v2, T(3) * log(v2))
    g = ntuple(t -> t <= 8 ? gx[t] : t <= 16 ? gy[t - 8] : gz[t - 16], Val(24))
    return g, c
end

"""
    jimack_elements(P, T; n, m, delta, epsv, w) -> Vector{JimackElement{T}}

Build one [`JimackElement`](@ref) per deferred `INTEGRAL` element of a
`sif_decode(...; external = :defer)` problem, in SIF group order.

`n`, `m` are the grid line counts and `delta`, `epsv`, `w` the three GLOBALS
constants in whichever reading the caller chose (see `jimack_model`). The
cell geometry follows `IEINT` statement for statement, including the
element-independent `DZ = DELTA/RM` and `DELZ = HALFW*DELTA/RM` that the SIF
recomputes inside `INDIVIDUALS`.
"""
function jimack_elements(P, ::Type{T}, elemnames; n::Int, m::Int,
                         delta::T, epsv::T, w::T) where {T}
    one_ = one(T)
    half = T(0.5)
    rm = T(m)
    rn = T(n)
    dx = T(2) / rn
    dy = dx
    halfw = half * w
    delx = w / rn
    dely = dx                      # the Fortran's `A DELY DX`; see the header
    dz = delta / rm
    delz = halfw * delta / rm

    els = Vector{JimackElement{T}}(undef, length(elemnames))
    for (p, ename) in enumerate(elemnames)
        e = P.elements[ename]
        # `A I INT( RI )` on `RI = I + 0.1`
        i = trunc(Int, e.parvals[:RI])
        j = trunc(Int, e.parvals[:RJ])
        k = trunc(Int, e.parvals[:RK])
        (0 <= i < n && 0 <= j < n && 0 <= k < m) ||
            error("JIMACK: element $ename has (I,J,K) = ($i,$j,$k), outside " *
                  "the $(n)x$(n)x$(m) grid")
        idx = ntuple(t -> e.varmap[JIMACK_EVARS[t]], Val(24))
        length(unique(idx)) == 24 ||
            error("JIMACK: element $ename does not map its 24 elemental " *
                  "variables to 24 distinct problem variables")

        xl = -one_ + dx * T(i)
        yl = -one_ + dy * T(j)
        zl = dz * T(k)
        xu = xl + dx
        yu = yl + dy
        zu = zl + dz
        xmid = half * (xl + xu)
        ymid = half * (yl + yu)
        zmid = half * (zl + zu)
        sxl = xl / dx
        syl = yl / dy
        szl = zl / dz
        sxu = -xu / dx
        syu = -yu / dy
        szu = -zu / dz

        g1, c1 = jimack_gauss(-1, xmid, ymid, zmid, delx, dely, delz, dx, dy, dz,
                              sxl, sxu, syl, syu, szl, szu, epsv, delta)
        g2, c2 = jimack_gauss(+1, xmid, ymid, zmid, delx, dely, delz, dx, dy, dz,
                              sxl, sxu, syl, syu, szl, szu, epsv, delta)
        els[p] = JimackElement{T}(idx, g1, g2, c1, c2)
    end
    return els
end

# ---------------------------------------------------------------------------
# Assembly

# ---------------------------------------------------------------------------
# Assembly

"""
    jimack_model(; T = Float64, backend = nothing,
                   fortran_literals = :single) -> ExaModel

Build JIMACK as an `ExaModel` whose objective callbacks call the native library
rather than the compiled Fortran. `T` must be `Float64`.

Unconstrained, 3549 variables, no bounds. The objective is the sum of the 864
element energies divided by the SIF group scale `2*M*N^2/DELTA = 17280`, and
goes in as a single `ScalarNonlinearOracle` with an explicit `hess!`. The
Hessian sparsity is one 24 x 24 lower-triangle block per element (259200
entries, duplicates summed by the consumer), which assembles to the same matrix
as CUTEst's 118824 deduplicated entries.

`fortran_literals` selects how the three bare GLOBALS constants are read:
`:single` (the default) rounds them through Float32 as gfortran does and
reproduces CUTEst; `:double` reads them as Float64. See the file header.
"""
function jimack_model(; T = Float64, backend = nothing,
                      fortran_literals::Symbol = :single)
    L = _loader()

    P = ExaModelsSIF.sif_decode(sif_problem_path("JIMACK"); external = :defer)
    P.external_types == Dict("INTEGRAL" => :IEINT) || error(
        "JIMACK: expected a single deferred INTEGRAL element type calling " *
        "IEINT, found $(P.external_types)")
    all(==(1.0), P.varscale) || error("JIMACK: variable scaling is not supported here")
    length(P.grouporder) == 1 ||
        error("JIMACK: expected 1 group, found $(length(P.grouporder))")
    gn = only(P.grouporder)
    g = P.groups[gn]
    (g.kind == 'N' && isempty(g.lin) && g.constant == 0.0 && g.range_ === nothing &&
     isempty(g.gparvals)) || error("JIMACK: unexpected objective group shape")
    all(==(1.0), last.(g.elems)) ||
        error("JIMACK: objective group weights its elements by " *
              "$(unique(last.(g.elems))); expected all 1")
    elemnames = first.(g.elems)

    # The grid, from the elements rather than from the Fortran's PARAMETER
    # statement, so a re-parameterized instance is caught instead of silently
    # mis-meshed. `(I,J,K)` runs over 0:N-1 x 0:N-1 x 0:M-1.
    ijk = [(trunc(Int, P.elements[en].parvals[:RI]),
            trunc(Int, P.elements[en].parvals[:RJ]),
            trunc(Int, P.elements[en].parvals[:RK])) for en in elemnames]
    n = maximum(first, ijk) + 1
    nj = maximum(t -> t[2], ijk) + 1
    m = maximum(last, ijk) + 1
    n == nj || error("JIMACK: the grid is $n x $nj in x,y; the Fortran assumes N x N")
    nvar = length(P.varnames)
    (length(elemnames) == n * n * m && nvar == 3 * (n + 1)^2 * (m + 1)) || error(
        "JIMACK: $(length(elemnames)) elements and $nvar variables do not match " *
        "an $(n)x$(n)x$(m) grid")

    # DELTA appears twice: as a proper double in the DATA sections (where it
    # sets this scale) and as a bare literal in the Fortran GLOBALS. The SIF
    # says in both places that they must agree; check it, then round the
    # Fortran's copy.
    delta_data = 2 * m * n^2 / g.scale
    isapprox(delta_data, 0.1; rtol = 1e-12) || error(
        "JIMACK: the group scale implies DELTA = $delta_data, but the appended " *
        "Fortran hard-codes 0.1; the SIF requires the two to agree")

    lit = if fortran_literals === :single
        # what gfortran does with a bare real literal
        v -> T(Float64(Float32(v)))
    elseif fortran_literals === :double
        v -> T(v)
    else
        error("JIMACK: fortran_literals must be :single or :double, got " *
              "$(repr(fortran_literals))")
    end
    delta = lit(0.1)
    epsv = lit(0.01)
    w = lit(0.577350269189)

    els = jimack_elements(P, T, elemnames; n, m, delta, epsv, w)
    scale = T(g.scale)
    T === Float64 || error("JIMACK: the native library evaluates in Float64")
    A(v) = ExaModels.convert_array(v, backend)
    ne = length(els)
    idx = A(Int32[e.idx[t] for t in 1:24, e in els])
    g1 = A(Float64[e.g1[t] for t in 1:24, e in els]); g2 = A(Float64[e.g2[t] for t in 1:24, e in els])
    c1 = A(Float64[e.c1[t] for t in 1:3, e in els]); c2 = A(Float64[e.c2[t] for t in 1:3, e in els])
    hbuf = A(zeros(T, 300 * ne))

    # One 24 x 24 lower-triangle block per element, duplicates summed by the consumer.
    hr = Vector{Int}(undef, 300 * ne)
    hc = Vector{Int}(undef, 300 * ne)
    let p = 0
        for e in els, i in 1:24, j in 1:i
            p += 1
            I, J = e.idx[i], e.idx[j]
            hr[p], hc[p] = max(I, J), min(I, J)
        end
    end

    jim(name, xv, out::Ptr{Float64}) = ccall(_natfn(L, name, xv), Cint,
        (Int64, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Float64, Ptr{Float64}, Ptr{Float64}),
        ne, _natptr(idx), _natptr(g1), _natptr(g2), _natptr(c1), _natptr(c2), Float64(scale), _natptr(xv), out)
    jim(name, xv, out::Base.RefValue{Float64}) = ccall(_natfn(L, name, xv), Cint,
        (Int64, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Float64, Ptr{Float64}, Ref{Float64}),
        ne, _natptr(idx), _natptr(g1), _natptr(g2), _natptr(c1), _natptr(c2), Float64(scale), _natptr(xv), out)

    f = xv -> (o = Ref(0.0); _natcheck(jim(:exn_jimack_obj, xv, o), :exn_jimack_obj); o[])
    grad! = (gv, xv) -> (fill!(gv, zero(eltype(gv))); _natcheck(jim(:exn_jimack_grad, xv, _natptr(gv)), :exn_jimack_grad); gv)
    hess! = (vals, xv) -> (_natcheck(jim(:exn_jimack_hess, xv, _natptr(vals)), :exn_jimack_hess); vals)
    hvp! = (Hv, xv, v) -> (fill!(Hv, zero(eltype(Hv))); hess!(hbuf, xv); _nat_blockhv!(L, Hv, idx, hbuf, v, 24))

    c = ExaModels.ExaCore(T; backend)
    c, _ = ExaModels.add_var(c, nvar; start = P.x0, lvar = P.lvar, uvar = P.uvar)
    c = ExaModels.objective(c, ExaModels.ScalarNonlinearOracle(;
        nvar = nvar, f = f, grad! = grad!, hvp! = hvp!, hess! = hess!,
        hess_rows = hr, hess_cols = hc, adapt = Val(false)))
    return _finish_native(c)
end
