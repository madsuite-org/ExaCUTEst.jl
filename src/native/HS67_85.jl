# HS67 and HS85: Hock and Schittkowski problems whose elements are external
# Fortran.
#
# Each SIF appends one Fortran routine that computes a cascade of intermediate
# quantities ("slots") from the same few variables: Y2..Y8 and Y2*Y5 from three
# variables for HS67, Y(1..20) and C(1..19) from five for HS85. Each group adds
# linear terms and weighted slots and subtracts its constant. The slot values
# and their derivatives come from the `exn_hs67_slots` and `exn_hs85_slots`
# entry points of the native library (csrc/), and the rows are assembled here.
#
# The library reproduces the Fortran as written. HS67 resolves Y2 and Y4 by the
# Fortran's fixed-point iterations with its absolute 0.001 stopping rule, and
# returns the iterate before the failing step; solving the quadratics in closed
# form changes the objective at x0 in the fourth digit. HS67's bare constants
# are default REAL in Fortran, so they are rounded through Float32
# (`single_literals = true`); that reading reproduces CUTEst's objective at x0
# to all 16 digits, and reading them as Float64 is off by 6.4e-4.
#
# The derivatives are those of the values, which is not what CUTEst returns in
# two places. HS67's hand-coded gradient uses separately rounded derivative
# constants and differs from the derivative of its own value by about 5e-8.
# HS85's hand-coded Hessian drops two minus signs (in the second derivatives of
# Y15 and Y12), which puts its Hessian off by up to 5e-3. test/native_verify.jl
# compares against the compiled Fortran and records both.
#
# The 14 (HS67) or 21 (HS85) rows go into one `VectorNonlinearOracle` in SIF
# group order, and the objective, linear terms and group constant included,
# into a `ScalarNonlinearOracle`. Every element reads all of the problem's
# variables, so the Jacobian has a dense block per element and the Hessian
# sparsity is one lower triangle of the n x n block; the constraint Hessian is
# one call with the multipliers summed into a weight per slot.

"HS67 element type name -> slot of the library's output."
const HS67_SLOTS = Dict("Y2" => 1, "Y3" => 2, "Y4" => 3, "Y5" => 4,
                        "Y6" => 5, "Y7" => 6, "Y8" => 7, "Y2Y5" => 8)

"The three elemental variables of every HS67 element type, in SIF order."
const HS67_EVARS = (:U1, :U2, :U3)

"The five elemental variables of HS85's `Y`/`C` element types, in SIF order."
const HS85_EVARS = (:X1, :X2, :X3, :X4, :X5)

# ---------------------------------------------------------------------------
# Assembly

"""
    HSRow

One SIF group of an HS67/HS85 model after decoding: its linear terms (variable
index, coefficient), the element slots it reads (slot, weight) and the group
constant, which the row VALUE carries with a minus sign (CUTEst's convention,
matching `ExaModelsSIF.build_exa`).
"""
struct HSRow
    lin::Vector{Tuple{Int,Float64}}
    slots::Vector{Tuple{Int,Float64}}
    constant::Float64
end

"""
    _hs_rows(P, slotof) -> (objrow, conrows, connames, idx)

Split a `sif_decode(...; external = :defer)` problem into its objective group
and its constraint rows, resolving each element to a slot of the value
function through `slotof(element) -> Int`.

`idx` is the variable index of each elemental variable, shared by every
element -- these problems map the element's variables to the problem's
variables identically everywhere, and a disagreement is an error rather than
something to paper over. Group scales must be 1 (they are) because nothing
here divides by them.
"""
function _hs_rows(P, slotof, evars::NTuple{N,Symbol}) where {N}
    idx = nothing
    mk = function (gn)
        g = P.groups[gn]
        g.scale == 1.0 || error("$gn: group scale $(g.scale) is not supported here")
        lin = Tuple{Int,Float64}[(j, a) for (j, a) in g.lin]
        slots = Tuple{Int,Float64}[]
        for (en, w) in g.elems
            e = P.elements[en]
            ix = ntuple(a -> e.varmap[evars[a]], Val(N))
            if idx === nothing
                idx = ix
            else
                idx == ix || error("element $en maps its variables to $ix, " *
                                   "but an earlier element used $idx")
            end
            push!(slots, (slotof(e), w))
        end
        return HSRow(lin, slots, g.constant)
    end

    objname = nothing
    connames = String[]
    for gn in P.grouporder
        if P.groups[gn].kind == 'N'
            objname === nothing || error("more than one objective group")
            objname = gn
        else
            push!(connames, gn)
        end
    end
    objname === nothing && error("no objective group")
    objrow = mk(objname)
    conrows = [mk(gn) for gn in connames]
    idx === nothing && error("no external elements found")
    return objrow, conrows, connames, idx
end

"Row bounds for a decoded group, with the constant folded into the value."
function _hs_bounds(g, ::Type{T}) where {T}
    r = g.range_
    if g.kind == 'E'
        r === nothing && return (zero(T), zero(T))
        return r >= 0 ? (zero(T), T(r)) : (T(r), zero(T))
    elseif g.kind == 'G'
        return (zero(T), r === nothing ? T(Inf) : T(abs(r)))
    elseif g.kind == 'L'
        return (r === nothing ? T(-Inf) : T(-abs(r)), zero(T))
    end
    error("unexpected constraint kind $(g.kind)")
end

"""
    NativeSlots{N,NS}(which, single)

The slot function of HS67 (`which = :hs67`, N = 3, NS = 8) or HS85 (`:hs85`, 5, 39) as the
native library evaluates it: callable on the element's variables for the slot values, with
`_slot_jac` and `_slot_hess` methods for its derivatives. `single` is HS67's
reading of the Fortran literals (rounded through Float32, CUTEst's reading).
"""
struct NativeSlots{N,NS,L}
    which::Symbol
    single::Bool
    lib::L
end
NativeSlots{N,NS}(which::Symbol, single::Bool) where {N,NS} =
    (L = _loader(); NativeSlots{N,NS,typeof(L)}(which, single, L))

function _natslots!(p::NativeSlots, x::Vector{Float64}, vals, jac, w, hessw)
    L = p.lib
    P(a) = a === nothing ? Ptr{Float64}(C_NULL) : pointer(a)
    rc = p.which === :hs67 ?
        ccall(_exn(L, :exn_hs67_slots), Cint, (Ptr{Float64}, Cint, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
              x, Cint(p.single), P(vals), P(jac), P(w), P(hessw)) :
        ccall(_exn(L, :exn_hs85_slots), Cint, (Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
              x, P(vals), P(jac), P(w), P(hessw))
    _natcheck(rc, p.which)
    return nothing
end

function (p::NativeSlots{N,NS})(v::NTuple{N}) where {N,NS}
    out = Vector{Float64}(undef, NS)
    _natslots!(p, Float64[v[i] for i in 1:N], out, nothing, nothing, nothing)
    return ntuple(s -> out[s], Val(NS))
end

function _slot_jac(p::NativeSlots{N,NS}, v::NTuple{N,Float64}) where {N,NS}
    J = Vector{Float64}(undef, NS * N)
    _natslots!(p, Float64[v[i] for i in 1:N], nothing, J, nothing, nothing)
    return ntuple(s -> ntuple(a -> J[N * (s - 1) + a], Val(N)), Val(NS))
end

function _slot_hess(p::NativeSlots{N,NS}, v::NTuple{N,Float64}, w::NTuple{NS,Float64}) where {N,NS}
    h = Vector{Float64}(undef, N * (N + 1) ÷ 2)
    _natslots!(p, Float64[v[i] for i in 1:N], nothing, nothing, Float64[w[i] for i in 1:NS], h)
    lt(a, b) = a >= b ? h[a * (a - 1) ÷ 2 + b] : h[b * (b - 1) ÷ 2 + a]
    return ntuple(a -> ntuple(b -> lt(a, b), Val(N)), Val(N))
end

"""
    _hs_oracle_model(P, vals, slotof, evars, nslot; T) -> ExaModel

Build an HS67/HS85-shaped model: one `ScalarNonlinearOracle` objective and one
`VectorNonlinearOracle` holding every constraint row in SIF group order.

`vals` is the `NativeSlots` slot function, `slotof` resolves a decoded
element to one of its slots, and `evars` names the element type's variables.
"""
function _hs_oracle_model(P, vals, slotof, evars::NTuple{N,Symbol},
                          ::Val{NS}; T = Float64, backend = nothing) where {N,NS}
    all(==(1.0), P.varscale) || error("variable scaling is not supported here")
    objrow, conrows, connames, idx = _hs_rows(P, slotof, evars)
    nvar = length(P.varnames)
    ncon = length(conrows)

    lcon = zeros(T, ncon)
    ucon = zeros(T, ncon)
    for (i, gn) in enumerate(connames)
        lo, hi = _hs_bounds(P.groups[gn], T)
        lcon[i] = lo <= -1e20 ? T(-Inf) : lo
        ucon[i] = hi >= 1e20 ? T(Inf) : hi
    end

    xt = (xv, E) -> ntuple(a -> E(xv[idx[a]]), Val(N))

    # --- objective: linear terms + weighted slots - constant, all in one
    # ScalarNonlinearOracle (ExaModels does not promise an expression
    # objective summed with an oracle one).
    objlin = objrow.lin
    objslots = objrow.slots
    objconst = objrow.constant
    objw = (E) -> ntuple(s -> begin
                             acc = zero(E)
                             for (sl, w) in objslots
                                 sl == s && (acc += E(w))
                             end
                             acc
                         end, Val(NS))

    fobj = function (xv)
        E = eltype(xv)
        out = vals(xt(xv, E))
        acc = -E(objconst)
        for (j, a) in objlin
            acc += E(a) * xv[j]
        end
        for (sl, w) in objslots
            acc += E(w) * out[sl]
        end
        return acc
    end

    gobj! = function (g, xv)
        E = eltype(g)
        fill!(g, zero(E))
        for (j, a) in objlin
            g[j] += E(a)
        end
        J = _slot_jac(vals, xt(xv, E))
        for (sl, w) in objslots
            p = J[sl]
            for a in 1:N
                g[idx[a]] += E(w) * p[a]
            end
        end
        return g
    end

    hvpobj! = function (Hv, xv, v)
        E = eltype(Hv)
        fill!(Hv, zero(E))
        H = _slot_hess(vals, xt(xv, E), objw(E))
        for a in 1:N
            acc = zero(E)
            for b in 1:N
                acc += H[a][b] * E(v[idx[b]])
            end
            Hv[idx[a]] += acc
        end
        return Hv
    end

    # one lower triangle of the n x n block the elements share
    hr = Int[]
    hc = Int[]
    for a in 1:N, b in 1:a
        push!(hr, max(idx[a], idx[b]))
        push!(hc, min(idx[a], idx[b]))
    end

    c = ExaModels.ExaCore(T; backend)
    c, _ = ExaModels.add_var(c, nvar; start = P.x0, lvar = P.lvar, uvar = P.uvar)
    sor = ExaModels.ScalarNonlinearOracle(;
        nvar = nvar, f = fobj, grad! = gobj!, hvp! = hvpobj!,
        hess_rows = copy(hr), hess_cols = copy(hc), adapt = Val(true))
    c = ExaModels.objective(c, sor)

    if ncon > 0
        # Jacobian sparsity: a row's linear terms, then a dense block of N for
        # every element it holds. Coordinate duplicates are summed by
        # ExaModels, so an overlap between the two would be harmless.
        jr = Int[]
        jc = Int[]
        for (i, row) in enumerate(conrows)
            for (j, _) in row.lin
                push!(jr, i); push!(jc, j)
            end
            for _ in row.slots, a in 1:N
                push!(jr, i); push!(jc, idx[a])
            end
        end

        f! = function (cv, xv)
            E = eltype(cv)
            out = vals(xt(xv, E))
            for (i, row) in enumerate(conrows)
                acc = -E(row.constant)
                for (j, a) in row.lin
                    acc += E(a) * xv[j]
                end
                for (sl, w) in row.slots
                    acc += E(w) * out[sl]
                end
                cv[i] = acc
            end
            return cv
        end

        jac! = function (jv, xv)
            E = eltype(jv)
            J = _slot_jac(vals, xt(xv, E))
            p = 0
            for row in conrows
                for (_, a) in row.lin
                    jv[p += 1] = E(a)
                end
                for (sl, w) in row.slots
                    g = J[sl]
                    for a in 1:N
                        jv[p += 1] = E(w) * g[a]
                    end
                end
            end
            return jv
        end

        # Every row reads the same variables, so sum the multipliers into one
        # weight per slot and take a single Hessian of that weighted sum.
        hess! = function (hv, xv, y)
            E = eltype(hv)
            w = ntuple(s -> begin
                           acc = zero(E)
                           for (i, row) in enumerate(conrows)
                               for (sl, ww) in row.slots
                                   sl == s && (acc += E(ww) * E(y[i]))
                               end
                           end
                           acc
                       end, Val(NS))
            H = _slot_hess(vals, xt(xv, E), w)
            p = 0
            for a in 1:N, b in 1:a
                hv[p += 1] = H[a][b]
            end
            return hv
        end

        vor = ExaModels.VectorNonlinearOracle(;
            nvar = nvar, ncon = ncon,
            jac_rows = jr, jac_cols = jc, hess_rows = hr, hess_cols = hc,
            lcon = lcon, ucon = ucon,
            f! = f!, jac! = jac!, hess! = hess!, adapt = Val(true))
        c = ExaModels.constraint(c, vor)
    end
    return _finish_native(c)
end

"""
    hs67_model(; T = Float64, backend = nothing, single_literals = true) -> ExaModel

HS67 (Colville's refinery / Hock-Schittkowski 67): minimize
`5.04 x1 + 0.035 x2 + 10 x3 - 0.063 Y2 Y5 + 3.36 Y3` subject to the fourteen
one-sided bounds on `Y2..Y8`, where the `Y` are the external Fortran's
intermediate quantities, two of them defined by a fixed-point iteration that
the native library reproduces step for step. `T` must be `Float64`.
`single_literals = false` reads the Fortran's bare constants as Float64, which
does not match CUTEst (see the file header).
"""
function hs67_model(; T = Float64, backend = nothing,
                    single_literals::Bool = true)
    P = ExaModelsSIF.sif_decode(sif_problem_path("HS67"); external = :defer)
    _hs67_check_types(P)
    T === Float64 || error("HS67: the native library evaluates in Float64")
    vals = NativeSlots{3,8}(:hs67, single_literals)
    return _hs_oracle_model(P, vals, _hs67_slotof, HS67_EVARS, Val(8); T, backend)
end

"Check that HS67's decode defers exactly the element types the library covers."
function _hs67_check_types(P)
    for (tname, fn) in P.external_types
        (haskey(HS67_SLOTS, tname) && fn === :HS67) || error(
            "HS67: expected deferred element types $(sort(collect(keys(HS67_SLOTS)))) " *
            "calling HS67, found $tname => $fn")
    end
    return nothing
end

"HS67 decoded element -> slot of the library's output."
_hs67_slotof(e) = get(HS67_SLOTS, e.etype) do
    error("HS67: element of unexpected type $(e.etype)")
end

"""
    hs85_model(; T = Float64, backend = nothing) -> ExaModel

HS85 (Hock-Schittkowski 85): maximize the net profit of a hypothetical
wood-pulp plant in five variables, with twenty-one rows -- one linear
(`1.5 x2 - x3 >= 0`) and twenty two-sided or one-sided bounds on the external
Fortran's `Y(1..20)`. The objective reads `Y5, Y12, Y13, Y14, Y16, Y17` and
`C18, C19` from the same cascade. `T` must be `Float64`.
"""
function hs85_model(; T = Float64, backend = nothing)
    P = ExaModelsSIF.sif_decode(sif_problem_path("HS85"); external = :defer)
    _hs85_check_types(P)
    T === Float64 || error("HS85: the native library evaluates in Float64")
    vals = NativeSlots{5,39}(:hs85, false)
    return _hs_oracle_model(P, vals, _hs85_slotof, HS85_EVARS, Val(39); T, backend)
end

"Check that HS85's decode defers exactly the element types the library covers."
function _hs85_check_types(P)
    for (tname, fn) in P.external_types
        (tname in ("Y", "C") && fn === :IFUN85) || error(
            "HS85: expected deferred Y/C element types calling IFUN85, found " *
            "$tname => $fn")
    end
    return nothing
end

"HS85 decoded element -> slot of the library's output (Y(i) is i, C(i) is 20 + i)."
function _hs85_slotof(e)
    i = Int(floor(e.parvals[:PI]))               # the Fortran's INT( PI )
    1 <= i <= 20 || error("HS85: element index $i out of 1:20")
    if e.etype == "Y"
        return i
    elseif e.etype == "C"
        i <= 19 || error("HS85: C element index $i out of 1:19")
        return 20 + i
    end
    error("HS85: element of unexpected type $(e.etype)")
end
