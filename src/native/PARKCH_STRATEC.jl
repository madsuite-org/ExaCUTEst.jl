# PARKCH and STRATEC.
#
# Both files append the same `SUBROUTINE HIELOW` as AKIVA and HIELOW (the
# value loop is identical; the files differ in sizes and in one line of the
# hand-coded Hessian recursion, which is not used here), so they share
# `hielow_parse` and the library-backed builder in `src/native/LOGIT.jl`.
#
#   PARKCH   15 coefficients (BET1..BET14, THE1), 1386 observations,
#            20 attributes, a 7-node three-level tree.
#   STRATEC  10 coefficients (BET1..BET9, THE1), 1573 observations,
#            11 attributes, a 10-node tree whose three nests share THE1.
#
# Their attributes are integer constants, which convert to double exactly, so
# the single-precision rounding HIELOW needs changes nothing here.
#
# The SIF's `G` and `H` routines recompute the whole sample for every gradient
# component and Hessian entry (a caching flag is set just before it is
# tested), which makes CUTEst's Hessian take about 0.5 s on PARKCH. The library
# computes the full Hessian in one pass.

"""
    parkch_stratec_model(name; T = Float64, backend = nothing) -> ExaModel

Build PARKCH or STRATEC with its objective evaluated by the native library.

Variables, bounds, start point and the element's variable map come from
`sif_decode(...; external = :defer)`; the tree and the estimation sample from
[`hielow_parse`](@ref) reading the `DATA` statements in the same file. `T`
must be `Float64`.
"""
function parkch_stratec_model(name::AbstractString; T = Float64, backend = nothing)
    name in ("PARKCH", "STRATEC") ||
        error("parkch_stratec_model handles PARKCH and STRATEC, not $name")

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
    # PARKCH maps B15 -> THE1 and STRATEC maps B10 -> THE1, which is also the
    # index the tree's THETA entries point at; `hielow_parse` already checked
    # THETA <= NCOEF, so a mismatch here would be a variable-map surprise.
    idx = ntuple(i -> e.varmap[Symbol(:B, i)], d.ncoef)
    length(unique(idx)) == d.ncoef ||
        error("$name: B1..B$(d.ncoef) do not map to distinct variables")
    return _hielow_native_model(name, P, d, idx, w, g.constant; T, backend)
end

"""
    parkch_model(; T = Float64, backend = nothing) -> ExaModel

PARKCH -- a 15-coefficient, 1386-observation three-level nested logit fitted to
a stated-preference parking survey in Namur -- as a native `ExaModel`. Its SIF
file is the largest in the collection (34670 lines, almost all of it the
estimation sample as Fortran `DATA`). See [`parkch_stratec_model`](@ref).
"""
parkch_model(; kwargs...) = parkch_stratec_model("PARKCH"; kwargs...)

"""
    stratec_model(; T = Float64, backend = nothing) -> ExaModel

STRATEC -- a 10-coefficient, 1573-observation nested logit over three nests
sharing one log-sum scale, fitted to a parking-choice study in Brussels -- as a
native `ExaModel`. Second largest SIF file in the collection (24339 lines). See
[`parkch_stratec_model`](@ref).
"""
stratec_model(; kwargs...) = parkch_stratec_model("STRATEC"; kwargs...)
