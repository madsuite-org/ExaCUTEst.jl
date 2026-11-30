# native.jl: hand-written ExaModels for problems the decoder cannot reach.
#
# A problem lands here only when its SIF file uses external Fortran, so
# sif_decode refuses it. All 34 such problems in the collection have an entry.
#
# Fortran that reads only element parameters is evaluated at build time and
# folded into an ordinary ExaModel (HS68/HS69, VANDANIUM*). Fortran that depends
# on the variables is reimplemented in the native library (csrc/, loaded by
# natives_lib.jl) and interfaced to ExaModels as an oracle; the files below
# decode each SIF, check its structure, and pass the element data to the
# library.
#
# Each entry is validated against a CUTEstModel of the same problem through
# ExaCUTEstModel (test/native_verify.jl).

include("native/HS68_69.jl")
include("native/BA.jl")
include("native/VANDANIUM.jl")
include("native/HS88_92.jl")
include("native/LOGIT.jl")
include("native/SARO.jl")
include("native/HS67_85.jl")
# after LOGIT.jl: PARKCH and STRATEC append the same SUBROUTINE HIELOW and reuse
# hielow_data and _hielow_native_model
include("native/PARKCH_STRATEC.jl")
include("native/JIMACK.jl")
include("native/COLLOC.jl")
include("native/RAYBENDS.jl")

"""
    NATIVE_MODELS :: Dict{String,Function}

External-Fortran problems and their native ExaModels implementations, by
problem name. `ExaCUTEstModel` builds these in place of a decoded model; every
one accepts a `backend`.
"""
const NATIVE_MODELS = Dict{String,Function}(
    "HS68" => hs68_model,
    "HS69" => hs69_model,
    (p => (; kwargs...) -> ba_oracle_model(p; kwargs...)
     for p in ("BA-L1", "BA-L1LS", "BA-L16", "BA-L16LS", "BA-L21", "BA-L21LS",
               "BA-L49", "BA-L49LS", "BA-L52", "BA-L52LS", "BA-L73", "BA-L73LS"))...,
    (p => (; kwargs...) -> vandanium_model(p; kwargs...)
     for p in ("VANDANIUMS", "VANDANMSLS"))...,
    "HS88" => hs88_model,
    "HS89" => hs89_model,
    "HS90" => hs90_model,
    "HS91" => hs91_model,
    "HS92" => hs92_model,
    "AKIVA" => akiva_model,
    "HIELOW" => hielow_model,
    "SARO" => saro_model,
    "SAROMM" => saromm_model,
    "HS67" => hs67_model,
    "HS85" => hs85_model,
    "PARKCH" => parkch_model,
    "STRATEC" => stratec_model,
    "JIMACK" => jimack_model,
    "CAR2" => car2_model,
    "ORBIT2" => orbit2_model,
    "RAYBENDS" => raybends_model,
    "BLEACHNG" => bleachng_model,
)

# Building an external-Fortran problem's ExaCore for compilation: the native builders end
# in `_finish_native`, which returns the core instead of the model while this is set.
# Build-time only, and not reentrant.
const _RETURN_CORE = Ref(false)

_finish_native(c; prod = :auto, kwargs...) =
    _RETURN_CORE[] ? c : ExaModels.ExaModel(c; prod = ExaModelsSIF.prodflag(prod, c), kwargs...)

function _native_core(build)
    _RETURN_CORE[] = true
    try
        return build()
    finally
        _RETURN_CORE[] = false
    end
end

"""
    NATIVE_CORES :: Dict{String,Function}

External-Fortran problems by name, mapped to a builder of the model's `ExaCore`
rather than the model, for compilation.
"""
const NATIVE_CORES = Dict{String,Function}(
    "BA-L1" => (; T = Float64, backend = nothing) -> _native_core(() -> ba_oracle_model("BA-L1"; T, backend)),
    "BA-L1LS" => (; T = Float64, backend = nothing) -> _native_core(() -> ba_oracle_model("BA-L1LS"; T, backend)),
    "BA-L16" => (; T = Float64, backend = nothing) -> _native_core(() -> ba_oracle_model("BA-L16"; T, backend)),
    "BA-L16LS" => (; T = Float64, backend = nothing) -> _native_core(() -> ba_oracle_model("BA-L16LS"; T, backend)),
    "BA-L21" => (; T = Float64, backend = nothing) -> _native_core(() -> ba_oracle_model("BA-L21"; T, backend)),
    "BA-L21LS" => (; T = Float64, backend = nothing) -> _native_core(() -> ba_oracle_model("BA-L21LS"; T, backend)),
    "BA-L49" => (; T = Float64, backend = nothing) -> _native_core(() -> ba_oracle_model("BA-L49"; T, backend)),
    "BA-L49LS" => (; T = Float64, backend = nothing) -> _native_core(() -> ba_oracle_model("BA-L49LS"; T, backend)),
    "BA-L52" => (; T = Float64, backend = nothing) -> _native_core(() -> ba_oracle_model("BA-L52"; T, backend)),
    "BA-L52LS" => (; T = Float64, backend = nothing) -> _native_core(() -> ba_oracle_model("BA-L52LS"; T, backend)),
    "BA-L73" => (; T = Float64, backend = nothing) -> _native_core(() -> ba_oracle_model("BA-L73"; T, backend)),
    "BA-L73LS" => (; T = Float64, backend = nothing) -> _native_core(() -> ba_oracle_model("BA-L73LS"; T, backend)),
    "HS67" => (; T = Float64, backend = nothing) -> _native_core(() -> hs67_model(; T, backend)),
    "HS85" => (; T = Float64, backend = nothing) -> _native_core(() -> hs85_model(; T, backend)),
    "HS88" => (; T = Float64, backend = nothing) -> _native_core(() -> hs88_model(; T, backend)),
    "HS89" => (; T = Float64, backend = nothing) -> _native_core(() -> hs89_model(; T, backend)),
    "HS90" => (; T = Float64, backend = nothing) -> _native_core(() -> hs90_model(; T, backend)),
    "HS91" => (; T = Float64, backend = nothing) -> _native_core(() -> hs91_model(; T, backend)),
    "HS92" => (; T = Float64, backend = nothing) -> _native_core(() -> hs92_model(; T, backend)),
    "AKIVA" => (; T = Float64, backend = nothing) -> _native_core(() -> akiva_model(; T, backend)),
    "HIELOW" => (; T = Float64, backend = nothing) -> _native_core(() -> hielow_model(; T, backend)),
    "PARKCH" => (; T = Float64, backend = nothing) -> _native_core(() -> parkch_model(; T, backend)),
    "STRATEC" => (; T = Float64, backend = nothing) -> _native_core(() -> stratec_model(; T, backend)),
    "SARO" => (; T = Float64, backend = nothing) -> _native_core(() -> saro_model(; T, backend)),
    "SAROMM" => (; T = Float64, backend = nothing) -> _native_core(() -> saromm_model(; T, backend)),
    "JIMACK" => (; T = Float64, backend = nothing) -> _native_core(() -> jimack_model(; T, backend)),
    "CAR2" => (; T = Float64, backend = nothing) -> _native_core(() -> car2_model(; T, backend)),
    "ORBIT2" => (; T = Float64, backend = nothing) -> _native_core(() -> orbit2_model(; T, backend)),
    "RAYBENDS" => (; T = Float64, backend = nothing) -> _native_core(() -> raybends_model(; T, backend)),
    "BLEACHNG" => (; T = Float64, backend = nothing) -> _native_core(() -> bleachng_model(; T, backend)),
    "HS68" => (; T = Float64, backend = nothing) -> _hs68_69_core(T, 1e-4, 1.0, 24.0; backend),
    "HS69" => (; T = Float64, backend = nothing) -> _hs68_69_core(T, 0.1, 1000.0, 4.0; backend),
    "VANDANIUMS" => (; T = Float64, backend = nothing) -> vandanium_core("VANDANIUMS"; T, backend),
    "VANDANMSLS" => (; T = Float64, backend = nothing) -> vandanium_core("VANDANMSLS"; T, backend),
)

"""
    native_problems() -> Vector{String}

Problems served by a hand-written ExaModel rather than by decoding: every
problem in [`external_fortran_problems`](@ref).
"""
native_problems() = sort(collect(keys(NATIVE_MODELS)))
