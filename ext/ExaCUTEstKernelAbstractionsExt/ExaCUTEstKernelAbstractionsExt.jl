# Native models evaluated from KernelAbstractions kernels, on any backend: the GPU ports of
# the external-Fortran problems (src/native/ holds their host ports and the functions both
# share). Loaded with KernelAbstractions, which every GPU backend loads.
module ExaCUTEstKernelAbstractionsExt

using ExaCUTEst
using ExaModels, ExaModelsSIF, NLPModels
using KernelAbstractions
import ForwardDiff, SpecialFunctions

# The kernel ports call the host ports' helpers and add methods to the builder functions
# ExaCUTEst declares: bring in every name ExaCUTEst defines.
for n in names(ExaCUTEst; all = true)
    s = string(n)
    (startswith(s, "#") || n in (:ExaCUTEst, :eval, :include) || isdefined(@__MODULE__, n)) && continue
    @eval import ExaCUTEst: $n
end

include("BA_gpu.jl")
include("COLLOC_gpu.jl")
include("JIMACK_gpu.jl")
include("LOGIT_gpu.jl")
include("RAYBENDS_gpu.jl")
include("SARO_gpu.jl")
include("HS67_85_kernel.jl")
include("HS88_92_kernel.jl")

__init__() = (ExaCUTEst._KERNELS[] = true; nothing)

end # module
