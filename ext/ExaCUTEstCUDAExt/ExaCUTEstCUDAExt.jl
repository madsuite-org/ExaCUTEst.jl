# Precompiles the problems of the precompile set on NVIDIA GPUs (CUDA) (see src/precompile.jl).
# Needs a functional device at precompile time.
# Below Julia 1.12 the stored GPU code does not load or does not help, so the
# workload is skipped there.
module ExaCUTEstCUDAExt

import ExaCUTEst
import CUDA
import PrecompileTools

# Native-library calls on CUDA arrays: the device entry points (_d) of the CUDA build of the
# native library, with device pointers.
ExaCUTEst._natkind(::CUDA.CuArray) = :cuda
ExaCUTEst._natptr(a::CUDA.CuArray{T}) where {T} = reinterpret(Ptr{T}, pointer(a))
ExaCUTEst._nat_first(y::CUDA.CuArray) = Array(view(y, 1:1))[1]
ExaCUTEst._natdense(::CUDA.CuArray) = true

PrecompileTools.@compile_workload begin
    if VERSION >= v"1.12" && ExaCUTEst.PRECOMPILE && CUDA.functional()
        ExaCUTEst._precompile_workload(CUDA.CUDABackend())
    end
end

end
