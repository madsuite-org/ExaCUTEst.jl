# natives_lib.jl — the compiled library of the native models' external Fortran (csrc/).
#
# The host library comes from the lazy artifact `exacutest_natives`, released by the Natives
# workflow and pinned in Artifacts.toml, or from a locally built one named by the environment
# variable EXACUTEST_NATIVES_PATH or the preference `natives_path` (a development build of csrc/). The CUDA library, which also carries the
# host functions, is `exacutest_natives_cuda`, or the preference `natives_cuda_path`; device
# models use it through the CUDA extension.

const _NATIVES_HANDLES = Dict{Symbol,Ptr{Cvoid}}()

function _natives_libpath(kind::Symbol)
    env, pref, art = kind === :cuda ?
        ("EXACUTEST_NATIVES_CUDA_PATH", "natives_cuda_path", "exacutest_natives_cuda") :
        ("EXACUTEST_NATIVES_PATH", "natives_path", "exacutest_natives")
    haskey(ENV, env) && return ENV[env]
    p = @load_preference(pref, nothing)
    p === nothing || return String(p)
    return joinpath(_artifact_root(art), "exacutest_natives", "lib", "libexacutest_natives.so")
end

"""
    set_natives_path(path; cuda = false)

Use a locally built native library (`csrc/`) instead of the released one, by setting the
preference `natives_path` (or `natives_cuda_path`). Takes effect in a new session; `nothing`
removes the preference.
"""
function set_natives_path(path::Union{Nothing,AbstractString}; cuda::Bool = false)
    @set_preferences!((cuda ? "natives_cuda_path" : "natives_path") => path)
    return nothing
end

function _natives_handle(kind::Symbol = :host)
    get!(_NATIVES_HANDLES, kind) do
        h = Libdl.dlopen(_natives_libpath(kind))
        v = ccall(Libdl.dlsym(h, :exn_abi_version), Int64, ())
        v == 1 || error("exacutest_natives ABI $v, expected 1")
        h
    end
end

"The address of `sym` in the native library (`:host`, or `:cuda` for the device entry points)."
_exn(sym::Symbol, kind::Symbol = :host) = Libdl.dlsym(_natives_handle(kind), sym)

# Which library and entry point an array calls, and its address. Host arrays use the host
# functions; the CUDA extension adds methods for CuArray, which use the _d functions of the
# CUDA library with device pointers.
_natkind(::AbstractArray) = :host
_natptr(a::Array) = pointer(a)
_natfn(name::Symbol, a::AbstractArray) =
    _natkind(a) === :host ? _exn(name, :host) : _exn(Symbol(name, :_d), _natkind(a))

# The first entry of a (possibly device) vector, as a host value.
_nat_first(y::AbstractArray) = y[1]

# ExaModels may pass a callback a view into a larger buffer as its output, for example
# `view(hessbuffer, hess_idx)` in a device `hprod!`. The library writes through a pointer
# into a dense array, so such an output is computed into a dense temporary and copied in.
_natdense(::Array) = true
_natdense(::AbstractArray) = false
_dense_out(f!) = (out, args...) -> begin
    _natdense(out) && return f!(out, args...)
    tmp = similar(out)
    f!(tmp, args...)
    out .= tmp
    return out
end

_natcheck(rc, name) = rc == 0 || error("exacutest_natives: $name returned $rc")

# H v += blocks (K(K+1)/2 lower-triangle entries per element at the variables idx).
function _nat_blockhv!(hv, idx, vals, v, k::Int)
    ne = size(idx, 2)
    rc = ccall(_natfn(:exn_blockhv, hv), Cint, (Int64, Int64, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
               ne, k, _natptr(idx), _natptr(vals), _natptr(v), _natptr(hv))
    _natcheck(rc, :exn_blockhv)
    return hv
end
