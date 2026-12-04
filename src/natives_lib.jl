# natives_lib.jl — the compiled library of the native models' external Fortran (csrc/).
#
# The host library comes from the lazy artifact `exacutest_natives`, released by the Natives
# workflow and pinned in Artifacts.toml, or from a locally built one named by the environment
# variable EXACUTEST_NATIVES_PATH or the preference `natives_path` (a development build of csrc/). The CUDA library, which also carries the
# host functions, is `exacutest_natives_cuda`, or the preference `natives_cuda_path`; device
# models use it through the CUDA extension.

function _natives_libpath(kind::Symbol)
    env, pref, art = kind === :cuda ?
        ("EXACUTEST_NATIVES_CUDA_PATH", "natives_cuda_path", "exacutest_natives_cuda") :
        ("EXACUTEST_NATIVES_PATH", "natives_path", "exacutest_natives")
    haskey(ENV, env) && return ENV[env]
    p = @load_preference(pref, nothing)
    p === nothing || return String(p)
    return joinpath(_artifact_root(art), "exacutest_natives", "lib", _NATIVES_FILE)
end

# libexacutest_natives.so, .dylib or .dll
const _NATIVES_FILE = "libexacutest_natives." * Libdl.dlext
# where a bundled library carries it: lib/julia, next to its Julia runtime, or bin/ on Windows,
# where the runtime's DLLs are
_bundled_natives_dir(root::AbstractString) =
    Sys.iswindows() ? joinpath(root, "bin") : joinpath(root, "lib", "julia")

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

# How a model's callbacks find the library. The callbacks capture one of these when the
# model is built.
#
# `PathLib` (an ordinary model) resolves the library from EXACUTEST_NATIVES_PATH, the
# preference, or the lazy artifact, and has a host and a CUDA library.
#
# `CompiledLib` (a core built for ExaModelsCompiler, see `_native_core`) is what a compiled
# library calls. It must pass `juliac --trim`, so it reaches no artifact or preference code:
# it opens EXACUTEST_NATIVES_PATH if set, else the copy a bundled library carries, else
# `libexacutest_natives.<dlext>` from the library search path, and has host functions only (a compiled device tier evaluates oracles on the
# host).
struct PathLib end
struct CompiledLib end

const _HOST_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
const _CUDA_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)
const _COMPILED_HANDLE = Ref{Ptr{Cvoid}}(C_NULL)

_loader() = _RETURN_CORE[] ? CompiledLib() : PathLib()

function _open_natives(r::Base.RefValue{Ptr{Cvoid}}, path::String)
    r[] == C_NULL || return r[]
    h = Libdl.dlopen(path)::Ptr{Cvoid}
    v = ccall(Libdl.dlsym(h, :exn_abi_version)::Ptr{Cvoid}, Int64, ())
    v == 1 || error("exacutest_natives: unexpected ABI version")
    r[] = h
    return h
end

_natives_handle(::PathLib, kind::Symbol) =
    _open_natives(kind === :cuda ? _CUDA_HANDLE : _HOST_HANDLE, _natives_libpath(kind)::String)
# A bundled library (`compile_all(...; bundle = true)`) carries the host library in its
# lib/julia (bin/ on Windows), next to its Julia runtime, whose Sys.BINDIR is the bundle's bin.
function _compiled_natives_path()
    p = get(ENV, "EXACUTEST_NATIVES_PATH", "")
    isempty(p) || return p
    b = joinpath(_bundled_natives_dir(joinpath(Sys.BINDIR, "..")), _NATIVES_FILE)
    return isfile(b) ? b : _NATIVES_FILE
end
_natives_handle(::CompiledLib, ::Symbol) = _open_natives(_COMPILED_HANDLE, _compiled_natives_path())

"The address of `sym` in the native library (`:host`, or `:cuda` for the device entry points)."
_exn(L, sym::Symbol, kind::Symbol = :host) = Libdl.dlsym(_natives_handle(L, kind), sym)::Ptr{Cvoid}

# Which library and entry point an array calls, and its address. Host arrays use the host
# functions; the CUDA extension adds methods for CuArray, which use the _d functions of the
# CUDA library with device pointers.
_natkind(::AbstractArray) = :host
_natptr(a::Array) = pointer(a)
_natfn(L::PathLib, name::Symbol, a::AbstractArray) =
    _natkind(a) === :host ? _exn(L, name, :host) : _exn(L, Symbol(name, :_d), _natkind(a))
_natfn(L::CompiledLib, name::Symbol, ::Array) = _exn(L, name)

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

# A scratch buffer of length n, allocated on first use rather than when the model is built,
# so that a compiled library does not store it.
_scratch!(r::Base.RefValue, n::Int) = (length(r[]) == n || (r[] = similar(r[], n)); r[])

_natcheck(rc, name) = rc == 0 || error("exacutest_natives: $name returned $rc")

# H v += blocks (K(K+1)/2 lower-triangle entries per element at the variables idx).
function _nat_blockhv!(L, hv, idx, vals, v, k::Int)
    ne = size(idx, 2)
    rc = ccall(_natfn(L, :exn_blockhv, hv), Cint, (Int64, Int64, Ptr{Int32}, Ptr{Float64}, Ptr{Float64}, Ptr{Float64}),
               ne, k, _natptr(idx), _natptr(vals), _natptr(v), _natptr(hv))
    _natcheck(rc, :exn_blockhv)
    return hv
end
