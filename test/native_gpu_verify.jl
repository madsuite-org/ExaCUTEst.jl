# Every native model on a CUDA device against the same model on the CPU.
#
# Run: julia --project=. test/native_gpu_verify.jl [PROBLEM ...]
# The script switches to the test/gpu environment, which has CUDA.
#
# The CPU model is the one test/native_verify.jl compares with the Fortran, so
# this puts the device on the same chain. Both evaluate the same C++ source
# (csrc/), the device through the `_d` entry points of the CUDA library.
# Scalar indexing is disabled, so a callback that falls back to a host loop
# over device arrays fails rather than running slowly.
#
# The comparison is at a perturbed point x, multipliers y and direction v:
# obj, grad, cons, jac_coord, hess_coord and hprod, each as the largest
# elementwise |device - host| / max(1, |host|). Results append to
# runs/native_gpu_verify.tsv as each problem finishes.
include(joinpath(@__DIR__, "gpu", "activate.jl"))
using ExaCUTEst, NLPModels, CUDA, Printf

CUDA.allowscalar(false)

const TSV = joinpath(@__DIR__, "..", "runs", "native_gpu_verify.tsv")
const TOL = 1e-8

rel(a, b) = maximum(abs.(Array(a) .- b) ./ max.(1, abs.(b)); init = 0.0)

function compare(name)
    h = ExaCUTEstModel(name)
    d = ExaCUTEstModel(name; backend = CUDABackend())
    n, m = h.meta.nvar, h.meta.ncon
    x = h.meta.x0 .+ 0.01 .* sin.(1:n)
    v = cos.(1:n)
    y = cos.(1:m)
    X, V, Y = CuArray(x), CuArray(v), CuArray(y)
    return (obj = abs(obj(d, X) - obj(h, x)) / max(1, abs(obj(h, x))),
            grad = rel(grad(d, X), grad(h, x)),
            cons = m > 0 ? rel(cons(d, X), cons(h, x)) : 0.0,
            jac = m > 0 ? rel(jac_coord(d, X), jac_coord(h, x)) : 0.0,
            hess = rel(hess_coord(d, X, Y), hess_coord(h, x, y)),
            hprod = rel(hprod(d, X, Y, V), hprod(h, x, y, v)))
end

names = isempty(ARGS) ? native_problems() : ARGS
mkpath(dirname(TSV))
nfail = 0
open(TSV, "a") do io
    for name in names
        line = try
            e = compare(name)
            worst = maximum(values(e))
            verdict = worst <= TOL ? "pass" : "FAIL"
            verdict == "pass" || (global nfail += 1)
            join([name, verdict, (@sprintf("%.1e", getfield(e, k)) for k in keys(e))...], '\t')
        catch err
            global nfail += 1
            join([name, "ERROR", first(split(sprint(showerror, err), '\n'))], '\t')
        end
        println(line)
        println(io, line)
        flush(io)
    end
end
println(nfail == 0 ? "all $(length(names)) pass" : "$nfail of $(length(names)) fail")
exit(nfail == 0 ? 0 : 1)
