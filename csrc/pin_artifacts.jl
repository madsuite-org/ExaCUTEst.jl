# pin_artifacts.jl TAG DIST: bind the native library tarballs of release TAG (in DIST) into
# Artifacts.toml as lazy artifacts: exacutest_natives (host) and exacutest_natives_cuda.
using Pkg, SHA
import Pkg.Artifacts: bind_artifact!
tag, dist = ARGS
repo = get(ENV, "GITHUB_REPOSITORY", "madsuite-org/ExaCUTEst.jl")
toml = joinpath(@__DIR__, "..", "Artifacts.toml")
for (name, file) in (("exacutest_natives", "exacutest_natives-linux-x86_64.tar.gz"),
                     ("exacutest_natives_cuda", "exacutest_natives-linux-x86_64-cuda.tar.gz"))
    path = joinpath(dist, file)
    sha = bytes2hex(open(sha256, path))
    tree = mktempdir() do d
        run(`tar -xzf $path -C $d`)
        Base.SHA1(Pkg.GitTools.tree_hash(d))
    end
    url = "https://github.com/$repo/releases/download/$tag/$file"
    bind_artifact!(toml, name, tree; download_info = [(url, sha)], lazy = true, force = true)
    println(name, ": ", tree, " ", sha)
end
