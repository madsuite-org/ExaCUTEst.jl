# julia csrc/pin_artifacts.jl TAG [DIST]
#
# Bind the native library tarballs of release TAG (natives-vN) into Artifacts.toml as lazy
# artifacts: exacutest_natives (host) and exacutest_natives_cuda. The tarballs are read from
# DIST if given, else downloaded from the release.
using Pkg, SHA, Downloads
import Pkg.Artifacts: bind_artifact!

tag = ARGS[1]
repo = get(ENV, "GITHUB_REPOSITORY", "madsuite-org/ExaCUTEst.jl")
toml = joinpath(@__DIR__, "..", "Artifacts.toml")
files = (("exacutest_natives", "exacutest_natives-linux-x86_64.tar.gz"),
         ("exacutest_natives_cuda", "exacutest_natives-linux-x86_64-cuda.tar.gz"))

mktempdir() do tmp
    dist = length(ARGS) >= 2 ? ARGS[2] : tmp
    for (name, file) in files
        url = "https://github.com/$repo/releases/download/$tag/$file"
        path = joinpath(dist, file)
        isfile(path) || Downloads.download(url, path)
        sha = bytes2hex(open(sha256, path))
        tree = mktempdir() do d
            run(`tar -xzf $path -C $d`)
            Base.SHA1(Pkg.GitTools.tree_hash(d))
        end
        bind_artifact!(toml, name, tree; download_info = [(url, sha)], lazy = true, force = true)
        println(name, ": ", tree, " ", sha)
    end
end
