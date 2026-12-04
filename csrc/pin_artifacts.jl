# julia csrc/pin_artifacts.jl TAG [DIST]
#
# Bind the native library tarballs of release TAG (natives-vN) into Artifacts.toml as lazy
# artifacts: exacutest_natives (host), one entry per platform, and exacutest_natives_cuda (Linux
# x86_64). The tarballs are read from DIST if given, else downloaded from the release; a
# platform the release has no tarball for is left out.
using Pkg, SHA, Downloads
import Pkg.Artifacts: bind_artifact!, unbind_artifact!
using Base.BinaryPlatforms: Platform

tag = ARGS[1]
repo = get(ENV, "GITHUB_REPOSITORY", "madsuite-org/ExaCUTEst.jl")
toml = joinpath(@__DIR__, "..", "Artifacts.toml")
files = (("exacutest_natives", "linux-x86_64", Platform("x86_64", "linux")),
         ("exacutest_natives", "linux-aarch64", Platform("aarch64", "linux")),
         ("exacutest_natives", "macos-aarch64", Platform("aarch64", "macos")),
         ("exacutest_natives", "windows-x86_64", Platform("x86_64", "windows")),
         ("exacutest_natives_cuda", "linux-x86_64-cuda", Platform("x86_64", "linux")))

mktempdir() do tmp
    dist = length(ARGS) >= 2 ? ARGS[2] : tmp
    # an artifact bound before for every platform at once (natives-v1) is bound per platform now
    for name in unique(first.(files))
        unbind_artifact!(toml, name)
    end
    for (name, plat, platform) in files
        file = "exacutest_natives-$plat.tar.gz"
        url = "https://github.com/$repo/releases/download/$tag/$file"
        path = joinpath(dist, file)
        if !isfile(path)
            try
                Downloads.download(url, path)
            catch
                println(name, " ", plat, ": not in ", tag, ", left out")
                continue
            end
        end
        sha = bytes2hex(open(sha256, path))
        tree = mktempdir() do d
            run(`tar -xzf $path -C $d`)
            Base.SHA1(Pkg.GitTools.tree_hash(d))
        end
        bind_artifact!(toml, name, tree; platform, download_info = [(url, sha)], lazy = true, force = true)
        println(name, " ", plat, ": ", tree, " ", sha)
    end
end
