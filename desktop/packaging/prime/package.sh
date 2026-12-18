#!/usr/bin/env bash
# Make a private sm90 evaluation archive. Only the named build outputs, notices
# and service scripts belong here. No weights, interpreter, cache, key or logs.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."
commit=3ea58b123c87a5a9f414fd9cd7476092655e6b8f
src=${RT_LLAMA_SOURCE:-$PWD/target/prime/llama-$commit}
build=${RT_LLAMA_BUILD:-$PWD/target/prime/llama-build}
gateway=${RT_GATEWAY_BIN:-$PWD/target/release/rt-gateway}
[[ $(uname -s -m) == "Linux x86_64" && $(git -C "$src" rev-parse HEAD) == "$commit" ]]
grep -Eq '^CMAKE_CUDA_ARCHITECTURES:[A-Z_]+=90$' "$build/CMakeCache.txt"
grep -q '^GGML_CUDA:BOOL=ON$' "$build/CMakeCache.txt"
grep -q '^LLAMA_USE_PREBUILT_UI:BOOL=OFF$' "$build/CMakeCache.txt"
[[ ! -e $build/ui/apps/chat/dist && -x $gateway && -x $build/bin/llama-server ]]
command -v patchelf >/dev/null
# A CPU-only gateway is never valid in this archive.
result=$(env -i RT_REQUIRE_CUDA=1 "$gateway" 2>&1 || true)
[[ $result == *"Missing RT_GATEWAY_TOKEN."* ]] || { echo 'Expected CUDA gateway.' >&2; exit 1; }
output=$PWD/target/packages
mkdir -p "$output"
stage=$(mktemp -d "$output/.inference.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
name=realtime-inference-linux-sm90
root=$stage/$name
mkdir -p "$root"/{bin,notices/llama.cpp,packaging/prime}
install -m 755 "$gateway" "$root/bin/rt-gateway"
install -m 755 "$build/bin/llama-server" "$root/bin/llama-server"
# Bundle only versioned objects and create the name the ELF loader requests.
for so in "$build"/bin/lib{ggml*,llama*,mtmd}.so*; do
    [[ -f $so && ! -L $so ]] || continue
    soname=$(patchelf --print-soname "$so")
    [[ $soname =~ ^lib(ggml|llama|mtmd)[a-zA-Z0-9._-]*\.so(\.[0-9]+)*$ ]]
    install -m 755 "$so" "$root/bin/$soname"
done
for executable in "$root"/bin/*; do
    patchelf --set-rpath '$ORIGIN' "$executable"
    [[ $(patchelf --print-rpath "$executable") == '$ORIGIN' ]]
done
for executable in "$root"/bin/{llama-server,rt-gateway}; do
    libraries=$(ldd "$executable")
    if [[ $libraries == *"not found"* || $libraries == *"$build/"* ]]; then
        echo "Missing or non-relocatable inference dependency" >&2
        exit 1
    fi
done
install -m 755 packaging/prime/{bootstrap.sh,serve.sh,voice.sh,models.sh} "$root/packaging/prime/"
install -m 644 packaging/prime/supervisor.py "$root/packaging/prime/"
cp "$src/LICENSE" "$src"/licenses/LICENSE* "$root/notices/llama.cpp/"
printf '%s\n' "$commit" >"$root/notices/llama.cpp/revision"
python3 packaging/notices.py "$root" x86_64-unknown-linux-gnu gateway
( cd "$root"; find bin packaging notices third-party.json -type f -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS )
tar -czf "$stage/$name.tar.gz" -C "$stage" "$name"
mv -fT "$stage/$name.tar.gz" "$output/$name.tar.gz"
( cd "$output"; sha256sum "$name.tar.gz" >"$name.tar.gz.sha256"; cat "$name.tar.gz.sha256" )
