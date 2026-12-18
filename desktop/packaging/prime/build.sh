#!/usr/bin/env bash
# Build on a provisioned Linux CUDA host, before configuring service secrets.
set -euo pipefail
umask 077
cd "$(dirname "$0")/../.."

fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $(uname -s) == Linux ]] || fail 'Use a Linux NVIDIA build host.'
for tool in nvidia-smi nvcc cmake ninja git curl cargo rustc cc c++; do
    command -v "$tool" >/dev/null || fail "Missing build tool: $tool"
done
jobs=${RT_BUILD_JOBS:-4}
[[ $jobs =~ ^([1-9]|1[0-6])$ ]] || fail 'Set RT_BUILD_JOBS to an integer from 1 to 16.'

# Only pass build inputs to compilers, Cargo build scripts and network clients.
# In particular, do not inherit provider tokens, proxy credentials or Git auth.
clean=(env -i "HOME=$HOME" "PATH=$PATH" "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}"
       "RUSTUP_HOME=${RUSTUP_HOME:-$HOME/.rustup}" "CARGO_HOME=${CARGO_HOME:-$HOME/.cargo}"
       GIT_TERMINAL_PROMPT=0 GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null
       GIT_NO_REPLACE_OBJECTS=1 LANG=C.UTF-8)
for tool in rustc cargo; do
    version=$("${clean[@]}" "$tool" --version)
    [[ $version =~ ^$tool\ [0-9]+\.[0-9]+\.[0-9]+(\ |$) ]] || fail "Use stable $tool."
    echo "$version"
done
"${clean[@]}" nvcc --version
device=${CUDA_VISIBLE_DEVICES-0}
device=${device%%,*}
[[ -n $device && $device != -1 ]] || fail 'Select an available NVIDIA GPU.'
cap=$("${clean[@]}" nvidia-smi --id="$device" --query-gpu=compute_cap --format=csv,noheader,nounits)
[[ $cap =~ ^([1-9][0-9]?)\.([0-9])$ ]] || fail 'Cannot determine CUDA compute capability.'
arch="${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
echo "Building for sm_$arch with up to $jobs jobs."

commit=3ea58b123c87a5a9f414fd9cd7476092655e6b8f
cache="$PWD/target/prime"
src="$cache/llama-$commit"
build="$cache/llama-build"
# Cargo does not fingerprint every CMake environment setting. Keep Whisper
# objects for different GPU architectures in separate target directories.
rust="$cache/cargo-sm$arch"
clean+=("CUDAARCHS=$arch" "CMAKE_CUDA_ARCHITECTURES=$arch"
        "CMAKE_BUILD_PARALLEL_LEVEL=$jobs" "CARGO_BUILD_JOBS=$jobs" "CARGO_TARGET_DIR=$rust")
mkdir -p "$cache" target/release
stage=$(mktemp -d "$cache/.build.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
if [[ ! -e $src ]]; then
    "${clean[@]}" git init -q "$stage/src"
    "${clean[@]}" git -C "$stage/src" fetch --no-tags --depth=1 https://github.com/ggml-org/llama.cpp.git "$commit"
    "${clean[@]}" git -C "$stage/src" checkout --quiet --detach "$commit"
    mv -T "$stage/src" "$src"
fi
[[ -d $src/.git && ! -L $src ]] || fail 'Invalid cached llama.cpp checkout.'
head=$("${clean[@]}" git -C "$src" rev-parse HEAD)
changes=$("${clean[@]}" git -C "$src" status --porcelain --ignored --untracked-files=all)
[[ $head == "$commit" && -z $changes ]] || fail "Expected clean llama.cpp checkout $commit."

# The first H200 build set BUILD_UI off but left USE_PREBUILT_UI on, which
# resolves to "latest" for a shallow checkout. Disable that separate download
# and reject pre-existing assets that the fallback could still embed.
[[ ! -e $build/ui/apps/chat/dist ]] || fail 'Use a fresh llama-build directory without cached UI assets.'
"${clean[@]}" cmake -S "$src" -B "$build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$arch" \
    -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=OFF -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON \
    -DGGML_CUDA_F16=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
# Run sequentially so two independent build systems cannot each use the
# entire memory budget for large CUDA translation units.
"${clean[@]}" cmake --build "$build" --target llama-server --parallel "$jobs"
# notices.py resolves all workspace members offline, including dependencies
# that Cargo skips when compiling only the gateway on a fresh build host.
host=$("${clean[@]}" rustc -vV | awk '/^host: / {print $2}')
"${clean[@]}" cargo fetch --locked --target "$host"
# Source archive mtimes can predate a cached executable. Preserve the costly
# CUDA dependencies while rebuilding the gateway itself for this package.
"${clean[@]}" cargo clean --release -p rt-gateway
"${clean[@]}" cargo build --locked --release -p rt-gateway --features cuda
[[ -x $build/bin/llama-server && -x $rust/release/rt-gateway ]] || fail 'Missing build output.'
cp "$rust/release/rt-gateway" "$stage/rt-gateway"
mv -fT "$stage/rt-gateway" target/release/rt-gateway
printf 'RT_LLAMA_SERVER=%q\nRT_GATEWAY_BIN=%q\n' "$build/bin/llama-server" "$PWD/target/release/rt-gateway"
