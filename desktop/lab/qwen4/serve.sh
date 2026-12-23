#!/usr/bin/env bash
# Run on a private H200 in prime/prime/qwen4-h200:v2 (or the v1 fallback). Leave port 8080 alone.
set -euo pipefail
umask 077
here="$(cd -- "$(dirname -- "$0")" && pwd)"
if [ -r "$HOME/.cargo/env" ]; then source "$HOME/.cargo/env"; fi
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CARGO_BUILD_JOBS=6 CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16
export CARGO_PROFILE_RELEASE_OPT_LEVEL=3 RAYON_NUM_THREADS=6
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/.cache/qwen4-lab/target}"
model=/models/Qwen4-35B-A3B-FP8
test -f "$model/config.json" || { echo 'Wait for the image to finish downloading the checkpoint.' >&2; exit 1; }
test -x "$CUDA_HOME/bin/nvcc" || { echo 'Install the CUDA 12.8 compiler first.' >&2; exit 1; }
command -v cargo >/dev/null || { echo 'Install Rust first.' >&2; exit 1; }
src="$(mktemp -d "$HOME/qwen4-lab.XXXXXXXX")"
echo "Preparing the lab engine in $src"
cp -a /opt/qwen4-h200/. "$src/"
cd "$src"
python3 "$here/install.py"
cargo build --release
cargo test --locked --release
if [[ "${1:-}" == --build-only ]]; then exit 0; fi
key="$HOME/.rt-qwen-key"
if [[ ! -e "$key" ]]; then
    python3 -c 'import secrets;print(secrets.token_hex(32))' > "$key"
fi
grep -Eq '^[0-9a-f]{64}$' "$key" || { echo 'Invalid Qwen key' >&2; exit 1; }
RT_QWEN_KEY="$(cat "$key")"
export RT_QWEN_KEY
# The checkpoint stays FP8. Omitting --fp8-dense keeps dense projections in BF16.
exec "$CARGO_TARGET_DIR/release/qwen4-h200" --model-dir "$model" \
    --max-seq 32768 --max-prefill 10240 --spec-k 5 --draft-int4-shortlist \
    serve --addr 127.0.0.1:8001
