#!/usr/bin/env bash
# Foreground process. Run under a supervisor or nohup on Prime.
set -euo pipefail
umask 077

model=${RT_QWEN_MODEL:-"$HOME/qwen4"}
vllm=${RT_QWEN_VLLM:-"$HOME/llm/bin/vllm"}
if [[ ! -x "$vllm" ]]; then
    vllm=$(command -v vllm)
fi
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$(dirname "$vllm"):$CUDA_HOME/bin:$PATH"
[[ -s "$model/config.json" ]] || { echo "Missing Qwen4 weights at $model" >&2; exit 1; }
key_file=${RT_QWEN_KEY_FILE:-"$HOME/.rt-qwen-key"}
[[ -s "$key_file" ]] || { echo "Missing private API key" >&2; exit 1; }
VLLM_API_KEY=$(<"$key_file")
[[ -n "$VLLM_API_KEY" ]] || { echo "Empty private API key" >&2; exit 1; }
export VLLM_API_KEY
export VLLM_USE_RUST_FRONTEND=${VLLM_USE_RUST_FRONTEND:-0}
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-1800}
# Limit CPU compilation pressure on the 48 GB host and leave room for voice.
export MAX_JOBS=${MAX_JOBS:-4}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-4}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
case "${RT_QWEN_PROFILE:-graphs}" in
    graphs)
        profile=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2]}')
        ;;
    mtp)
        profile=(
            --kv-cache-dtype nvfp4 --attention-config.indexer_kv_dtype fp8
            --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
        )
        ;;
    *)
        echo "RT_QWEN_PROFILE must be graphs or mtp" >&2
        exit 2
        ;;
esac
exec "$vllm" serve "$model" --served-model-name Qwen/Qwen4-35B-A3B \
    --host 127.0.0.1 --port "${RT_QWEN_PORT:-8001}" \
    --trust-remote-code --enable-prefix-caching --tensor-parallel-size 1 \
    --max-model-len 32768 --max-num-seqs 2 --max-num-batched-tokens 8192 \
    --limit-mm-per-prompt '{"image":12,"video":0}' --no-enable-log-requests \
    --engram-config '{"cpu_offload":false}' --gpu-memory-utilization 0.89 \
    --disable-flashinfer-autotune \
    --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
    "${profile[@]}"
