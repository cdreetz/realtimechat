# Streaming recognition on Linux

Build the speech frontend on the inference server. The desktop streams signed little-endian mono PCM at 24 kHz. Model weights stay on the server. A CUDA build probes the first visible GGML GPU, requires a CUDA backend that can initialize, and passes that device to Whisper. Use `CUDA_VISIBLE_DEVICES` before startup to select a physical device.

The H200 package uses small.en. For speech up to six seconds, CUDA uses Whisper's full 1,500-frame context only on the final decode. The smaller partial window keeps early commands responsive. CPU tests retain the short margin at commit. See the [paired speech experiment](../../docs/acoustic.md#h200-recognition-context) and [paced regression](../../docs/validation.md#full-context-on-short-finals).

## Reproduce the WebSocket test

Start from the `desktop` directory with a current stable Rust toolchain and Cargo.lock. On an Ubuntu 22.04 host using the NVIDIA CUDA 12.8.1 development image, install these additional packages. The host driver must support the GPU and toolkit.

```sh
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl build-essential \
    pkg-config clang libclang-dev cmake espeak-ng sox
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
nvcc --version
export CMAKE_CUDA_ARCHITECTURES=$(nvidia-smi --query-gpu=compute_cap \
    --format=csv,noheader | head -1 | tr -d '.[:space:]')
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
export CARGO_BUILD_JOBS=4 CMAKE_BUILD_PARALLEL_LEVEL=3
cargo test --release --locked -p rt-gateway --features cuda --lib
```

The architecture selection above is for a single GPU. Set it explicitly for heterogeneous fleets. Use a fresh `CARGO_TARGET_DIR` when changing architecture or toolkit. The default test suite checks connection isolation, partial revision, commit, cancellation, overload and error handling with a controlled decoder. The next test exercises actual inference and the socket protocol using a synthetic clip. It requires no microphone or API key.

```sh
work=$(mktemp -d)
export RT_TEST_WHISPER_MODEL="$work/base.en.bin" RT_TEST_PCM24="$work/input.pcm"
curl -fLsS --retry 3 https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin \
    -o "$RT_TEST_WHISPER_MODEL"
echo "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002  $RT_TEST_WHISPER_MODEL" | sha256sum -c - || exit 1
espeak-ng -v en-us -s 150 -w "$work/input.wav" \
    "Please open the calculator and move it to the left side of the screen."
sox "$work/input.wav" -r 24000 -c1 -b16 -e signed-integer -L -t raw "$RT_TEST_PCM24"
cargo test --release --locked -p rt-gateway --features cuda --lib real_stream_recognition -- --ignored --nocapture
```

For CPU development tests, omit the NVIDIA setup and replace `--features cuda` with `--features asr`. No CUDA toolchain is required for that path.

## Contract and limits

Only upgrade authenticated transcription connections. Limit both WebSocket frames and assembled messages to 32 KiB before upgrading. Send one `session.update` with transcription mode, `audio/pcm` at 24000 Hz and `turn_detection: null`. Then send binary PCM, ending the segment with `{"type":"input_audio_buffer.commit","segment":1}`. Wait for the final before sending any following segment. Each `transcript` event replaces that segment's text. Only the desktop combines segments or decides when a turn is complete.

One warm decoder admits up to eight open sockets. Each receives an isolated 25-second segment buffer and up to two seconds of pending PCM. The client normally cuts by 23 seconds. A commit supersedes an unfinished partial. Disconnect, deadline or failure discards the segment. Cancellation is cooperative at Whisper graph boundaries, so an executing GPU kernel may finish first. A new request waits for the model asynchronously without occupying another blocking thread. Error replies contain fixed codes and no audio or transcript content.
