# Streaming recognition on Linux

Build the speech frontend on the inference server. The desktop streams signed little-endian mono PCM at 24 kHz. Model weights stay on the server. A CUDA build probes the first visible GGML GPU, requires a CUDA backend that can initialize, and passes that device to Whisper. Use `CUDA_VISIBLE_DEVICES` before startup to select a physical device.

The H200 package uses small.en. For speech up to six seconds, CUDA uses Whisper's full 1,500-frame context only on the final decode. The smaller partial window keeps early commands responsive. CPU tests retain the short margin at commit. See the [paired speech experiment](../../docs/acoustic.md#h200-recognition-context) and [paced regression](../../docs/validation.md#full-context-on-short-finals).

### Optional CUDA partial context

For an isolated comparison, set `RT_ASR_PARTIAL_CONTEXT=wide` in the gateway process before startup. This changes the initial Whisper right margin from 136 to 384 encoder frames only for CUDA partials with 1,500–2,400 ms of cumulative PCM, including both endpoints and any preroll. The criterion uses the resampled snapshot length of 24,000–38,400 samples at 16 kHz. It uses no additional microphone audio and adds no timer. A wider window can change both recognition and decode time. Final decoding, retry rules, cancellation and the WebSocket contract stay the same.

Leave the variable unset for the standard policy. Empty strings, other values and a request for `wide` on a CPU gateway fail startup. The packaged supervisor filters its environment. For a supervised test, put the export inside the isolated gateway wrapper shown below. Keep the baseline and candidate in separate runs with separate trace files. The [offline context probe](../../tests/asr_mid.py) compares fixed cuts. Follow it with paced action, correction, negation and Stop tests before drawing conclusions about live behavior.

### Optional CUDA long-final timing tokens

Set `RT_ASR_LONG_FINAL=no_timestamps` in the gateway process before startup for an isolated comparison. For a supervised test, export it inside the isolated gateway wrapper below. Leave it unset and restart for standard decoding. Empty or unknown values and CPU opt-in fail startup.

Only the first pass of a committed CUDA segment longer than six seconds skips Whisper timestamp tokens. Duration includes preroll and endpoint silence, measured after resampling at 16 kHz. The gateway caps segments at 25 seconds. The recognizer keeps standard multi-window behavior at 28 seconds and above. Partials, shorter finals, retries, context margins, cancellation and the WebSocket contract stay unchanged. Timestamp tokens can affect the transcript and when decoding stops. Compare commit-to-final time, exact transcripts, correction and negation handling and resulting actions on the same paced clips before adopting the setting.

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

## Diagnose slow partials with synthetic audio

Use a fresh, isolated gateway for each series. The ordinary build has no tracing code. The test-only `asr-timing` feature records numeric measurements for each completed pass. It never serializes audio, recognized words, prompts, tokens, credentials, hosts or wall-clock timestamps. Timing patterns can reveal activity, so use only the pinned synthetic clip.

From `desktop/` on the build host, run the following checks and prepare a separate diagnostic binary.

```sh
cargo test --locked --release -p rt-gateway --features asr-timing --lib
cargo clippy --locked --release -p rt-gateway --features asr-timing --all-targets -- -D warnings
python3 -B crates/gateway/tests/test_asr_timing.py
cargo build --locked --release -p rt-gateway --features cuda,asr-timing
```

Use the [private server instructions](README.md#verification) with your diagnostic binary. With no file setting the diagnostic build prints numeric rows on stderr, which the supervisor discards along with ordinary child logs. Keep that filtering in place. Set `RT_GATEWAY_BIN` to a temporary executable wrapper like the following on the private GPU host. Substitute absolute paths under a directory owned by the test account.

```sh
#!/bin/sh
export RT_ASR_TIMING_FILE=/absolute/private/test-001.jsonl
exec /absolute/private/rt-gateway-diagnostic
```

On Unix the file must be new. It is created with owner-only permissions. A writer thread accepts up to 128 pending rows without blocking speech. A full queue drops rows. The writer stops on sender shutdown, file failure, 32,768 rows or one hour, whichever comes first. Wait for the last final row before shutting down the disposable service. An abrupt shutdown can lose the tail.

Run [remote_action.py](../../tests/remote_action.py) once per trial with the private loopback environment and append its JSON output to an initially empty client file. Run serially with one isolated server, one fresh helper per trial and no deliberate link failures or other clients. After the series, pair the two files on the test host.

```sh
python3 -B tests/remote_action.py "$HELPER" "$PCM" >>client.jsonl
python3 -B crates/gateway/tests/asr_timing.py test-001.jsonl client.jsonl
```

The comparator requires contiguous socket and pass numbers, one completed segment per trial and matching counts of delivered nonempty partials. The helper can suppress a late partial after the local endpoint. The comparator rejects this mismatch instead of guessing the alignment. Each marker uses the one-based index of a nonempty partial. A missing conjunction yields a null interval. A target and conjunction on the same partial give a zero interval.

### Interpreting one interval

The four contributions below sum to the elapsed client time from the target to the conjunction, up to rounding. They use differences within each clock. They cannot establish absolute one-way network latency.

| Field | Meaning |
| --- | --- |
| `audio_ms` | Extra cumulative PCM included in the later decode, at 24 samples per millisecond. |
| `ingress_drift_ms` | Difference between gateway arrival times of the two newest included frames, minus the extra audio duration. Includes client pacing, transport, buffering and server read scheduling. |
| `gateway_delta_ms` | Change in time from the newest included frame to completed gateway send. Includes queueing, decoding, joining the worker and sending. |
| `return_drift_ms` | Client interarrival interval minus the server send interval. Includes return transport and helper scheduling. |

Inspect the per-pass rows for the underlying cause. `pass` counts every completed decode, including blank, stale and superseded work. `partial` is zero for any row outside the nonempty partial sequence. `samples` is cumulative PCM frozen at model admission. `new_samples` is the increase since the previous pass. Short speech becomes eligible at 600 ms and normally advances in steps of at least 200 ms through four seconds. Larger steps can occur when a pass is still executing or when input arrives in batches. A commit can reuse the exact last sample count.

`lock_samples` measures additional PCM accepted between eligibility and model admission. `pending_samples` measures audio received after that snapshot while waiting for the blocking worker to return. `max_gap_ms` is the largest gap between consecutive accepted PCM packets since the previous snapshot, including the gap across snapshots. These are gateway observations, excluding data still in the kernel. `queue_ms` measures eligibility to worker start, including `lock_ms`, input copying and `spawn_ms`. `age_ms` measures newest included PCM to worker start and can overlap that wait. `decode_ms` includes resampling and any internal recognition retry. Interval maxima include passes after the target through the conjunction. They are diagnostic values and should not be added to the four contributions.

## Contract and limits

Only upgrade authenticated transcription connections. Limit both WebSocket frames and assembled messages to 32 KiB before upgrading. Send one `session.update` with transcription mode, `audio/pcm` at 24000 Hz and `turn_detection: null`. Then send binary PCM, ending the segment with `{"type":"input_audio_buffer.commit","segment":1}`. Wait for the final before sending any following segment. Each `transcript` event replaces that segment's text. Only the desktop combines segments or decides when a turn is complete.

One warm decoder admits up to eight open sockets. Each receives an isolated 25-second segment buffer and up to two seconds of pending PCM. The client normally cuts by 23 seconds. A new request waits for the model asynchronously without occupying another blocking thread.

The gateway asks Whisper to interrupt an unfinished partial on commit or when more than 12,000 additional samples have arrived since that decode began. Exactly 500 ms of pending audio still permits delivery. This threshold measures PCM accepted by the gateway, independent of wall-clock time. Cancellation is cooperative at graph boundaries, so an executing GPU kernel may finish first. The gateway discards obsolete output even if the worker returns text. It retains the full prefix, appends all pending PCM and resumes on the usual stride. A commit bypasses the stride and always gets a separate final decode.

In a diagnostic run, `stale` marks passes over that threshold and `superseded` marks partials overtaken by a commit. Both can apply to one pass. Its `decode_ms` includes time spent waiting for the native call to return after a cancellation request. These flags indicate why a result was withheld and cannot establish which GPU work was avoided. Disconnect, deadline or inference failure discards the segment. Error replies contain fixed codes and no audio or transcript content.
