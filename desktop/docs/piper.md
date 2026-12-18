# Spoken replies with Piper

## Linux NVIDIA gateway

In remote mode the [gateway](../crates/gateway/README.md) synthesizes speech on Linux. The Mac plays the returned audio. Set the following paths on the server only. Build the gateway with `--features cuda`. A build with just `--features asr` uses CPU speech for integration tests.

The H200 verification used Python 3.10, CUDA 12, cuDNN 9 and a separate virtual environment. Start from a clean environment on a Linux host with a compatible NVIDIA driver and the CUDA 12 libraries. The following recipe installs the Python packages into a fresh virtual environment under the current account.

```sh
python3 -m venv "$HOME/rt-tts"
export RT_PIPER_PYTHON="$HOME/rt-tts/bin/python"
export RT_PIPER_MODEL=/models/en_US-ljspeech-medium.onnx
"$RT_PIPER_PYTHON" -m pip install numpy==2.2.6 pathvalidate==3.3.1 \
    onnxruntime-gpu==1.23.2 nvidia-cudnn-cu12==9.12.0.46
"$RT_PIPER_PYTHON" -m pip install --no-deps piper-tts==1.9.2
```

Piper declares the CPU `onnxruntime` package as a dependency. The GPU distribution provides the same Python module. Installing Piper with `--no-deps` after its runtime dependencies prevents a conflicting installation. A package metadata check may still report the missing CPU distribution. Put the trusted model's JSON file beside it as `en_US-ljspeech-medium.onnx.json`. Check the voice's license before distribution. The verified ONNX file's SHA-256 was `6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22`.

At startup the worker requests the CUDA execution provider and disables runtime fallback. It profiles one fixed warm-up utterance in a private temporary directory and checks for both audio samples and a convolution executed by CUDA. It ends profiling and removes the temporary directory before accepting user text. The gateway refuses startup if verification fails. ONNX Runtime can still place shape operations on the CPU. The worker also performs text processing and PCM conversion on the host CPU. Only the GPU worker inherits `CUDA_VISIBLE_DEVICES` and `LD_LIBRARY_PATH` for device selection and library loading. It receives no gateway keys.

An authenticated WebSocket at `/v1/realtime?model=voice` accepts one `{"type":"speak","text":"Four."}` message at a time. Each phrase produces raw signed 16-bit little-endian mono PCM at 24 kHz, followed by `{"type":"done"}`. The client must wait for completion before sending another phrase. A malformed request, overlapping phrase or failed synthesis ends that stream with `{"type":"error"}`. Closing the socket cancels delivery. Up to eight voice sockets share one supervised worker.

### Measuring GPU onset

From `desktop/` on the GPU host, run `python3 tests/piper_latency.py --compare-cuda` with the paths above. The probe uses ten short fixed phrases twice in one warmed process per device. It times writing the phrase through reading the first 20 ms of PCM. These figures exclude the network, planner and playback. The CPU comparison is a diagnostic.

On a shared H200 verification host with other native builds running, median time to first audio was as follows.

| Worker setting | First ten phrases | Same phrases repeated |
| --- | ---: | ---: |
| Default exhaustive CUDA convolution search | 1,194 ms | 1,200 ms |
| CUDA heuristic search used by the gateway | 259 ms | 262 ms |
| CPU comparison, four threads | 109 ms | 90 ms |

Exhaustive cuDNN search cost longer than a second on most new input shapes. Heuristic selection reduced this cost substantially. This small model still produced audio sooner on CPU in that run. The final CUDA worker started in 2.30 seconds and returned three additional phrases with onset at 259, 264 and 266 ms. All three had non-silent PCM and no clipped samples. These are component checks on one model and machine.

## Optional standalone client

Set the two absolute paths from the [local inference guide](inference.md) before launching the service. The Python environment needs Piper and ONNX Runtime, plus the voice model's adjacent JSON file. Use a trusted installation. The service launches an isolated interpreter with a cleared environment, which keeps unrelated API keys out of the child process. The worker runs with the host user's privileges.

The service starts loading the model while the panel opens. The worker announces readiness after creating the ONNX session. It uses up to four CPU threads for inference, with one thread each for inter-op scheduling and BLAS. No synthetic greeting runs in the application. The first reply can still pay for whatever loading remains.

Piper receives only committed speech phrases. The engine can release a complete first clause before the planner finishes the rest of its reply. Piper generates a sentence at a time, so the first word of an unfinished sentence cannot be played immediately. The service forwards the first 20 ms of available 24 kHz mono PCM, then uses larger packets to reduce event traffic.

## What happens when you interrupt

An exact final transcript can release many sentences of an already generated answer at once. The service submits the first phrase immediately. If the eight synthesis slots fill, it keeps a pending queue of up to 24 KiB of text and groups short phrases into batches of up to 384 bytes. The session refills available slots after the model finishes. Stop drops both queues. A synthesis failure silences the remaining reply so the next sentence cannot restart mid-answer. The browser separately limits [scheduled playback](ui.md).

Stop and barge-in invalidate the speech generation in the session. Each phrase also has its own bounded PCM channel. Dropping that receiver isolates later speech from the cancelled audio, even if the worker is halfway through writing a frame.

The CUDA worker waits for a one-byte acknowledgement after each complete sentence frame. When the listener goes away, Rust consumes the current frame and asks the Python generator to skip the remaining sentences. This prevents a cancelled multi-sentence request from monopolizing the GPU or forcing a cold restart. The worker still sends an end marker, and the next listener gets a fresh private channel.

A synthetic four-sentence request was disconnected on its first audio frame. A new connection immediately requested one sentence. In one paired run through a Mac SSH tunnel, the interval from disconnect to fresh PCM fell from [2,594 ms](remote-voice-mac-before.json) to [324 ms](remote-voice-mac-after.json). A separate H200 loopback pair went from [2,123 ms](remote-voice-gpu-before.json) to [305 ms](remote-voice-gpu-after.json). The server reported a successful drain in both retests. One interval per condition is a regression check. It does not establish the distribution of recovery times. The post-change tests used a second gateway on the same H200 with a separate speech worker while a longer session ran. Run `python3 tests/remote_voice.py --runs 3` against a forwarded gateway for three short speech probes followed by one interruption and restart.

The supervisor has up to 120 ms on CPU or 400 ms on CUDA to read and discard the remainder of an interrupted phrase. The CUDA budget lets an ordinary short phrase finish without paying for another model load. The supervisor preserves the same partially completed read and reuses the worker only after a valid end marker. If draining stalls, the service kills the worker and immediately begins loading a replacement. The panel can acknowledge Stop while that cleanup is still running. A new spoken reply can wait for cleanup and loading.

The service caps each input at 16 KiB and each result at 60 seconds of PCM. Startup and synthesis each have a 20-second deadline. A malformed result or timeout produces a local voice error and retires that worker. Already submitted text is never replayed automatically. If failures persist, verify the Python environment and matching model configuration. The text reply remains available with voice output off.

## Measure local latency

From the desktop directory, use the same model and interpreter for all comparisons. These checks use fixed synthetic text and need no API credentials. The integrated probe requires Python with `websockets`. It runs the release app in preview mode with a temporary home and no planner configuration.

```sh
export RT_PIPER_PYTHON=/opt/piper/bin/python3
export RT_PIPER_MODEL=/models/en_US-ljspeech-medium.onnx
python3 tests/piper_latency.py --rounds 3 --threads 1 2 4

cargo build --locked --release -p realtime-desktop
python3 tests/piper_turns.py --rounds 5
python3 tests/speech_burst.py
cargo test --locked -p rt-speech
cargo test --locked -p rt-gateway --features asr --bin rt-gateway voice::tests
cargo test --locked -p realtime-desktop piper::tests
```

The direct probe compares fresh processes with and without one discarded warm-up phrase. It measures model load, time to the first 20 ms of PCM, full synthesis and audio duration. The Rust tests use a Python 3 fixture with fragmented headers, stalled output, malformed lengths and multiple PCM packets. No model files are required for those tests.

The burst check runs the actual Rust launcher with a loopback planner and a test synthesizer that echoes phrase bytes. It verifies that all 48 phrases arrive in order, the second queue can be interrupted and the next reply contains only fresh output. A separate Rust regression releases 640 sentences in one speculative commit.

The preview probe measures a fixed Calculator request from submission to first PCM on the WebSocket. It repeats the request immediately after interrupting a previous reply, checks for stale PCM and counts model loads. Its Stop timer ends at the panel's clear-audio message. These intervals exclude device output latency, ASR and planner inference.

For a local service launched from the command line, set `RT_PIPER_TIMINGS=1` to enable numeric Piper diagnostics on stderr. Leave it unset during normal use. Piper diagnostics omit the phrase, model path, identifiers, audio and credentials.

| Field | Measured interval |
| --- | --- |
| `ready_ms` | Time spent waiting for the worker's readiness marker after process spawn |
| `queue_ms` | Submission of a committed phrase to the start of handling, including any remaining worker startup |
| `synth_ms` | Start of handling through the first PCM read |
| `phrase_to_pcm_ms` | Submission through the first PCM read |
| `cancelled`, `drained` | Whether a cancelled response was fully consumed before the deadline |

To locate a delay, compare these times with the panel's first-token and first-audio metrics. A planner can return a token well before there is a speakable clause. Waiting for punctuation or the end of a reply happens before the phrase timer starts. For complete speech-to-speech measurements, keep reading the WebSocket while sending the microphone's trailing silence.

## Selecting the thread limit

An initial sweep on the 12-vCPU Prime test host used `en_US-ljspeech-medium`. The table shows a single load per thread setting and median time to first PCM across three warm requests per phrase. No warm-up greeting preceded these runs.

| ONNX threads | Model load | “Four.” | “Two plus two equals four.” | Longer sentence |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 371.6 ms | 22.6 ms | 84.2 ms | 167.4 ms |
| 2 | 326.8 ms | 17.6 ms | 56.9 ms | 138.7 ms |
| 4 | 325.1 ms | 12.6 ms | 35.8 ms | 58.6 ms |

The longer sentence was “I opened the calculator and moved the editor to the left.” The four-thread run with an extra discarded greeting measured 41.0 ms on the arithmetic answer. This small sweep guided the default. Different processors, voice models and concurrent workloads can change these results.

## Interruption results

The integrated preview probe on the same host requested Calculator with a fixed spoken reply. It sent Stop 5 ms after receiving final reply text and submitted a new request immediately after the clear-audio message. Five interruptions drained successfully with one model load across the entire run.

| Interval | Observed time |
| --- | ---: |
| First request after startup to first PCM, one sample | 362 ms |
| Warm request to first PCM, median | 22 ms |
| Stop to clear-audio message, median | 0.18 ms |
| Next request after Stop to first PCM, median | 38.2 ms |
| Next request after Stop to first PCM, maximum | 49.2 ms |

The post-interruption interval includes any remaining time spent draining the old voice. A separate four-thread direct check after the framing change measured warm medians of 12.5, 40.7 and 99.6 ms on the three sample phrases. The difference between the two longer-sentence runs illustrates why these short tests should be repeated on the target computer.

## Memory over 1,024 phrases

Two Prime CPU hosts each ran eight fixed inputs 128 times with the same model and four threads. The script sampled the isolated child process after every result. This comparison excludes the browser, Whisper and the planner. Times start when the test writes the text and end when it receives the first PCM packet.

| Configuration | Median | p95 | Final RSS | Highest sampled RSS |
| --- | ---: | ---: | ---: | ---: |
| [Default ONNX CPU arena](piper-allocator.jsonl) | 31.46 ms | 93.60 ms | 415.90 MiB | 415.90 MiB |
| [Arena disabled](piper-noarena.jsonl) | 33.11 ms | 121.95 ms | 230.61 MiB | 364.45 MiB |

The default worker grew from 142.49 MiB after loading to 415.87 MiB at phrase 384 and stayed within 0.03 MiB of that value through phrase 1,024. Disabling the arena lowered retained memory but added 28.35 ms at p95. Two shorter runs with the execution order reversed on the hosts also favored the default for speed. The app keeps that setting. These fixed inputs cannot establish a memory bound for arbitrary speech or rule out long-term growth.

To reproduce on Linux, set the Piper paths as above and run the following separately. The second command changes the ONNX setting only in its test process.

```sh
python3 tests/piper_memory.py
python3 tests/piper_memory.py --no-arena
```

### Does memory keep growing with sentence length?

The [length and ordering experiment](piper-retention.jsonl) used the same 12-vCPU Prime Linux host, four Piper threads and one fresh worker per condition. Each worker alternated 24 synthetic stories with 24 short phrases in three blocks. No worker restarted. The measurements are samples taken after synthesis. They exclude the Rust process and other models.

| Story order or change | Peak in each block, MiB | Final MiB | Median short phrase to first audio |
| --- | --- | ---: | ---: |
| Same length | 348 / 348 / 349 | 349 | 38 ms |
| Increasing length | 340 / 344 / 346 | 346 | 36 ms |
| Longest first | 347 / 348 / 348 | 347 | 38 ms |
| Increasing, glibc trim after a 4.5 s frame | 335 / 398 / 400 | 396 | 37 ms |
| Increasing, ONNX CPU arena disabled | 280 / 268 / 281 | 267 | 43 ms |
| Increasing, split long stories at a clause | 250 / 252 / 326 | 326 | 38 ms |

The default runs reached most of their measured peak in the first block. The allocator change saved memory here but increased median short-phrase latency. Splitting a sentence changes prosody. Neither change ships by default. This short test cannot establish a lifetime memory bound.

```sh
python3 tests/piper_retention.py replay --order flat
python3 tests/piper_retention.py replay --order long-first
python3 tests/piper_retention.py replay --order ramp
python3 tests/piper_retention.py replay --order ramp --trim-ms 4500
python3 tests/piper_retention.py replay --order ramp --no-arena
python3 tests/piper_retention.py replay --order ramp --split
```

For the full service with separately hosted local models, use `python3 tests/piper_retention.py session --no-workers --turns 30`. This opt-in harness instruments the existing interpreter in a temporary directory. It reports worker replacement and frame timing without logging synthesized text.
