# Local speech recognition

A `Segment` owns the 24 kHz microphone samples and its 16 kHz resampling cache. The session drains queued microphone frames before deciding whether another decode is useful. It moves the segment into the blocking worker and takes it back with the result. A final releases both buffers even on a decode error. A cancelled worker can finish, but its segment has no route into the next microphone generation. The shared decoder uses Whisper's no-context setting. Freed memory may still contain sample data.

The 33-tap low-pass filter needs samples on both sides of each output. At the previous end, new audio replaces the repeated edge sample. Each incremental conversion rewinds 16 output samples to include every affected tap, then evaluates only the remaining suffix. Absolute output positions preserve the two sampling phases. Tests compare incremental and full results exactly, including one-sample appends, odd boundaries and repeated calls without new audio.

## Timing tradeoff

An interim hypothesis first becomes eligible at 600 ms including pre-roll. The interval remains 200 ms through four seconds and about 340 ms through eight seconds on a 20 ms capture clock. For longer inputs it grows with the segment duration divided by 24, capped at 640 ms. The final always bypasses this timer. The decoder still processes the entire accumulated 16 kHz input each time. Reducing full neural passes on long requests can delay a late interim update by up to another 300 ms when the worker is idle. It does not reduce the cost of the final neural pass.

## Experimental CUDA flash attention

The [long-request trace](../../docs/build50-mac.json) includes a paced 9.32-second recording whose committed decode took 576 ms on the GPU host. The `cuda-flash` experiment requests [Whisper's fused attention](https://docs.rs/whisper-rs/0.15.1/whisper_rs/struct.WhisperContextParameters.html#structfield.flash_attn) on the existing CUDA context. It uses one warm model for partials, finals and retries. A final still decodes the entire committed recording with the same context, timestamp policy and token budget. Floating-point results can differ, and faster partials can change which later snapshots are eligible.

The gateway's `cuda` feature supplies the NVIDIA backend. `cuda-flash` alone also works for the parameter tests on a CPU build host. CPU recognition stays unchanged. Compare binaries from the same checkout with the same CUDA build including `GGML_CUDA_FA=ON`. Keep the two optional timing and cadence policies at their standard settings.

```sh
cargo test --locked --release -p rt-local-asr --lib --features whisper
cargo test --locked --release -p rt-local-asr --lib --features cuda-flash
out=$(mktemp -d)
cargo build --locked --release -p rt-gateway --features cuda,asr-timing
cp "${CARGO_TARGET_DIR:-target}/release/rt-gateway" "$out/standard"
cargo build --locked --release -p rt-gateway --features cuda,asr-timing,rt-local-asr/cuda-flash
cp "${CARGO_TARGET_DIR:-target}/release/rt-gateway" "$out/flash"
sha256sum "$out/standard" "$out/flash"
```

Use the [paired ASR replay](../../tests/asr_cancel_compare.py) on the provisioned GPU test host. Pass the two binaries as `--baseline` and `--candidate` and the pinned synthetic recording as `--clip`. Compare paired `final_decode_ms` and `commit_to_final_ms` in the paced condition. The separate jitter control scores discarded work. It cannot demonstrate a faster normal final. Before enabling the experiment for real sessions, also compare exact final recognition, early command evidence, correction and spoken Stop behavior on other recordings.

## Experimental CUDA onset cadence

The [Build 50 replays](../../docs/validation.md#how-repeatable-was-early-dispatch) showed different partials when identical speech arrived after different amounts of quiet. A recognizer that samples every 200 ms from the start of the buffer can cut the same word at different points. Even on identical cuts, preceding noise, transport delays and model variability can still affect the result.

The optional `onset-cadence` feature changes only the cumulative CUDA worker. On the first partial it runs a fresh instance of the desktop speech detector over at most 300 ms of received audio. This estimates how many frames preceded the sustained voice onset. The detector can identify speech against nonzero background noise. It has no access to the desktop's earlier noise history, so its estimate can differ. If it finds no onset in that interval, scheduling stays unchanged.

The first second retains the ordinary 600, 800 and 1,000 ms eligibility points. The experiment shifts the later schedule by the estimated lead modulo 200 ms, capped at 80 ms. For example, with 40 ms of lead, the next eligible cut moves from 1,200 to 1,240 ms and the last short-stride cut from 4,000 to 4,040 ms. This is a single adjustment. A worker that already decoded past the adjusted origin continues from its latest cut. No audio is removed or added. Sample cursors, final input, commit priority, cancellation and Stop handling stay intact. A command first recognized after one second could arrive later, so include spoken Stop and negative controls in any evaluation.

On a provisioned Linux CUDA build host, use the same checkout and architecture for both binaries. These are isolated diagnostics. Leave the feature off for releases.

```sh
cargo test --locked --release -p rt-local-asr --lib --features onset-cadence
out=$(mktemp -d)
cargo build --locked --release -p rt-gateway --features cuda,asr-timing
cp "${CARGO_TARGET_DIR:-target}/release/rt-gateway" "$out/standard"
cargo build --locked --release -p rt-gateway --features cuda,asr-timing,rt-local-asr/onset-cadence
cp "${CARGO_TARGET_DIR:-target}/release/rt-gateway" "$out/onset"
sha256sum "$out/standard" "$out/onset"
```

Use [private timing traces](../gateway/ASR.md#diagnose-slow-partials-with-synthetic-audio) to compare the actual `samples` cutoffs at each lead. A 40 ms shift is 960 samples at 24 kHz. Verify matched speech content, alternating run order and checking both delivered hypotheses and final actions. The [Chrome preview](../../tests/early_chrome_voice.py) checks literal growth separately from early dispatch. The [placement probe](../../tests/placement_onsets.py) tests other phrases at five offsets. Neither adaptive scheduling nor the success of one synthetic clip establishes real microphone accuracy.

## Reproduce on the build host

From `desktop/`, run the signal-processing check and the optional neural comparison.

```sh
cargo test --release -p rt-local-asr --lib -- --nocapture
cargo run --release -p rt-local-asr --features whisper --example replay -- \
  /path/to/ggml-tiny.en.bin ../sample/female.wav 20
```

The release-only `long_frontend` check uses a deterministic signal and measures the same requested prefixes under both algorithms. It reports cumulative copy and filter time through 15, 30 and 45 seconds, with additional samples at the checkpoints. It excludes neural inference.

The optional final argument to `replay` selects 15–45 seconds of repeated repository speech. After warm-up it runs two unpaced passes on identical samples. The reference copies cumulative PCM and repeats the full conversion on the original 200/340 ms schedule. The second pass uses incremental conversion and the longer interval above eight seconds. Both call the same neural decoder with the same acoustic settings. The report compares hypotheses through six seconds and final text equality, and includes total processing time, number of calls, cumulative input duration, per-call latency and final decode time. The reference reconstructs the former scheduling strategy with the current stateless conversion API. Shared CPU load and test order can affect wall time.

These measurements describe work required when every eligible partial runs. Live coalescing can skip intermediate requests. A repeated recording cannot establish microphone accuracy or time until an action becomes visible. Without a duration argument the example runs once on the original recording and prints its transcripts.
