# Local speech recognition

A `Segment` owns the 24 kHz microphone samples and its 16 kHz resampling cache. The session drains queued microphone frames before deciding whether another decode is useful. It moves the segment into the blocking worker and takes it back with the result. A final releases both buffers even on a decode error. A cancelled worker can finish, but its segment has no route into the next microphone generation. The shared decoder uses Whisper's no-context setting. Freed memory may still contain sample data.

The 33-tap low-pass filter needs samples on both sides of each output. At the previous end, new audio replaces the repeated edge sample. Each incremental conversion rewinds 16 output samples to include every affected tap, then evaluates only the remaining suffix. Absolute output positions preserve the two sampling phases. Tests compare incremental and full results exactly, including one-sample appends, odd boundaries and repeated calls without new audio.

## Timing tradeoff

An interim hypothesis first becomes eligible at 600 ms including pre-roll. The interval remains 200 ms through four seconds and about 340 ms through eight seconds on a 20 ms capture clock. For longer inputs it grows with the segment duration divided by 24, capped at 640 ms. The final always bypasses this timer. The decoder still processes the entire accumulated 16 kHz input each time. Reducing full neural passes on long requests can delay a late interim update by up to another 300 ms when the worker is idle. It does not reduce the cost of the final neural pass.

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
