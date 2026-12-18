# Desktop validation

## Does the first window actually open before the request ends?

Yes in 12 out of 12 repeats of the same synthetic English command. Each run started a new Rust process and a fresh Openbox desktop on Xvfb. The test streamed “Open the calculator and open the editor on the left” at wall-clock speed over the authenticated WebSocket. Local Whisper tiny.en ran on an 8-vCPU Prime sandbox. No model API or GPU was involved. The host verified that Calculator had a visible, active X11 window. It subsequently opened the editor, placed it on the left and verified both apps through the desktop summary.

| Measurement | Median | p95 |
| --- | ---: | ---: |
| Test timer to confirmed Calculator window | 1,657.9 ms | 1,678.6 ms |
| First transcript containing “and” to confirmed window | 33.5 ms | 50.2 ms |
| Time remaining before final transcript at window confirmation | 2,148.3 ms | 2,158.1 ms |

The [individual trial timings](window-timings.txt) begin after the session handshake and include creating the eSpeak NG fixture. The second timer starts when the test client receives the clause boundary. It excludes speech capture and transcription. The third measures overlap with the rest of the utterance, endpoint silence and final decoding. With twelve samples the nearest-rank p95 is the maximum. These numbers characterize one input and environment. They cannot establish general speech accuracy, macOS speed or remote API latency. The sweep preceded the extra wait for unfinished phrases and the repeated-phrase retry. The same paced probe passed again with both changes.

The [screen recording](realtime-desktop.mp4) is a separate test. It uses Chromium's fake microphone, a synthetic English voice from Piper, the AudioWorklet and local Whisper base.en. The recording pairs the X11 screen capture with the synthetic mic track. Playwright starts capture, then types a follow-up and approves the exact proposed text in an empty test document. The app controls Calculator and Mousepad directly. No live API or personal desktop was involved.

Earlier trials heard “note” for “notes”, confused “type” with “tight” and substituted words in dictated text. A singular “note” now resolves to Notes. Unrecognized commands can still fail. The local decoder retries a repeating phrase once with more audio context and discards it if the loop persists. Dictation remains subject to review. Confirmation is tied to an app and the proposed text. Check the active document before approving.

## What changed during profiling

- The original browser sent larger encoded audio blocks. The new worklet sends 20 ms of signed PCM per binary frame. TCP_NODELAY on the accepted local socket avoids holding small updates behind a previous write.
- Whisper's initial short-window settings produced repeated phrases and some updates took over 500 ms. Allowing timestamp tokens with a single segment and a per-duration token cap reduced total decode work on the 11.36-second repository fixture from 5.98 to 3.72 seconds at the same snapshot cadence. The shipped settings spend more work on the first four seconds to revisit short clauses every 200 ms. The final replay took 4.29 seconds of total decode work, including all partials. These are unpaced CPU replays.
- X11 initially announced a launch as soon as it found a window ID, causing a focus race. The host now verifies visibility and foreground state. Five consecutive isolated host suites passed after the fix.
- The Rust scheduler microbenchmark drove 25,000 iterations per scenario. In one release run, speech onset and two hypotheses to an execution request took 681 ns at p95. The detector took 1,072 ns at p95 per 20 ms frame. This only measures in-process scheduling and detection. Actual recognition and window creation dominate.

## Reproduce

Run from `desktop/` on a disposable Linux build host. The verification script expects Rust with clippy, rustfmt and the aarch64-apple-darwin standard library, a C/C++ toolchain, CMake, libclang, Node 22 with playwright-core resolvable, Chromium, Python with websockets, eSpeak NG, SoX and the [X11 smoke dependencies](host.md). The test browser runs without Chromium's sandbox inside the isolated test VM. Leave personal profiles and credentials outside that VM.

```sh
# Offline unit tests
cargo test --locked --workspace
node --test ui/tests/audio.test.cjs

# Complete suite including the optional local recognizer
LOCAL_MODEL=/path/to/ggml-tiny.en.bin sh tests/verify.sh

# Twelve fresh, paced, live X11 sessions using the release binary built above
RT_WHISPER_MODEL=/path/to/ggml-tiny.en.bin python3 tests/latency.py 12
```

The downloaded tiny.en model used here had SHA-256 `921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f`. The ordinary Rust suite has 29 tests on Linux plus two isolated host tests enabled by the Xvfb script. The nine audio tests cover packet timing, clipping, playback and interruption. The UI suite exercises preview actions, a narrow viewport, approval and denial, Escape and mic capture.

The loopback provider test streams synthetic recognition deltas, fragmented planner tool calls, host results, reply text and PCM back through the actual adapters. It checks that an early native action occurs before silence and generated tools wait until the final transcript. No live OpenAI request was made. The macOS host type-checked for Apple Silicon on Linux. A native Mac runtime and its Accessibility grants remain unverified.

