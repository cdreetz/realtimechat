# Desktop validation

## Does the first window actually open before the request ends?

Yes in 12 out of 12 repeats of the same synthetic English command. Each run started a new Rust process and a fresh Openbox desktop on Xvfb. The test streamed “Open the calculator and open the editor on the left” at wall-clock speed over the authenticated WebSocket. Local Whisper tiny.en ran on a 12-vCPU Prime sandbox. No model API or GPU was involved. The host verified that Calculator had a visible, active X11 window. It subsequently opened the editor, placed it on the left and verified both apps through the desktop summary.

| Measurement | Median | p95 |
| --- | ---: | ---: |
| Test timer to confirmed Calculator window | 1,658.1 ms | 1,675.0 ms |
| First transcript containing “and” to confirmed window | 31.3 ms | 50.9 ms |
| Time remaining before final transcript at window confirmation | 2,155.7 ms | 2,169.1 ms |

The [individual trial timings](window-timings.txt) begin after the session handshake and include creating the eSpeak NG fixture. The second timer starts when the test client receives the clause boundary. It excludes speech capture and transcription. The third measures overlap with the rest of the utterance, endpoint silence and final decoding. With twelve samples the nearest-rank p95 is the maximum. These numbers characterize one input and environment. They cannot establish general speech accuracy, macOS speed or remote API latency.

The [screen recording](realtime-desktop.mp4) is a separate test. It uses Chromium's fake microphone, a synthetic English voice from Piper, the AudioWorklet and local Whisper base.en. The recording pairs the X11 screen capture with the synthetic mic track. Playwright starts capture, then types a follow-up and approves the exact proposed text in an empty test document. The app controls Calculator and Mousepad directly. No live API or personal desktop was involved.

Earlier trials heard “note” for “notes”, confused “type” with “tight” and substituted words in dictated text. A singular “note” now resolves to Notes. Unrecognized commands can still fail. The local decoder retries a repeating phrase once with more audio context and discards it if the loop persists. Dictation remains subject to review. Confirmation is tied to an app and the proposed text. Check the active document before approving.

## How much does overlapping model inference save?

These runs used the [local model configuration](inference.md) on a 12-vCPU Prime sandbox. Each trial launched a fresh Rust process. Two background jobs drafted and checked independent answers while the app listened to an eSpeak question, transcribed it with Whisper tiny.en, streamed Qwen's answer and produced Piper PCM. A subsequent typed request explicitly asked the planner to launch Calculator. X11 confirmed the window. Each trial also stopped speech, restarted the app, checked both saved tasks and removed the test records.

| Median time after final input | Final only, 8 runs | 800 ms stable partial, 8 runs |
| --- | ---: | ---: |
| Planner request to first tool dispatch, measured from final text | 1,148.2 ms | 350.0 ms |
| Same tool timing at p95 | 1,414.2 ms | 744.7 ms |
| Spoken question to first reply token, measured from final transcript | 35.7 ms | 34.2 ms |
| Spoken question to first PCM received, measured from final transcript | 732.6 ms | 731.1 ms |

The 800 ms interval applies only to the typed tool request. The partial text was deliberately identical to the final text. Inference could start during that interval. An assertion rejected any model tool dispatched before the final. This measures the time **remaining after the user finishes**, excluding window creation. Including the 800 ms interval, median time since the stable partial was 1,150 ms. A changed hypothesis discards speculative work. Both conditions used the same repeated prompts, warm CPU servers and prompt caching. The foreground reply and the model tool are separate measurements. The two runs bracketed a change to long-phrase playback and microphone cancellation. [Per-trial observations](provider-timings.txt) include the original harness field name `model_to_action_ms` for final text to action.

Cold start is materially slower. With both workers on the same server, the first uncached prompt took 4.63 s from final input to the first token in an early test. An uncached tool prefix separately occupied the server for 5.16 s. The tested setup separates worker inference, primes the fixed tool prefix and omits tools on ordinary questions. No cloud or production-network latency is represented.

The unpacked x86-64-v3 distribution then passed three additional five-run batches. During concurrent compilation, final-only dispatch took a median 1,163.9 ms and peaked at 3,204.3 ms. The model spent 2,708 ms generating 20 tokens in that outlier. After compilation ended, the same final-only check took 978.1 ms at the median and 993.4 ms at the maximum. The 800 ms partial batch measured 318.1 ms median after final text and 452.5 ms maximum. Keep heavy work away from the inference CPU. The production workload still needs validation on the target hardware.

## Recognition and control safety

- Both local models received the same 18 paced Piper recordings. Whisper base.en matched 18 expected action sequences. Tiny.en matched 17 and missed “What windows are open?” Neither produced an incorrect command or an action for the six distractors. The [replay log](voice-replay.jsonl) includes hypotheses and the PCM digest. This metric checks requested actions, including the app and layout. Dictation payload accuracy is outside this count. The original 12 examples informed the retry logic. Across different generated recordings, either model can miss a request.
- The separate [text evaluation](engine.md) matched 39 of 40 positive requests with zero activations on 40 distractors. The command model has narrow English vocabulary. No accuracy estimate for human speech, noise, speaker variation or real microphones follows from these measurements.
- The live X11 suite exercised window placement, AT-SPI text insertion, control discovery and one approved Mousepad menu. The hostile fixture planner tried to echo observations, reuse an old control and open Calculator after reading a menu. The app blocked those paths and checked the chosen label before dispatch.
- On the unpacked Linux binary, 250 native stop requests and 250 panel stops interrupted delayed tool calls and pending insertions. No stale model request or old approval executed. The p95 time to the WebSocket clear-audio signal was 0.24 ms from the native endpoint and 0.096 ms from the panel. This excludes device buffers, browser rendering and any action already accepted by the OS.

## What changed during profiling

- The original browser sent larger encoded audio blocks. The new worklet sends 20 ms of signed PCM per binary frame. TCP_NODELAY on the accepted local socket avoids holding small updates behind a previous write.
- Whisper's initial short-window settings produced repeated phrases and some updates took over 500 ms. Allowing timestamp tokens with a single segment and a per-duration token cap reduced total decode work on the 11.36-second repository fixture from 5.98 to 3.72 seconds at the same snapshot cadence. The shipped settings spend more work on the first four seconds to revisit short clauses every 200 ms. A subsequent release replay took 3.66 seconds of total decode work, including all partials. Concurrent workloads can increase this cost. These are unpaced CPU replays.
- X11 initially announced a launch as soon as it found a window ID, causing a focus race. The host now verifies visibility and foreground state. Five consecutive isolated host suites passed after the fix.
- The Rust scheduler microbenchmark drove 25,000 iterations per scenario. In one release run, speech onset and two hypotheses to an execution request took 681 ns at p95. The detector took 1,062 ns at p95 per 20 ms frame. This only measures in-process scheduling and detection. Actual recognition and window creation dominate.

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

The downloaded tiny.en model used here had SHA-256 `921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f`. A cargo-audit scan using RustSec snapshot `79da0be55` reported no advisories for the 206 locked dependencies. This is a point-in-time dependency check. The Rust suite has 46 ordinary tests on Linux plus two isolated host tests enabled by the Xvfb script. The main verification script also runs the malicious-planner harness and cancellation stress check. The nine audio tests cover packet timing, clipping, playback and interruption. The UI suite exercises preview actions, a narrow viewport, approval and denial, Escape and mic capture.

The loopback provider test streams synthetic recognition deltas, fragmented planner tool calls, host results, reply text and PCM back through the actual adapters. It checks that an early native action occurs before silence and generated tools wait until the final transcript. The hosted OpenAI credentials returned HTTP 401 on the model access check. No live OpenAI speech, tool or voice success is claimed. See the provider guide for the opt-in cloud check.

## Remaining Mac release gates

Apple Silicon Rust cross-checks and Clippy passed for the API build using Clang and Zig Darwin headers on Linux. Swift 6.2.4 parsed the launcher and icon code on Linux, and the Foundation session origin, link and navigation tests ran there. The workflow passed actionlint. A native build and GUI smoke test still require a Mac runner. Follow [the Mac release guide](../packaging/macos/README.md) for the app bundle, Keychain, signing, notarization, microphone access and Accessibility. Until those checks pass, treat the Mac code as unverified for distribution.

