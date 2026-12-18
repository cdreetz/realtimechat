# Streaming inference and action scheduling

`rt-engine` owns the microphone gate, the small English command grammar, and scheduling for one foreground conversation. It accepts cumulative transcripts, model deltas and results, and emits ordered operations. The driver owns network I/O, cancellation handles, the desktop worker, permissions and audio playback. This separation lets a slow speech synthesizer run alongside model decoding and tool dispatch.

The engine runs the acoustic detector and command recognizer locally in Rust. The API-backed version delegates neural speech recognition, open-ended reasoning and voice synthesis to providers. No neural weights are bundled. The event boundary is also where a local model runner can replace each provider.

## What can happen before endpointing

For “Open the editor on the left and open Calculator”, the host can open and position the editor while the speaker is still naming the next app.

| Incoming evidence | Engine output |
| --- | --- |
| `Open the editor on the left` | Preview an open and a snap. |
| `Open the editor on the left and` | Dispatch the open. Queue the snap behind its result. |
| `Open the editor on the left and open Calculator` | Preview the full sequence. Any queued work reflects the newest hypothesis. |
| Matching final transcript | Dispatch remaining actions once, in order. Report the host result. |

The local grammar starts at the beginning of the request. A command must match across two distinct successive hypotheses and reach a boundary such as “and”, “then”, punctuation followed by another clause, or “while”. A repeated identical partial adds no evidence. A single final can immediately dispatch an unambiguous local command. Streaming is still useful when ASR sends only one partial, but the first action may then wait for the final.

The parser understands open, launch, focus, switch to, snap, move, maximize and placement requests for the six supported apps. For example, try “Open an editor on the left, put a notepad on the right”, “Move Notes to the left”, “What's open?” and “Type into editor: Hello”. The last two wait for final text. The driver requires one-time approval for each typing request. Dictation payloads are never parsed as more commands.

Negation, quotation, hypotheticals and delay words block the local early path. This is a conservative English grammar and cannot anticipate a later change of mind or every transcription error. Revision replaces queued work. An already-started host call may finish. A later layout correction can move the same app again, but an app already opened stays open. There is no implicit undo. The action ledger lasts one turn, so repeating a command in a later turn is allowed.

## Stream and cancellation contract

1. Create one `Engine::new(online)` per session. Start each typed or spoken turn with `Input::SpeechStart`. Stop prior playback and discard prior work on `Effect::Reset`.
2. For voice, feed 480 signed mono samples at 24 kHz into `Vad::push`. If the detector was already active **before** this call, forward the frame. On `Start`, forward the returned pre-roll once, including the current frame. On `End`, commit after forwarding the last frame. Keep ASR segment IDs in the driver to reject stale transcript callbacks.
3. Deliver each complete current hypothesis in `Input::Transcript`. Use one final per segment. Feed `Tick` with monotonic milliseconds to enable speculation. A native command bypasses network planning. Other multiword requests can start a model call after 120 ms without a changed hypothesis.
4. Hold every speculative model delta and tool call. Reuse them only on an exact matching final with unchanged action context. A revision cancels the request. Model tools always wait for final input. A speculative failure falls back to one committed request.
5. Send committed `Reply` text to the UI immediately. Queue each `Speak` phrase on a separate bounded audio path. A complete tool batch can dispatch without waiting for a single byte of synthesized audio. Include actual action results in subsequent requests. Return an `ActionResult` for every dispatch, including denial and host failure. Failure stops dependent operations.
6. On `Interrupt` or a standalone “stop”, abort active model work, clear queued playback and cancel unstarted desktop work. An in-flight OS operation cannot be rolled back. Only a new speech start can reopen input. Model and action IDs are session-unique and discard late callbacks.

The acoustic gate uses a DC blocker, a ratio of first-difference to signal power, a moving noise estimate and separate attack and sustain thresholds. It requires 60 ms of voiced frames and carries up to 300 ms of onset history. It waits 420 ms of quiet before committing, extends this to 900 ms for unfinished connectors or a dictation target awaiting text, and caps each segment at 45 seconds including pre-roll. These are frame-count thresholds, not measured microphone-to-action latencies. Echo cancellation is provided by the capture device or browser. The gate cannot identify the speaker or reliably reject nearby speech, music or speaker echo.

## Limits and measurement

The scheduler retains one current transcript, one replaceable queue, one active model request and one active desktop call. It allows up to two speculative requests per turn, five committed model rounds, twelve dispatched actions and 16 KiB each of transcript and generated text. `Engine::stats()` counts revisions, speculation starts and reuses, stale events, duplicate suppression, actions, early actions, and model rounds. It stores no content in the counters.

Run these from `desktop/` on the build host.

```sh
cargo test -p rt-engine
cargo run -p rt-engine --example vad_replay -- ../sample/female.wav
cargo bench -p rt-engine --bench dispatch
```

The replay reads the repository's mono PCM fixture, integrates each 44.1 kHz input interval into 24 kHz samples, and reports gate transitions without calling a provider. The benchmark records p50, p95 and p99 over 25,000 iterations of each scheduling scenario after warm-up. It measures CPU and allocation time for the detector or complete event sequence. The timestamps supplied to the scheduler are synthetic. Compare microphone-to-ASR time, first useful hypothesis to visible action, host execution, and first audible response separately in a live setup.

## Optional on-device speech recognition

The `rt-local-asr` crate runs English recognition with whisper.cpp through `whisper-rs`. Its `whisper` feature is optional. Build it on a host with a C++ compiler, CMake, Clang and libclang. For a standalone replay, supply a trusted [whisper.cpp English tiny model](https://huggingface.co/ggerganov/whisper.cpp/tree/main) and the repository's existing speech fixture.

```sh
cargo test -p rt-local-asr
cargo run --release -p rt-local-asr --features whisper --example replay -- \
  /path/to/ggml-tiny.en.bin ../sample/female.wav
```

The replay measures model load and each decode separately. It processes successive windows as fast as the CPU allows and prints the recognized text. It neither drives a desktop nor uploads audio. Recognizing a complete sentence on this fixture does not establish the error rate on desktop commands.

The local path reuses one decoder state across calls. A two-phase low-pass filter converts incoming 24 kHz samples to Whisper's 16 kHz input. The `Segment` helper makes the first hypothesis eligible at 600 ms of buffered audio, including pre-roll. It then requests updates every 200 ms for the first four seconds and about every 340 ms afterwards. The endpoint bypasses that schedule. A blocking worker decodes one hypothesis while the microphone keeps capturing. The driver drains accumulated frames before taking the next snapshot. This skips obsolete work when decoding falls behind. The newest cumulative hypothesis replaces the prior one in the same scheduler used for API transcripts.

This is repeated inference over growing audio, without a streaming encoder cache. Longer utterances cost more, and the model can revise previously recognized text. The recognizer uses greedy decoding, up to four CPU threads and a shorter encoder window on clips below 28 seconds. Keep the first experiments in preview mode. Using local recognition does not prevent a separately enabled remote planner or voice provider from receiving text.
