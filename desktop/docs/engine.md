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

The local grammar starts at the beginning of the request. Normally an early command must match across two distinct successive hypotheses and reach a boundary such as “and”, “then”, punctuation followed by another clause, or “while”. A single final can immediately dispatch an unambiguous local command.

### A stable move after a verified launch

In private speech mode a recognizer can repeat a complete instruction while speech continues. For example, “Open Calculator and move it left.” can appear several times before the recognizer hears the following question. [The scheduler](../crates/engine/src/placement.rs) can dispatch that placement while waiting for the next words. This rule can only move the app whose launch already succeeded during this utterance.

- The controller must still be receiving microphone audio for this turn. A typed request, a reconstructed command prefix, a reconnect or a partial arriving after commit cannot provide evidence.
- Three consecutive observations must agree on the complete launch and explicit placement, ending in a single period. There must be at least 320 ms and at most 660 ms between first and last, with each gap between 120 and 360 ms. The launch receipt must be less than or equal to four seconds old.
- The private recognizer reports the 24 kHz sample count it used for each decode. The counts must advance within those same time bounds, land on complete frames, and trail the latest capture by no more than 240 ms. Missing counts disable this optimization. Legacy recognizers keep their normal transcript and final command paths.
- The detector uses recent voice decisions at the reported cutoffs to require 40 ms of new voiced audio per gap and 160 ms total. A pause of 140 ms at a cutoff or at receipt breaks continuity. Audio that arrived after a decode began cannot confirm that decode.
- Changes discard the pending evidence. A correction with a separate question can leave a completed move in effect. In that case the client asks for a new instruction naming the app and position while the question proceeds. Stop cancels outstanding work. Once macOS accepts an action it may finish.

These thresholds are specific to the current recognizer cadence. [The onset sweep](../tests/placement_onsets.py) measures the hypotheses the GPU actually sends using one pinned recording and five leading silence lengths. It exercises speech recognition only. Verify real actions separately with the [Mac panel test](../packaging/macos/README.md#check-a-real-window-through-the-conversation-panel).

The parser understands open, launch, focus, switch to, snap, move, maximize and placement requests for the six supported apps. For example, try “Open an editor on the left, put a notepad on the right”, “Move Notes to the left”, “What's open?” and “Type into editor: Hello”. The last two wait for final text. The driver requires one-time approval for each typing request. Dictation payloads are never parsed as more commands.

Negation, quotation, hypotheticals and delay words block the local early path. This is a conservative English grammar and cannot anticipate a later change of mind or every transcription error. Revision replaces queued work. An already-started host call may finish. A later layout correction can move the same app again, but an app already opened stays open. There is no implicit undo. The action ledger lasts one turn, so repeating a command in a later turn is allowed.

### Changing a request mid-sentence

- “Open Terminal, actually open Calculator” resolves to one Calculator launch if the correction arrives before dispatch. “Open Notes on the right, actually put it on the left” preserves the launch and changes the placement.
- A replacement must be a complete command after a recognized correction phrase. The original request must refer to one app. A second correction, a missing command or an unresolved retraction prevents the planner from getting desktop tools. Reviewed dictation still preserves literal text.
- A change that removes an in-flight early action signals cancellation to the host. The helper discards late results by operation ID and waits for final text before any more actions in that turn. If the final asks for the same interrupted launch, the helper asks the user to check the desktop. Retrying automatically could create another window.
- The authenticated native Stop handler cancels the active operation before notifying the controller. A pending Stop prevents the helper from admitting new operations, including a late model result or an approval that was already in the socket buffer. An operation already delivered to the OS can still finish.

The ordinary acoustic endpoint is 420 ms of quiet. Two or more consecutive strong high-frequency frames at that boundary can extend it by at most 120 ms to catch the vowel after an unvoiced consonant. This signal cannot start speech by itself or reset the silence counter. An unfinished request retains its separate 900 ms limit.

## Which tools a planner can request

The grammar, local classifier and planner share a check for reported speech and negation across the current hypothesis. For example, “Open Notes and launch Calculator is what she said” should leave both apps alone when the helper receives that full sentence. In reviewed dictation the words after the destination are literal text.

- A request like “Write a poem about winter” goes to conversation without desktop tools. Writing or inserting into a recognized destination is a separate path with mandatory review.
- Follow-ups such as “go ahead” or “check my math” cannot revive a withdrawn launch from history. Ambiguous verbs require a desktop object or a recognized window reference in the new request.
- A simple desktop status question can request a summary. It cannot request a launch or a window change.
- For an explicit single-app launch that reaches the model, the planner receives just the launch schema and one permitted target. The helper validates the entire response before dispatch. A missing call, a second call or a different operation invalidates the batch. The scheduler discards model narration and replies from the host result. This removes the network round trip for a summary and prevents a premature success claim.
- Compound desktop requests and explicit tool delegation still have broader permissions. The checks are an English-language filter with a bounded set of operations. They do not guarantee that every model interpretation will match the user's intent. Use preview to check unfamiliar requests.

The [scope regression](../tests/launch_scope.py) runs a real preview helper against a local model fixture. It tests invalid responses before and after the final transcript and checks that a subsequent valid request succeeds in the same session.

## Reviewed local commands

A direct request such as “Click the File menu in Notes” waits for the final transcript. While a request starts with “click” or “press”, the scheduler suppresses speculative planning, including common fillers and quoted labels. This extra check only delays planning. It cannot authorize a press. The final must still pass the [strict local grammar](host.md#inspecting-and-activating-controls) for direct lookup.

The engine marks recognized local control and dictation requests private as soon as it parses the final. The flag survives completion and resets at the next speech onset. This keeps labels and dictated text out of planner history even when an earlier failure prevents execution. A model cannot supply a local named-control request. The host resolves a live request once, retains the exact control for review and rechecks it before pressing.

## Local action model

When a final transcript misses the grammar and has no queued clause, the Rust classifier can still handle phrases such as “Please fire up my editor” and “Bring the browser to the front”. It learns multinomial naïve Bayes weights once per process from [108 labeled examples](../crates/engine/data/intent-train.tsv). Each example uses a placeholder for exactly one app or omits the target for desktop queries. Training uses uniform class priors and additive smoothing of 0.12. A decision needs a 4-to-1 likelihood margin over the runner-up. The margin is a rejection threshold, not a probability of correctness.

The labels cover open, focus, left, right, maximize, describe and reject. The classifier abstains on unknown vocabulary, conflicting directions, multiple targets and many indirect requests. Final slot checks require a compatible verb, direction and target. The model cannot propose typing, inspect UI labels, press controls or dispatch early. An abstention hands the request to the configured planner if available. A separate deterministic dictation rule accepts the acoustic confusion “tight in Notes” as a request to **review** an insertion only on microphone turns. The user sees the original transcript and exact proposed text before deciding. The rule never infers a missing dictation verb.

In a Prime Linux release build, the combined grammar and model matched **39 of 40** positive requests in the [evaluation set](../crates/engine/data/intent-eval.tsv), abstaining once. The 40 negative cases produced zero actions. None of the 80 single-request cases executed at any interim word prefix. The evaluation uses hand-written English commands and related phrasings, including templates also represented in training. It measures first-action selection on text. It does not establish performance on unfamiliar speech, other accents or real-world noise.

| Prime CPU probe | p95 |
| --- | ---: |
| Final transcript to first scheduler decision across the 80 cases | 1,462 ns |
| Start + two partials to first early dispatch | 641 ns |
| Held plan + final to dispatch and speech request | 691 ns |
| Detector processing one 20 ms frame | 1,062 ns |

Final dispatch had a median of 851 ns. The other three probes ran for 25,000 measured iterations each. All are scheduler or detector timings. They exclude model inference for speech recognition, network delay, display and OS work.

## Stream and cancellation contract

1. Create one `Engine::new(online)` per session. Start each typed or spoken turn with `Input::SpeechStart`. Call `engine.mark_voice()` immediately afterwards for microphone turns only. Stop prior playback and discard prior work on `Effect::Reset`.
2. For voice, feed 480 signed mono samples at 24 kHz into `Vad::push`. On `Start`, forward the returned pre-roll once, including the current frame. While active, forward each frame once. On `Continue`, seal the previous chunk before forwarding the current frame. On `End`, commit after forwarding the last frame. The driver checks generation and provider item IDs.
3. Deliver the entire cumulative hypothesis, including the prefix from earlier chunks, in `Input::Transcript`. Use one final per utterance. Feed `Tick` with monotonic milliseconds. Native commands bypass network planning. The [adaptive scheduler](../crates/engine/README.md) waits 120–380 ms according to revision timing and caps speculative requests at two per turn.
4. Hold every speculative model delta and tool call. Reuse them only on an exact matching final with unchanged action context. A revision cancels the request. Model tools always wait for final input. A speculative failure falls back to one committed request.
5. Send committed `Reply` text to the UI immediately. Queue each `Speak` phrase on a separate bounded audio path. A complete tool batch can dispatch without waiting for a single byte of synthesized audio. Include actual action results in subsequent requests. Return an `ActionResult` for every dispatch, including denial and host failure. Failure stops dependent operations.
6. On `Interrupt` or a standalone “stop”, abort active model work, clear queued playback and cancel unstarted desktop work. An in-flight OS operation cannot be rolled back. Only a new speech start can reopen input. Model and action IDs are session-unique and discard late callbacks.

The acoustic gate uses a DC blocker, a ratio of first-difference to signal power, a moving noise estimate and separate attack and sustain thresholds. It requires 60 ms of voiced frames and carries up to 300 ms of onset history. It waits 420 ms of quiet before committing and extends this to 900 ms for unfinished connectors or a dictation target awaiting text. It prefers chunk boundaries at short pauses after 14 seconds. Continuous voice forces a split at 23 seconds that can divide a word. Empty chunks in a long request and transcripts over 16 KiB stop processing. Echo cancellation depends on the capture device or browser. The gate cannot identify the speaker or reliably reject nearby speech, music or speaker echo.

## First spoken phrase

The speech queue receives completed sentences immediately. The opening phrase can also end at a comma, semicolon, colon or dash after 45 spoken characters. A plain opening clause with at least four words can go out after 28 characters if the last word contains a lowercase letter. This shorter threshold excludes numbers, lists with prior punctuation and markup. Without a boundary the first phrase goes out at the first word break at or beyond 95 characters. Subsequent phrases favor complete sentences, with a fallback at 180 characters. A tool boundary or the end of a response flushes the remaining phrase.

The scheduler buffers incomplete words so a streamed decimal stays intact. It omits fenced code, URL tokens and unusually long tokens from synthesis, while the UI still receives the complete text. Those omissions do not consume the first phrase's character budget. These thresholds decide when synthesis can begin. Audible onset also depends on synthesis and playback.

## Limits and measurement

The scheduler retains one current transcript, one replaceable queue, one active model request and one active desktop call. It allows up to two speculative requests per turn, five committed model rounds, twelve dispatched actions and 16 KiB each of transcript and generated text. `Engine::stats()` counts revisions, speculation starts and reuses, stale events, duplicate suppression, actions, early actions, and model rounds. It stores no content in the counters.

Run these from `desktop/` on the build host.

```sh
cargo test -p rt-engine
cargo test --release -p rt-engine --test intent_eval -- --nocapture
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

The recognizer installs whisper-rs logging hooks with both logging backends disabled before loading a model. This silences native debug messages that otherwise expose decoded tokens even with per-request printing turned off. The replay tools intentionally print fixture transcripts. Only use them with non-sensitive audio.

Shortened encoder windows can produce incomplete or repeated phrases. For clips up to six seconds, a final ending on an article, connector or preposition gets one wider-context decode. The new result must preserve the original prefix except its dangling final word, add words, and end cleanly. A repeated multiword hypothesis is held until the final and needs independent confirmation. The recognizer never dispatches a string formed by deleting repeated words. Dictation is excluded from this repeated-phrase repair.

To check speech separately from text, the [preview evaluation](../crates/engine/voice_eval.py) synthesizes twelve sample requests and distractors with Piper and sends 20 ms microphone frames at wall-clock speed to a new local preview session. It checks the action sequence, target app, layout and review request. It always declines dictation and does not score the spelling of the proposed text. The first Python needs `websockets` and the second needs the same Piper environment used for speech output.

```sh
cargo build --release -p realtime-desktop --features local-asr
python3 crates/engine/voice_eval.py target/release/realtime-desktop \
  /path/to/ggml-base.en.bin /path/to/piper/bin/python3 /path/to/voice.onnx
```

Set `RT_EVAL_EXTRA=1` to include six additional short requests and distractors. The first 12 cases provided the acoustic baseline and informed the retry policy. Compare them separately from the extra six. A single synthetic voice and noise-free PCM cannot measure real microphone performance.

This is repeated inference over growing audio, without a streaming encoder cache. Longer utterances cost more, and the model can revise previously recognized text. The recognizer uses greedy decoding, up to four CPU threads and a shorter encoder window on clips below 28 seconds. Keep the first experiments in preview mode. Using local recognition does not prevent a separately enabled remote planner or voice provider from receiving text.
