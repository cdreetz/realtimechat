# Choosing when to start a planner request

The local speech adapter can emit cumulative hypotheses every 200 ms and later every 340 ms. Waiting for 120 ms after every update was shorter than either cadence. For example, given “Tell”, “Tell me”, “Tell me about”, “Tell me about trains”, the previous policy could start two calls before “trains” arrived. Both were discarded when the transcript grew. Increasing the turn budget would authorize more work on incomplete input.

The current scheduler keeps a cap of **two speculative calls per turn** and changes when it uses them.

* Skip single words, dangling articles or connectors, and lead-ins such as “could you” and “tell me”.
* Keep a 120 ms wait for a short self-contained snapshot or a first clear question. In speech a recognizer can add a question mark to every intermediate guess. Wait up to 232 ms on a first punctuated speech hypothesis of four or more words. Treat later punctuated revisions like any growing hypothesis. Defer doubled multiword prefixes and tripled first words until the recognition loop clears.
* For growing hypotheses, smooth the observed gaps between changes. Each update gives one third of the weight to the latest gap. Wait one expected interval plus 32 ms.
* Reserve the remaining attempt by waiting 64 ms beyond the larger of the latest and smoothed intervals. Clamp all waits to 120–380 ms.
* A repeated, identical speech hypothesis after at least 120 ms and three quarters of an expected interval can shorten that wait. Identical text still cannot confirm a pending desktop action.
* When a speculative call becomes due, a local classifier match can suppress a redundant planner request. This check has no permission to release a tool. The final transcript still has to qualify on its own.

The wait affects only the start of model inference. An exact matching final with unchanged action context is still required before any held output, speech or proposed tool is released. Even a punctuation change invalidates the old request. A new utterance discards the timing estimate and outstanding work. Committed planning starts immediately if there is no reusable result. Host authorization and the grammar's early dispatch criteria are independent of this timer.

## Paired replay

```sh
cargo test --release -p rt-engine --test speculation_replay -- --nocapture
```

This deterministic test runs the previous two-call, fixed 120 ms policy and the current engine on identical scripted transcripts with a 16 ms clock. It covers short and long questions, regular and uneven updates, repeated hypotheses, wording corrections, punctuation changes, a final rewrite, two long pauses, a fast endpoint and interruption. The cases exercise open-ended planning without native grammar shortcuts. Timing inputs are synthetic. The test neither calls a provider nor measures speech-recognition quality.

A reuse means the active request still matched when the final arrived. Lead is the time between that request starting and the final, summed across successful reuses. It measures available overlap, not guaranteed wall-clock savings. An interrupted request counts as discarded. Total requests include one successful plan per final plus discarded attempts, assuming no follow-up tools or model failures.

The tradeoff is that a final arriving sooner than the estimated next update can lose an overlap opportunity. A long hesitation can still spend both attempts too early. The fixed budget limits this cost, and neither case delays a final request.

The scripted replay in a Prime release build produced these results. It contains 17 planner finals and one interruption.

| Policy | Reused requests | Speculative starts | Discarded | Total requests | Aggregate lead |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed 120 ms | 4 | 31 | 27 | 44 | 251 ms |
| Adaptive | 12 | 23 | 11 | 28 | 1,551 ms |

The adaptive policy lost a 50 ms lead on one early endpoint. Those totals describe the scripted cases only. Neither policy can reuse a speculative call if the final wording differs.

## Replaying recorded hypotheses

```sh
# From desktop/
RT_REPLAY_JSONL="$PWD/docs/conversation-traces.jsonl" \
  cargo test --release -p rt-engine --lib recorded_replay -- --nocapture
```

Provide one JSON object per line. Times are integer milliseconds from the start of the same utterance. Additional fields are ignored.

```json
{"reference":"Tell me about trains","partials":[[600,"Tell me"],[800,"Tell me about"],[1000,"Tell me about trains"]],"heard":["Tell me about trains"],"final_ms":1420}
```

The tool feeds single-segment rows to both versions of the scheduler with the same ticks. It simulates immediate successful host callbacks and leaves model requests in flight until cancellation or reuse. It never opens a real desktop, sends a provider request or prints transcripts during normal operation. The scheduler's decisions can still differ from a live run with delayed host callbacks, an interrupted model connection or a different clock phase.

Planner totals include only turns that needed a committed planner, including follow-ups after native actions. Native-only turns are reported separately with their speculative request counts. The test checks that both policies emit identical native actions in the same order with the same early or final status. Stop requests, empty turns and skipped rows such as multi-segment recordings are counted separately.

The recorded file contains 36 synthetic speech trials. They informed the scheduling policy and should be used as regression checks. To evaluate generalization, point the environment variable at new recordings. The reported opportunity count is an upper bound based on whether *any* partial exactly matched the eventual final at least 120 ms early. A later revision, exhausted budget or an unlucky timer boundary can still prevent a reuse. A match measures agreement with the recognizer's final output, even if it differs from the original spoken request.

## Voice action limits

The local command parser requires a launch verb for spoken placement requests. “Put a browser on the left” arranges an existing browser. “Open a browser on the left” also requests a launch. A typed “put a” retains the explicit article shortcut. Desktop queries in the local intent model must name a relevant concept such as windows, apps, screen, desktop or open state. Fragments like “show me” and “what” do not request a desktop summary.

## Continuous speech

The detector divides a long utterance into bounded ASR chunks while keeping one user turn. Starting at 14 seconds of forwarded audio, including pre-roll, it prefers the first resumption after at least 140 ms of quiet. With uninterrupted speech it splits at 23 seconds. If that threshold falls in silence, it waits for resumed speech or the normal endpoint. Even the longer 900 ms endpoint fits within 25 seconds. A forced split can land within a word.

* On `VadEvent::Start`, send the pre-roll once. It already includes the onset frame.
* On `VadEvent::Continue`, close the previous ASR chunk **before** forwarding the current frame. This frame is the first audio in the next chunk. Keep the current turn, transcript prefix, action history and speculation budget. The detector remains in speech and retains the unfinished-instruction timeout. A chunk boundary alone never commits a user request.
* On `VadEvent::End`, include the current frame, then finalize the turn. Silence normally ends speech at 420 ms, extended to 900 ms for an unfinished instruction.

Run `cargo test -p rt-engine --test vad` from `desktop/` to check the exact split thresholds, repeated boundaries over 70 seconds, silence and resumption at the limit, and cancellation during a pause.
