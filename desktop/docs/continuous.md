# Continuous voice test

## Private Linux gateway

Run `python3 tests/continuous_voice.py --remote --turns 20 --binary target/release/realtime-desktop` on a Linux client with eSpeak NG, SoX, Python websockets and the [gateway client environment](../crates/gateway/README.md#connect-the-mac). Use a loopback address or SSH forwarding. The test drives preview at microphone speed. It excludes physical devices and records client memory only. The zero local Piper value means the voice process is on the gateway.

The interruption gate requires a story whose **text** is still streaming at the next speech boundary. If a fast planner has already finished the text, the check fails even when playback was interrupted. The `interruption_outcomes` summary separates those cases, estimates pending playback from the length of received audio and reports when no audio had arrived. No sample is removed from the original gate. See the [H200 trials](validation.md).

## Managed session

A 12-vCPU Prime Linux sandbox ran the packaged x86-64-v3 service with Whisper base.en, the local Piper voice and two app-managed Qwen3 1.7B servers. The executable SHA-256 was `613c6074ee8daa7b65fcbe85fb6f264d1b4e7fc7569929796920bc16b083e359`. Each session submitted six background jobs and played the same 18 arithmetic questions, six numeric follow-ups and six interrupted stories. All answers, interruptions and jobs passed those checks. The first session failed the separate memory limit.

| Condition | Both models ready | Final to first PCM p50 / p95 | App + voice RSS growth | Result |
| --- | ---: | ---: | ---: | --- |
| [Ordinary package](managed-30-first.jsonl) | 24.61 s | 271 / 1,026 ms | 96.56 MiB | Failed 96 MiB limit |
| [Instrumented, arena disabled](managed-allocator.jsonl) | 23.64 s | 357 / 1,092 ms | 63.88 MiB | Passed |
| [Instrumented, default arena](managed-allocator.jsonl) | 9.06 s | 267 / 1,023 ms | 55.32 MiB | Passed |

The first session lasted 78.7 seconds after startup. The launcher authenticated at 731 ms. The foreground service spent about 4.97 s warming fixed prompts. Three of six interrupted generations had estimated audio still to play. The median time from detected recovery speech onset to the clear event was 40.61 ms. This does not include hardware playback buffers.

The Rust app accounted for 0.49 MiB of the first run's growth and Piper for 96.07 MiB. The largest jumps followed longer story synthesis. In the same run the two separate model servers peaked at approximately 4,079 and 2,790 MiB, with a combined 10.74 MiB for their monitors. The 96 MiB gate applies only to growth in the app and voice process. It does not cap total memory. Two passing repeats do not establish a bound or settle how much variability is due to synthesis length, host cache state or the allocator.

To instrument a repeat use `python3 tests/piper_retention.py session --managed --turns 30` and optionally append `--no-arena`. The interpreter wrapper adds timing and process sampling only for the test. See [Piper retention](piper.md#does-memory-keep-growing-with-sentence-length) for the separate synthetic phrase comparison.

The worker now releases per-frame audio, resampling arrays and the serialized PCM before generating the next frame. Tests check object lifetimes and byte-exact output with native, resampled and empty frames. The synthetic Piper input corpus kept the same SHA-256 digest. The [30-turn package retest](managed-30-final.jsonl) used SHA-256 `43251e911cc2ada1f82cbed42276d44b9ca49241314a17835c728b9760482209`. Its default arena remained enabled. It passed all 24 numeric answers, six interruptions and six background tasks in 78.2 s of paced input. Three interruptions had estimated audio remaining. Combined app and Piper growth was 38.20 MiB. Final transcript to first PCM measured 258 ms at the median and 1,118 ms at p95. Panel authentication took 126 ms. Both models became ready 22.55 s after launch. The different reply lengths and prior repeats preclude attributing the entire memory difference to buffer lifetimes.

### Comparing how the two servers load the weights

Two 12-vCPU Prime Linux hosts ran the same `3ab5aef` packaged executable, Whisper base.en, Piper and Qwen3 1.7B. Each ran two 20-turn sessions, reversing the order between hosts. Both arms used a test-only executable wrapper at `RT_LLAMA_SERVER` to replace the value after `--load-mode` and exec the same absolute llama-server binary. No other server flag changed. The app ships with `none`. Each run passed 12 direct answers, four follow-ups, four interruptions and four worker jobs.

| Host and order | Load mode | Both roles ready | Median final to first PCM | p95 |
| --- | --- | ---: | ---: | ---: |
| [A, first](loader-a.jsonl) | none | 25.83 s | 294 ms | 1,240 ms |
| A, second | mmap | 6.81 s | 289 ms | 1,298 ms |
| [B, first](loader-b.jsonl) | mmap | 18.45 s | 304 ms | 1,308 ms |
| B, second | none | 16.63 s | 328 ms | 1,352 ms |

Both second launches were faster than the preceding launch on the same host. Cache state was uncontrolled. With only 16 replies per session the p95 is the maximum. There is no clear startup winner here.

The separate [host A memory samples](loader-memory-a.jsonl) and [host B memory samples](loader-memory-b.jsonl) read Linux proportional set size (PSS) every 500 ms for part of each session. PSS divides shared pages among mapping processes. Summing the two observed per-role maxima gave about 6.63 and 6.40 GiB with `none`, versus 4.70 and 5.09 GiB with `mmap` on A and B respectively. Other local model processes could share pages. The sampling windows differ and these sums do not measure simultaneous peaks. Test both memory pressure and time to first answer on the target hardware before changing the default.

## Running the test

Run this test on an isolated Linux model host with a release build of the desktop service, Python 3 with `websockets`, eSpeak NG, SoX and a readable `/proc`. Use the [local inference setup](inference.md) for Whisper tiny.en or base.en, Piper and two local Qwen servers. Keep both model servers running across the entire session. They should serve the weights directly, with no network forwarding.

Set absolute paths for `RT_WHISPER_MODEL`, `RT_PIPER_PYTHON` and `RT_PIPER_MODEL`. The following example assumes the Qwen alias and loopback ports from the guide. The default binary is `target/release/realtime-desktop`. Pass `--binary` to test an unpacked release. Choose 20 to 60 turns in blocks of five.

```sh
export RT_CHAT_BASE_URL=http://127.0.0.1:8087/v1 RT_CHAT_MODEL=qwen
export RT_WORKER_BASE_URL=http://127.0.0.1:8088/v1 RT_WORKER_MODEL=qwen
python3 tests/continuous_voice.py --turns 20 --binary target/release/realtime-desktop
```

The harness rejects non-loopback endpoints and requires different foreground and worker ports in the default mode. It passes only the local model settings and a temporary home and task directory to the service. It launches `--launcher` without API or live flags, verifies preview and local recognition, and fails on any desktop action. It uses neither a physical microphone nor a playback device. The test sends no credentials and starts no paid providers.

To include model startup, use the [managed GGUF setup](inference.md#let-the-app-run-the-local-models), without chat or worker URLs. Run `python3 tests/continuous_voice.py --managed --turns 30`. The harness records panel and model readiness from launch in `managed_startup_ms`. It begins paced audio when the planner is ready and the workers are either ready or on standby. A deferred worker leaves the initial combined times null. The first submission starts a separate timer, `first_submit_to_background`. The test fails if either role loses readiness. An absent standby process contributes zero worker RSS. The ordinary turn timings exclude this startup interval. The approximate server and monitor RSS samples in `rss_mib.managed` are separate from the app and Piper memory check. Summing process RSS can count shared pages more than once.

For a control run, append `--no-workers`. This omits all task submissions, ignores worker endpoint settings and rejects any observed job. Use the same binary, server configuration, number of turns and speech fixtures. Alternate the order across paired runs to reduce warm-up bias. A server can retain state between sessions. The comparison measures behavior under these conditions and cannot isolate a particular scheduler or cache effect. Run `python3 tests/test_continuous_voice.py` to check the timing logic with simulated events.

## Session

The fixture generates each question once and sends 20 ms of 24 kHz mono PCM per frame with silence while waiting for a reply. One receiver drains the authenticated WebSocket throughout the test. One launcher, controller, microphone stream and conversation are reused until Stop. Any spontaneous microphone restart fails the run.

Each five-turn block submits a short arithmetic task to the separate worker and runs these speech turns.

1. Ask for two plus two or three plus three, alternating between blocks.
2. Ask “What is one more than that?” The expected result changes with the previous answer. This exercises recent conversation history.
3. Ask for two plus two again.
4. Request a long story. Alternate between starting the next request during text generation and waiting for the first voice packet.
5. Interrupt with a spoken two-plus-two question. The microphone remains on. Check for a new clear-audio boundary, reply and PCM.

At the end, the test waits for a nonempty result from every background job. Stop must clear audio, disable the microphone and allow a clean launcher exit. The temporary task directory is removed. The script limits each turn to 14 seconds, with an overall session budget of six seconds per turn plus 20 seconds.

## Interpret the JSON lines

The per-turn record includes the synthetic final transcript, expected number, answer match, worker overlap, received audio duration and timestamps. On arithmetic and follow-up requests, `answer_numbers` contains up to twelve integer tokens, including English numbers from zero through twenty. The last number in the answer must match the expected result. A mismatch can originate in recognition, conversation history or generation. This check cannot score mathematical reasoning. The script omits raw planner replies, task output, credentials, links and file paths. Errors identify the affected request and last observed stage.

The summary reports medians, nearest-rank p95 and maxima. A small sample can put the maximum at p95. Read the final `status` line and process exit code alongside the metrics. A matching partial transcript can let the planner generate a response before recognition commits. Sub-millisecond first-token intervals then measure delivery of a buffered result. They cannot establish raw model throughput.

| Field | Meaning |
| --- | --- |
| `arithmetic`, `context` | Matching replies and attempts, including recognition mistakes |
| `interrupted_streams` | Story replies still streaming when the next onset cleared audio, followed by attempts |
| `interrupted_with_pending_pcm` | Interruptions with more audio received than could have played since the first packet, estimated at normal speed |
| `worker_overlap_turns` | Speech turns during which at least one worker was reported running |
| `first_transcript_ms` | First fixture frame to the first nonempty transcript |
| `final_to_token_ms`, `final_to_pcm_ms` | Final transcript receipt to the first reply token metric or binary PCM, for ordinary turns |
| `recovery_clear_ms` | First frame of the interrupting question to the service's clear-audio event, including onset detection |
| `recovery_pcm_ms` | Final transcript to PCM on the interrupting question only |
| `rss_mib` | Sampled resident memory of the service and its Piper child, in MiB |

The test requires every requested interruption to occur during generation and correct numeric results on every direct and context-dependent question. In default mode all submitted tasks must finish with output and at least one speech fixture must overlap a running worker. Output timing ends at the WebSocket. It excludes the audio device, speaker acoustics and browser scheduling.

### Attributing a slow turn

The new harness records these diagnostics without changing the service protocol.

* `fixture_ms` starts at the first input frame and ends when the fixture and its requested reply milestone are complete. The next task submission, memory sample and wait for the next clear-audio event are outside this window.
* `worker_overlap_ms` counts the time within each window when at least one job was observed running. Multiple active jobs count once. The fields cover the entire fixture, final transcript to first token, final transcript to first PCM and first token to first PCM. An absent PCM packet, or one arriving after the fixture ends on a token interruption, leaves the two PCM windows null. Task state arrives over the WebSocket and can lag actual computation.
* `worker_overlap_turns` counts any overlap during a fixture, including interrupted stories. `worker_wait_turns` counts overlaps in each reply window across **ordinary turns only**. A worker can run while the speaker is talking and finish before the planner's reply is due.
* `planner_starts_ms` lists every observed Model start event relative to the first input frame. `planner_attempts` counts all starts and `speculative_attempts` counts those preceding the final transcript. Event order resolves rounded timing ties. Successful conversational turns permit at most two speculative starts and one subsequent committed start.
* `plan_reused` is inferred when output succeeds with the last start before the final. In this tool-free test that means a speculative request carried over. `reuse_lead_ms` measures its head start. This says nothing about provider-side prompt caching. `last_start_to_token_ms` includes any time generated text spent waiting for the transcript to commit. The `planner` summary covers ordinary turns.
* `token_to_pcm_ms` includes generation up to a speakable phrase, speech synthesis and delivery to the socket. A delay here cannot be assigned to Piper alone.

On each ordinary reply the script records Linux resident memory separately for the service and its one Piper child in `rss_mib.app` and `rss_mib.piper`. The summary compares the second and last four-reply blocks for each process and for the combined samples, skipping first-use allocations. Combined growth over 96 MiB fails this short regression check. The samples can double-count shared pages and miss transient peaks. They exclude the two separately hosted model servers. A short stable run cannot rule out slower leaks.

**Earlier recordings below used a longer overlap window.** They counted task status changes through the next clear-audio event. A job submitted for the following fixture could therefore count against an already finished reply. Those historical totals cannot establish that a worker was active during first-token or first-audio latency.

## Two earlier 20-turn sessions

Two separate 12-vCPU Prime VMs cloned from the same environment ran the same release binary with Whisper base.en, local Piper and two Qwen3 1.7B servers. The [memory-mapped session](continuous-mapped.jsonl) used servers that had been idle. The [resident session](continuous-resident.jsonl) used `--load-mode none` on both model servers and ran the app's `--warm-planner` in preview before the test. These two observations combine different loading and warm-up conditions. They cannot isolate either change.

| Measurement | Memory-mapped | Resident and prewarmed |
| --- | ---: | ---: |
| Session duration | 55.84 s | 52.02 s |
| First transcript, median / p95 | 406.62 / 509.10 ms | 406.37 / 500.69 ms |
| Final transcript to token, median / maximum | 26.61 / 3,798.68 ms | 25.18 / 991.35 ms |
| Final transcript to PCM, median / maximum | 253.61 / 4,122.45 ms | 244.29 / 1,199.40 ms |
| Final transcript to complete reply text, median / maximum | 220.62 / 3,986.89 ms | 205.47 / 1,161.40 ms |
| Interrupting input to clear-audio, median / maximum | 40.87 / 41.40 ms | 40.56 / 41.13 ms |
| Interrupting final transcript to PCM, median / maximum | 261.31 / 292.86 ms | 244.29 / 247.10 ms |
| Turns with a running background worker | 8 | 7 |
| Combined RSS growth | 20.83 MiB | 38.81 MiB |

Both runs completed four worker jobs. All four interruptions per session arrived before the story finished generating, two with estimated outstanding PCM. The first memory-mapped turn accounted for its four-second audio delay. The 16 ordinary replies per run give a nearest-rank p95 equal to the maximum.

Each run matched all twelve direct arithmetic answers and three of the four follow-ups. Both missed turn 12 after the answer four. The synthetic follow-up was transcribed correctly as “What is one more than that?” The earlier test allowed a match anywhere in the answer and reported transport success despite the missed question. These runs preceded the addition of `answer_numbers`.

In a direct replay, the model answered seven, repeating a result from an earlier exchange. Adding a reminder to the prompt still produced seven. Restricting short references to the last two exchanges produced five. The change applies only to conversational prompts of at most twelve words that contain a reference such as “it” or “that” without an explicit recall cue. The service retains up to six exchanges for other questions, explicit recall and tool requests. This English heuristic can miss a reference to an older answer.

## Stricter 30-turn session

The [packaged Linux binary](continuous-final.jsonl) ran the stricter check on the resident setup after the context change. In 73.42 seconds, one microphone stream carried eighteen direct questions, six follow-ups and six interrupted story requests. All 24 numeric replies ended with the expected number. All six interruptions reached the service before the story finished generating. Three had estimated audio still to play. All six background tasks completed, with workers running during eleven voice turns.

| Measurement | Samples | Median | p95 |
| --- | ---: | ---: | ---: |
| Input to first transcript | 30 | 401.07 ms | 520.76 ms |
| Final transcript to first token | 24 | 24.04 ms | 170.30 ms |
| Final transcript to first PCM | 24 | 239.43 ms | 403.74 ms |
| Interrupting question to clear-audio | 6 | 39.39 ms | 41.17 ms |
| Interrupting final transcript to first PCM | 6 | 238.03 ms | 245.95 ms |

Combined service and Piper RSS grew 37.73 MiB between the measured blocks. These are repeated synthetic inputs. One transcription changed “dog” to “nog” in a story request. The story check scores interruption, not narrative accuracy. The transcript-to-PCM timer excludes endpoint detection, device buffers and acoustic playback.

## 60 turns on the updated package

After the speech backlog and microphone restart fixes, the [extracted release](continuous-60.jsonl) completed a 147.58-second session with the same resident model setup. The service used one connection throughout. It passed 36 direct questions, 12 follow-ups and 12 interruptions. Six interruptions had estimated PCM still to play. Twelve background jobs finished, with a worker active during 23 turns.

| Measurement | Samples | Median | p95 | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Input to first transcript | 60 | 405.54 ms | 502.04 ms | 678.87 ms |
| Final transcript to first token | 48 | 24.16 ms | 127.77 ms | 808.06 ms |
| Final transcript to first PCM | 48 | 240.47 ms | 360.49 ms | 1,016.38 ms |
| Interrupting question to clear-audio | 12 | 40.07 ms | 41.53 ms | 41.53 ms |
| Interrupting final transcript to first PCM | 12 | 245.34 ms | 330.58 ms | 330.58 ms |

Combined resident memory grew from 409.70 to 490.83 MiB between the second and last blocks. The app peaked at 213.10 MiB and the Piper child at 278.30 MiB in this run. The [isolated speech worker test](piper.md) examines how much memory the voice runtime retains over a longer series. The two model servers are outside both measurements.

The three slowest ordinary first-audio arrivals were turns 11, 57 and 17. They took 808.06, 251.77 and 127.77 ms respectively from final transcript to first token. Once the first token arrived, each took a further 208–233 ms to deliver PCM. The recorded first-token interval accounts for most of the difference between these turns. The old trace has no request start times, server queue data or prompt-cache counters to identify the underlying cause.

## Scheduling and worker interference

Two 12-vCPU Prime hosts ran the same release-mode service, Whisper base.en, Piper and resident Qwen3 1.7B Q8 model. The service executable had SHA-256 `19154a689d7e76b90963d036bcb8f8fb83bbbe7ee9a82e00877ca796deba7bab`. This was the integration build with Stop acknowledgements, before the final UI and voice-toggle changes. The test uses a WebSocket client without a browser. Each foreground model server started fresh and received one separate preview warm-up before its first session. The second session reused that server. The two-thread worker server stayed separate. A solo session submitted no tasks.

The [reference configuration](inference.md) used three foreground slots with four threads, a context of 16,384 tokens and `--load-mode none`. Host A changed only `--parallel 3` to `--parallel 1`. Host B instead added `--batch-size 64 --ubatch-size 64` to the three-slot configuration. The reference ran before the change on each host. Worker order reversed between hosts.

Each row covers 30 voice turns, with 24 ordinary replies and six interruptions. All 192 numeric responses and 48 interruptions passed across the eight sessions. Speech timing starts at the final transcript and ends at the first PCM packet at the client. Times in each measurement column are median / p95 / maximum in milliseconds.

| Host and run order | Three slots | Changed configuration |
| --- | --- | --- |
| A, workers first | [308.76 / 1,216.33 / 1,471.33](latency-a-workers.jsonl) | [283.36 / 566.39 / 666.06](latency-a1-workers.jsonl) |
| A, solo second | [251.03 / 356.67 / 371.06](latency-a-solo.jsonl) | [257.48 / 419.91 / 499.64](latency-a1-solo.jsonl) |
| B, solo first | [298.00 / 1,249.94 / 1,872.57](latency-b-solo.jsonl) | [303.45 / 921.58 / 928.23](latency-b64-solo.jsonl) |
| B, workers second | [272.49 / 635.85 / 839.01](latency-b-workers.jsonl) | [268.28 / 480.16 / 857.26](latency-b64-workers.jsonl) |

On both first reference sessions, turn eleven started two speculative calls before a third request on the final transcript. Both clients heard the same question. Waiting for the first token consumed 1,193 ms on A and 1,625 ms on B. Host A observed a running worker for just 16 ms of that wait. Host B had no worker jobs. The foreground server logs showed a cancelled request still processing while the committed request began. The same outlier can occur without a background job.

One slot reduced the first session's tail, but increased p95 by 63 ms in the second session. Smaller batches helped the tail on B but had little effect on medians. The [host A](latency-a-pairs.jsonl) and [host B](latency-b-pairs.jsonl) comparisons include separate statistics for matching transcripts. Between 22 and 23 of 24 ordinary transcripts matched exactly in each pair. Repeated phrases, order and prompt caching limit the comparison. Test a dedicated single foreground slot for a single controller. Keep worker traffic on a separate service.

Run the comparison from the desktop directory. Within each pair, supply reference then candidate even when the candidate ran first. Use `BA` for a reversed execution order. Signed per-turn differences use candidate minus reference. A percentile of these differences can differ from subtracting two percentiles.

```sh
python3 tests/test_compare_continuous.py
python3 tests/compare_continuous.py --order AB,AB \
  docs/latency-a-workers.jsonl docs/latency-a1-workers.jsonl \
  docs/latency-a-solo.jsonl docs/latency-a1-solo.jsonl
python3 tests/compare_continuous.py --order AB,AB \
  docs/latency-b-solo.jsonl docs/latency-b64-solo.jsonl \
  docs/latency-b-workers.jsonl docs/latency-b64-workers.jsonl
```

## Does waiting for more speech help the second model request?

We tested a change to the **last** of two allowed speculative requests on local speech. Once the normal timer permitted that request, the candidate also required 200 ms of quiet or another 220 ms of stable text. It skipped a new second attempt after the detector ended the utterance. First attempts, final input, typed text, API recognition and host actions kept their existing rules.

Both hosts ran the same three-slot configuration as the reference above. Each 30-turn session started fresh model servers and a preview warm-up. The first host ran the reference first with six worker jobs. The other ran the candidate first without workers. The service binaries came from revision `221f728`, with the scheduling change applied only to the candidate. Timing starts at the final transcript and ends at the first PCM packet at the client.

| Paired sessions | Reference median / p95 | Candidate median / p95 | Median paired change for identical transcripts |
| --- | ---: | ---: | ---: |
| [Workers, reference first](gate-workers-pair.jsonl) | 294.29 / 1,008.93 ms | 272.66 / 1,029.85 ms | −7.85 ms on 23 replies |
| [Solo, candidate first](gate-solo-pair.jsonl) | 306.88 / 1,123.92 ms | 288.83 / 1,076.05 ms | +4.46 ms on 24 replies |

Each run passed 18 arithmetic answers, six follow-ups and six interruptions. With workers, reuse fell from eight ordinary replies to six. The service made 70 total planner requests in both runs. Without workers, both runs reused seven ordinary replies and total requests fell from 71 to 68. The slower eleventh turn still took over 1.16 seconds in both candidate runs. The solo run had a lower overall median while the median of paired differences was slightly worse. With only 24 ordinary replies, p95 is the second slowest observation. These results do not justify changing the default.

```sh
python3 tests/compare_continuous.py --order AB,BA \
  docs/gate-workers-base.jsonl docs/gate-workers-gate.jsonl \
  docs/gate-solo-base.jsonl docs/gate-solo-gate.jsonl
```

### Longer wait and voice memory

A second candidate waited for 320 ms of quiet or 420 ms beyond the normal timer. Both sessions reused the earlier reference recordings. In each pair the later candidate took 54 total planner requests, including the six interrupted stories. The tradeoff was consistent across hosts. Slow replies got faster while a typical reply took longer.

| Scenario | Reference median / p95 | Longer wait median / p95 | Total planner requests |
| --- | ---: | ---: | ---: |
| [Workers](gate-workers-later-pair.jsonl) | 294.29 / 1,008.93 ms | 357.52 / 517.62 ms | 70 → 54 |
| [Solo repeat](gate-solo-later-pair.jsonl) | 306.88 / 1,123.92 ms | 348.87 / 551.76 ms | 71 → 54 |

The [first solo attempt](gate-solo-later-rss-failure.jsonl) failed the 96 MiB growth limit after completing the response checks. Combined service and Piper RSS grew 100.99 MiB, of which Piper accounted for 100.63 MiB. The largest jumps occurred at turns ten and twenty, after the longer story replies. The comparison tool rejects this recording. The [repeat](gate-solo-later.jsonl) used the same executable and limit. It passed with 60.28 MiB growth. This variability remains a release concern.

On the other host a [solo control with the ONNX CPU arena disabled](gate-solo-noarena.jsonl) passed at 60.59 MiB growth and 341.75 / 492.97 ms median / p95. The host changed, and the control and repeat had similar memory growth. These short samples cannot establish a fix. The [1,024-phrase memory test](piper.md#memory-over-1024-phrases) provides a longer comparison. Neither timing experiment changed the shipped scheduler.

```sh
python3 tests/compare_continuous.py --order AB,AB \
  docs/gate-workers-base.jsonl docs/gate-workers-later.jsonl \
  docs/gate-solo-base.jsonl docs/gate-solo-later.jsonl
```
