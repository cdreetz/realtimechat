# Continuous local voice test

Run this test on an isolated Linux model host with a release build of the desktop service, Python 3 with `websockets`, eSpeak NG, SoX and a readable `/proc`. Use the [local inference setup](inference.md) for Whisper tiny.en or base.en, Piper and two local Qwen servers. Keep both model servers running across the entire session. They should serve the weights directly, with no network forwarding.

Set absolute paths for `RT_WHISPER_MODEL`, `RT_PIPER_PYTHON` and `RT_PIPER_MODEL`. The following example assumes the Qwen alias and loopback ports from the guide. The default binary is `target/release/realtime-desktop`. Pass `--binary` to test an unpacked release. Choose 20 to 60 turns in blocks of five.

```sh
export RT_CHAT_BASE_URL=http://127.0.0.1:8087/v1 RT_CHAT_MODEL=qwen
export RT_WORKER_BASE_URL=http://127.0.0.1:8088/v1 RT_WORKER_MODEL=qwen
python3 tests/continuous_voice.py --turns 20 --binary target/release/realtime-desktop
```

The harness rejects non-loopback endpoints and requires different foreground and worker ports in the default mode. It passes only the local model settings and a temporary home and task directory to the service. It launches `--launcher` without API or live flags, verifies preview and local recognition, and fails on any desktop action. It uses neither a physical microphone nor a playback device. The test sends no credentials and starts no paid providers.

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
