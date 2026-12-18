# Scoring paced speech recordings

## Short finals and false Stops

The [H200 comparison](correction-asr-h200.jsonl) tested Whisper small.en on 38 synthetic clips per voice with interim decodes enabled. All 38 archived recordings across both voices matched their expected PCM hashes. Each variant changed only final decodes up to three seconds (27 per voice). Longer spans reuse the baseline result. The medians below include all 38 cases per voice, including silence. They measure final decoding only. The GPU also served other tests during part of this 184.6-second run.

| Setting | Exact eSpeak | Exact Piper | Exact follow-ups | eSpeak median | Piper median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Packaged setting | 30/38 | 29/38 | 9/12 | 162.2 ms | 149.4 ms |
| Disable timestamps | 30/38 | 29/38 | 9/12 | 132.2 ms | 130.9 ms |
| Beam width 3 | 30/38 | 29/38 | 9/12 | 194.0 ms | 188.4 ms |
| Trim | 28/38 | 30/38 | 7/12 | 151.6 ms | 156.1 ms |

Disabling timestamps reduced the combined word edits from 21 to 20 with no change in simulated actions or final Stop classification. The experiment leaves the packaged setting unchanged. The [CPU comparison](correction-asr-cpu.jsonl) used four Whisper threads on a 14-vCPU host, with no interim decodes. It emulated the CUDA short-final context policy and took 12 min 52 s. Baseline medians were 2,152 and 2,154 ms. That earlier command matcher missed “actually puts it on the right” on eSpeak turn 17. The paired tests use simulated host acknowledgments and cannot measure spoken answer quality.

### First partial

The [H200 onset test](correction-onsets-h200.jsonl) examined only the first available interim transcript. Each synthetic voice had five Stop phrases at four offsets and 13 other inputs. A single early snapshot can miss a Stop that the next partial recognizes. The [CPU test](correction-onsets-cpu.jsonl) used two offsets per phrase.

| Context margin | Piper early Stops | Piper false Stops | eSpeak early Stops | eSpeak false Stops |
| --- | ---: | ---: | ---: | ---: |
| 136 | 12/20 | 3/13 | 6/20 | 0/13 |
| 192 | 13/20 | 3/13 | 6/20 | 0/13 |
| 1500 | 17/20 | 5/13 | 6/20 | 0/13 |

With 300 ms of leading silence, Piper’s “Never move the editor…” and “Never mind” both yielded “Never mind.” at all five settings. For eSpeak, three pairs had identical audio hashes at the first snapshot. Widening the context alone cannot resolve this ambiguity. The current client continues to stop immediately and requires explicit microphone restart.

Run from the desktop source tree on a provisioned host. Copy the two probe binaries to the equivalent paths on the GPU host if built separately.

```sh
python3 tests/asr_finals.py --cuda --build-only /tmp/rt-asr-finals
python3 tests/asr_onsets.py --cuda --build-only /tmp/rt-asr-onsets
python3 tests/asr_finals.py --cuda --probe /tmp/rt-asr-finals --model "$RT_WHISPER_MODEL" --voice espeak piper --require-match
python3 tests/asr_onsets.py --cuda --probe /tmp/rt-asr-onsets --model "$RT_WHISPER_MODEL" --voice piper espeak --pads 136 192 256 384 1500 --jitter
```

## H200 recognition context

The [paired CUDA sweep](remote-gpu-context.jsonl) ran Whisper small.en at five audio context settings on the same 48 synthetic clips. It used the Rust recognition code with the gateway’s prebuilt CUDA library, a fixed voice activity boundary and separate first and final decodes. Each voice had 19 complete recordings and five related prefixes. The offline test omits any interim text feedback to endpoint detection. A background service and compilation shared the host for parts of the run.

| Input | Context margin | Exact transcripts | Word edits / 225 | Median final decode |
| --- | ---: | ---: | ---: | ---: |
| eSpeak | 136 | 17/24 | 9 | 200 ms |
| eSpeak | 1,500 | 19/24 | 6 | 210 ms |
| Piper | 136 | 21/24 | 6 | 193 ms |
| Piper | 1,500 | 21/24 | 4 | 221 ms |

The wider setting reaches Whisper’s full 1,500-frame window. It improved the eSpeak follow-up transcripts from 2/6 to 4/6, and Piper from 4/6 to 5/6. It also worsened one Piper clip. Exact text does not measure whether a model answers a question correctly or respects a spoken correction. Run `python3 tests/asr_sweep.py --cuda --model /absolute/path/ggml-small.en.bin --voice espeak piper` on a prepared CUDA host with the offline Rust dependencies cached and the Piper environment configured.

## Questions and spoken corrections

`tests/heldout_voice.py` plays 21 synthetic turns at microphone speed in preview on a Linux model host. The test rejects exact normalized prompt overlaps with the checked command and conversation fixtures. These cases informed the parser changes below. They are now a regression set. The actions are ordered requests in preview. Only the separate [X11 checks](validation.md) demonstrate actual window changes.

| Input and parser | Initial answers | Follow-ups | Restarts | Unrelated speech stayed quiet | Corrected layouts | Median final to first PCM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [eSpeak, original](held-control.jsonl) | 6/6 | 1/6 | 2/2 | 2/2 | 3/5 | 340 ms |
| [eSpeak, first fix](held-current.jsonl) | 6/6 | 1/6 | 2/2 | 2/2 | 5/5 | 297 ms |
| [Piper, first fix](held-piper.jsonl) | 6/6 | 2/6 | 2/2 | 2/2 | 4/5 | 335 ms |
| [Piper, both fixes](held-final-piper.jsonl) | 6/6 | 5/6 | 2/2 | 2/2 | 5/5 | 150 ms |
| [eSpeak, both fixes](held-final-espeak.jsonl) | 6/6 | 0/6 | 2/2 | 2/2 | 5/5 | 370 ms |

Each row uses Whisper base.en, a separately hosted local Qwen3 1.7B model and Piper output. Each latency median covers 12 questions and follow-ups, including misses. The fixture digest matches within each voice. Model replies, host cache state and transcript timing vary between runs. No prompt contains the scoring key. The parser changes address provisional layouts only. A partial ending in punctuation and a fragment like “Ack” can still be the start of “actually”. A detached “And…” also proved unreliable. The parser waits for more evidence before committing that layout and keeps an independent launch eligible.

The lexical answer check requires the expected name and no competing name from its category. “The day after Friday is Saturday” fails even though the meaning is correct. Recognition also changed “What country is it in?” to “Blocked country, does it hint?” in the final Piper run. Five of six eSpeak follow-ups in the last run had transcription changes. These errors remain in the scores. An earlier [tiny.en attempt](held-tiny.jsonl) ended on turn 18 when “Snap” was heard as “Stop!”. The system honored Stop. The test did not resume microphone capture after that unexpected interruption.

Use the manual HTTP server setup in the [inference guide](inference.md). Supply the same local Whisper and Piper settings for both voices. The default report excludes answer prose. Only use the optional answer flag for these fixed, synthetic fixtures.

```sh
python3 tests/heldout_voice.py --check
python3 tests/heldout_voice.py --voice espeak --show-synthetic-answers
python3 tests/heldout_voice.py --voice piper --show-synthetic-answers
```

### Separate recognition errors from model responses

`python3 tests/context_probe.py --port 8087 --binary target/dist-v3/release/realtime-desktop` sends the reference text, recorded eSpeak transcripts and recorded Piper transcripts to three independent preview sessions. Use the isolated loopback foreground server with alias `qwen`. Each session creates its own answer history. The two interrupted partials stay uncommitted. The probe rejects any attempted action and retains the original grading rule.

In the [text replay](context-probe.jsonl) each condition got six initial answers right. The clean reference scored 3/6 on follow-ups. Each of the three misses named both the target and the previous answer, so the strict grader flagged it for review. The eSpeak transcripts scored 0/6. Three follow-ups that passed on clean input failed with eSpeak and had changed words. Piper scored 5/6. There were no desktop requests. The sessions shared a server and ran in a fixed order. Sampling and history can change how answers are phrased, so this replay cannot allocate each error to one cause.

### Offline decoder experiment

The [padding comparison](asr-sweep.jsonl) uses the same local decoder and voice activity code in a temporary Cargo build. It approximates pre-roll and excludes live feedback into endpointing. Each voice supplies 19 full utterances plus five related prefixes. Model indices 1 and 2 denote base.en and tiny.en. Each of the 48 clips ran with five right margins on both models. The experiment scores the first 600 ms and the final decode separately. It also projects the effect of changing only final segments up to 2.6 seconds.

With base.en and eSpeak, increasing the margin from 136 to 384 frames raised exact follow-up transcripts from 1/6 to 2/6. Median final decoding took 176 ms versus 93 ms. With Piper, exact follow-ups stayed at 3/6 and median decoding rose from 99 to 176 ms. With tiny.en, the widest margin avoided two false initial stops in the eSpeak set, including a related prefix. These are offline observations. The app keeps its short-input margin and existing selective retry rules.

The [separate small.en Q5_1 run](asr-small-sweep.jsonl) used the same two sets of phrases, with that single model at index 1. At the default 136-frame margin, it produced exact transcripts for 2/6 eSpeak and 4/6 Piper follow-ups. That adds one correct transcript per voice over base.en. Median final decoding took 402 and 379 ms respectively, about four times the base.en measurements. This tradeoff does not support switching the default recommendation on the tested CPU.

```sh
python3 tests/asr_sweep.py --voice espeak piper --model /models/base.en.bin /models/tiny.en.bin --rounds 1
python3 tests/asr_sweep.py --voice espeak piper --model /models/ggml-small.en-q5_1.bin --rounds 1
```

### Does a neutral transcription prompt help?

The offline comparison used separate base.en recognizers for the default settings and a neutral English style prompt. It decoded every eligible snapshot, replayed desktop decisions in memory and forced three additional empty or silent inputs through the decoder. Each voice ran on a separate Prime CPU host.

* [eSpeak](prompt-espeak.jsonl) had 15 word edits across 225 reference words without the prompt and 14 with it. Exact utterances stayed at 16/24 and exact follow-ups at 1/6. Median final decoding rose from 118 to 129 ms.
* [Piper](prompt-piper.jsonl) went from 11 word edits to nine, and from 18/24 to 19/24 exact utterances. Exact follow-ups stayed at 3/6. Median final decoding rose from 113 to 121 ms.

There were no new command or Stop triggers in this sample. Neither voice had better exact follow-up coverage, so the production decoder remains unprompted. To repeat the experiment, run `python3 tests/asr_conditioning.py --model /models/base.en.bin --voice espeak piper`. The harness uses a temporary offline Rust build, never invokes desktop tools and emits synthetic text. These decode times omit wall-clock scheduling.

### Would waiting on revised two-word fragments help?

The [scheduler replay](two-word-replay.jsonl) exercised the real Rust scheduler across 16 timer offsets. The test-only candidate waited for the estimated transcript interval plus 32 ms on revised two-word speech fragments before the first speculative request. At offset zero the eSpeak planner subset went from 34 to 27 requests and Piper from 33 to 32. Each gained one reused result. The three older conversation recordings showed no change in request counts at that offset. The deliberately short controls lost one reuse and delayed another. Dispatch timing of native actions was unchanged throughout. This simulation cannot establish effects on provider caches or first audio. The candidate remains test-only.

```sh
RT_TWO_WORD_TRACES="$PWD/docs/conversation-traces.jsonl:$PWD/docs/conversations-0.jsonl:$PWD/docs/conversations-18.jsonl:$PWD/docs/held-final-espeak.jsonl:$PWD/docs/held-final-piper.jsonl" \
  cargo test --locked --release -p rt-engine --lib recorded::two_word -- --nocapture --test-threads=1
```

## Scoring command profiles

Run from `desktop/` on the build host. Scoring uses the Python standard library and saved JSONL. It makes no provider, microphone or desktop calls.

```sh
python3 tests/score_voice.py --self-test
python3 tests/score_voice.py docs/acoustic-replay.jsonl
python3 tests/score_voice.py docs/acoustic-replay.jsonl --compare candidate.jsonl --json
```

The input is the paced preview recording produced by `tests/voice_profiles.py`. Concatenate one run per speaker and noise setting. Each profile header includes a voice, SNR, case count and PCM SHA-256 digest. The scorer checks counts and recomputes results from the individual trials. Old summary rows supply a count check only. A paired comparison requires matching speakers, noise settings, audio digests, ordered references and expected actions. Reuse the same synthesized audio cache across builds. The JSON output includes totals and latency distributions for each speaker, noise condition, and combination. Review rows include transcripts, so use non-sensitive speech.

## Recorded Base English baseline

The initial `acoustic-replay.jsonl` recording used three synthetic speakers in clean and 18 dB conditions. Prime replay scoring produced the following counts across 120 clips.

* Of 60 commands, 55 matched completely, one produced only the first of two actions, and four produced none. Five of the 72 requested actions were missing. There were no unexpected actions or order errors.
* All 54 negatives remained quiet and all six stop requests were recognized. Five stops occurred on a partial transcript.
* Of 115 single finals, 109 matched the reference words and six differed.
* The first action on the 55 complete commands arrived at p50 1,659 ms and p95 2,275 ms from clip start. Six commands produced an early request. Only five completed, with a lead over the final of p50 1,297 ms and p95 1,539 ms. With five samples the reported p95 is the largest observed value.

## Action coverage

The harness records a preview request when it first appears as running or awaiting approval. These measurements cannot verify an operating system change, completion time, or dictated payload. Compare the action identifiers in order, including repeated actions.

| Outcome | Meaning |
| --- | --- |
| Complete | Every requested action appears in order, with no extras and one usable final transcript. |
| Incomplete | At least one correct action appears in order, but one or more required actions are missing. |
| Miss | A requested command produced no action. |
| Additional | All expected actions appear in order with extra actions, including duplicates. |
| Incorrect | An action was substituted, reordered, or a mix of omissions and additions occurred. |
| False positive | Any action appeared on a negative or stop trial. |
| Quiet | A negative trial produced one usable final and no action or interrupt. |
| Stopped | A requested interruption produced an isolated stop phrase in the final, or as the last partial with no final, and produced no actions. |
| Stop miss or false stop | A requested interruption was missed, or an unrelated negative trial triggered an interruption. |
| Unconfirmed | The observed sequence otherwise matched a command or negative trial but lacked a single usable final. |

Action counts also compare expected and observed multiplicities. A substitution contributes both one missing and one unexpected action. Reordering alone contributes neither, but is still incorrect. Early requests are counted separately from early **complete** commands. Timings exclude incomplete and failed commands.

## Recognition and latency

The transcript totals are independent of the action outcomes. A single final is compared to the reference using case-insensitive word tokens. Different wording remains visible even if the actions match. Missing, empty, multi-final and partial-only interruptions are separate categories. A partial-only stop is inferred from the transcript because the fixture lacks an explicit microphone shutdown event. An early stop on a non-stop request is never credited.

Each timing shows the sample count and nearest-rank p50 and p95 in milliseconds. The clock starts as the client begins pacing the clip. It includes leading silence, speech duration and scheduling. Client timestamps are rounded to milliseconds, so a zero interval can simply mean two events arrived in the same millisecond.

| Timing | Definition |
| --- | --- |
| `first_words` | First partial containing a word token, falling back to the final. Empty first updates are ignored. |
| `first_action` | First action request observed by the preview client. |
| `final` | Receipt of the single final transcript. |
| `words_to_action` | First action time minus first words time. |
| `early_lead` | Final time minus first action time on commands with early requests. |
| `after_final` | First action time minus final time on commands without early requests. |

Missing timestamps contribute no sample to the affected timing. A paired report compares commands completed in both runs and shows changed outcomes separately. The early and after-final subsets can change between builds as actions move across the endpoint. The amount of overlap does not predict live host latency. These recordings cover synthetic speakers and controlled noise only.

## Paired model comparison

Whisper small.en Q5_1 completed 56 of 60 commands on the same 120 PCM inputs. It missed four. It recovered one incomplete sequence and one missed request, and lost one request that base.en recognized. Both models handled all 54 negatives and all six stops without extra actions. Among the 54 commands both completed, first action arrived at a median of 2,156 ms with small.en versus 1,670 ms with base.en. First words arrived at 805 ms versus 639 ms. Base English offers the better measured responsiveness on the test CPU. These measurements include real-time playback and the recognizer's endpoint wait.

The [candidate run](acoustic-small.jsonl) used `ggml-small.en-q5_1.bin` with SHA-256 `bfdff4894dcb76bbf647d56263ea2a96645423f1669176f4844a1bf8e478ad30`. Both models ran against the same updated Rust release executable. The [repeat Base run](acoustic-final.jsonl) used `ggml-base.en.bin` with SHA-256 `a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002`. All 120 action outcomes matched the original baseline. The paired timing comparison uses this repeat. Synthetic voices and one CPU configuration limit generalization.

```sh
python3 tests/score_voice.py docs/acoustic-final.jsonl --compare docs/acoustic-small.jsonl
```
