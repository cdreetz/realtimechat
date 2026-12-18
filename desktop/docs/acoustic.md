# Scoring paced speech recordings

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
