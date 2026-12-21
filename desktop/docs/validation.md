# Desktop validation

## Build 53 on macOS

**The compact bar passed all three recorded voice runs on December 21, 2026.** The Mac was locked. These runs used the real WebKit audio pipeline and private H200 models with simulated desktop actions. No user microphone input, audible speaker output, personal screenshots, real Gmail searches or live window placement were tested on this build.

The [measurement file](build53-mac.json) records the archive digest, acceptance results, per-run timings and test scope. The Apple silicon ZIP at `f245b88` passed direct and Launch Services preview checks. The installer at `89bb641` passed its offline preflight from the user's Applications folder. The installed controller passed signature, launch probe, compact preview, ordered receipts, Stop, suspension and restart checks. The starter verified a running Build 22 for its confirmation dialog without quitting it. Launch Services reported that this installed copy needs Accessibility for window control and Screen Recording for vision. It is signed ad hoc and has no notarization.

| Measurement | Result | Where it ran |
| --- | --- | --- |
| First partial transcript | 771 ms median | Mac voice bar → H200, three replays of “Open Calculator and move it left and explain gravity” |
| Preview open / placement | 1,736 / 2,813 ms median | Same replays, measured from input start |
| Placement lead over final transcript | 1,826 ms median | Per-replay differences |
| First scheduled reply audio | 584 ms median after final transcript | Silent WebKit sink, 5,219 ms median from input start |
| Spoken interruption | 12/12, 765 ms median to recognition | Six synthesized recordings twice through private ASR and helper |
| Chrome pair | 1,318 ms before last audible sample | One recorded compound command, packaged helper in Preview |
| Chrome and weather | Chrome started 5,181 ms before input ended. Forecast audio arrived 445 ms after final transcript. | One Preview run, simulated Chrome and mail, live National Weather Service |
| Reviewed screenshot question | 619 and 388 ms | Separate Mac test executable, synthetic cards and private vision. Two simulated presses succeeded and four missing targets were rejected |
| Stop to audio clear | Native 0.148 ms, panel 0.054 ms medians | Linux CPU fixture, 250 each, zero stale actions. Excludes speech recognition and device playback |

One cold server took 100.7 seconds from allocation request to authenticated connection, including a harness retry. The mixed weather case took 1.47 seconds from the last input frame to first reply audio. About 0.32 seconds went to detecting the end of speech and 0.70 seconds to finishing the transcript. These are single observations.

The Prime Linux suite passed in 4m25s after rebuilding a stale cached executable that contained the old UI. Rust reported 955 passing executions and 20 ignored across overlapping debug, release and gateway configurations. All 23 Web Audio tests and the browser flows passed. The final packaging suite passed 217/217 on Linux and 214 with three platform skips on macOS.

![Native listening state](voice53/hud-listen.png)

The [debug view example](voice53/design53-activeLive.png) uses synthetic data for layout testing. Its displayed numbers are fixtures.

## Build 51 on macOS

**All three replays of the previously failing Chrome request issued one early simulated pair and answered the question.** Two still missed the strict transcript-growth check. This is a development preview. [Measurements and checks](build51-mac.json) · [Setup instructions](../packaging/macos/README.md#choose-a-verified-development-build).

### Which copy has access?

The selected voice app remained Build 43. On macOS 27.2.1 the fresh Finder probes reported window access for Build 22 and its helper. Builds 43 and 51 still needed permission. Both older running copies passed the read-only recovery check. No app was asked to quit. Screen Recording is a separate permission for visual requests.

[Show Selected Voice App.command](../Show%20Selected%20Voice%20App.command) highlights the selected copy in Finder. Build 51 adds a floating panel with a draggable app icon, a Finder button and a check of the running copy. The offscreen AppKit tests covered the guide. Granting access by dragging into the real Settings pane remains unverified.

The Apple Silicon ZIP from `b8ffcbd` passed the signature, deployment, dependency notices, bridge, Launch Services, WebKit preview and restart checks. The build took 47.66 seconds with two Cargo jobs. An isolated selection test switched 43 → 51 → 51 → 43 and rejected a substituted ZIP. The app is ad hoc signed. Developer ID signing, notarization, microphone capture, speaker playback, real screen review and live control in the Finder-launched Build 51 remain unverified.

### Mac helper with the private Prime H200

A fresh H200 took 88.3 seconds from request through authentication. It ran Whisper small.en, Qwen3-1.7B and Piper, with Qwen3-VL-4B available for reviewed images. The [unfiltered test](../tests/early_chrome_voice.py) used the signed helper in Preview. Times start with the first paced synthetic frame. The action in these trials was a simulated request for two new Chrome windows side by side.

| Recording | First action | Lead over last audible frame | Final transcript | First answer text | Strict growth |
| --- | ---: | ---: | ---: | ---: | --- |
| Single take + 40 ms, trial 1 | 4,494 ms | 1,308 ms | 6,510 ms | 6,700 ms | Failed |
| Single take + 40 ms, trial 2 | 4,518 ms | 1,285 ms | 6,530 ms | 6,691 ms | Failed |
| Single take + 40 ms, trial 3 | 4,503 ms | 1,300 ms | 6,534 ms | 6,692 ms | Passed |
| Two clauses | 4,422 ms | 1,339 ms | 6,421 ms | 6,581 ms | Passed |

A short, unstable launch phrase now holds back speculative conversation. The single-take fixture previously caused an unexpected planner request. That refusal did not recur in these three trials. On the first two, the recognized action was stable but the question diverged from the expected prefix after the twelfth word at dispatch. Both trials count as strict failures. A separate two-clause replay stopped after the simulated action, cleared audio in 0.42 ms and stayed quiet for another 2.69 seconds of input.

The [signed panel preview](../tests/mac_voice_preview.py) forwarded all 18 partial transcripts. The first arrived at 764 ms. Calculator launch and placement were simulated at 1,749 and 2,800 ms. Final recognition arrived at 4,680 ms, answer text at 4,868 ms and audio at 5,264 ms. Stop took 2 ms and the typed follow-up took 4 ms.

### Spoken Stop, tasks and reviewed images

- The [Stop probe](../tests/remote_stop.py) ran five pinned eSpeak NG clips and one Piper clip twice each through the packaged helper. All 12 partials matched the requested phrase, muted the session, cleared audio and returned to idle. From first audio frame to clear, the median was 762 ms and the range was 742–1,161 ms. Recognition to mute took a median 0.02 ms. This excludes 250 ms of preparation and any physical speaker drain.
- In the [combined request](../tests/mac_mail_voice.py), the Mac preview simulated Chrome 5.24 seconds before input ended. It proposed a Gmail search without opening mail. A real three-city forecast returned text 93 ms after final recognition and audio 441 ms after it. End-of-speech processing was slower than the lookup. From the first frame of padding, the gateway took 300 ms to commit, another 707 ms to finish recognition, and the first reply audio reached the Mac after 1.45 seconds.
- The [server task](../tests/remote_tasks_preview.py) survived helper exit. Submission to acknowledgment took 80 ms, acknowledgment to completion 973 ms and reattachment 323 ms. The temporary task was removed.
- Two [synthetic vision checks](../tests/mac_visual_button.py) used the separate Mac vision test binary from `37ea4ae`. The vision test source was unchanged. Reviewed image answers took 621 and 406 ms. Each run simulated one approved press and rejected two unusable targets. No personal display was captured and no desktop button was pressed. Both Prime machines were released.

### Recognition timing on a single H200

The [optional schedule](../crates/local-asr/README.md) uses estimated speech onset to shift the fourth and later recognition passes by up to 80 ms. [Paced comparison](../tests/asr_onset_compare.py) used two Chrome recordings, Calculator and “Stop now.” Each had 0, 40 or 80 ms of added lead-in, clean or with seeded low-level noise. Each condition ran twice in opposite orders. The same synthetic voices repeat throughout. No microphone, desktop or planner was involved in this phase.

| ASR socket measurement | Current schedule | Experimental schedule |
| --- | ---: | ---: |
| Correct final transcript | 48/48 | 48/48 |
| Two growing literal Chrome prefixes before speech ended, clean | 7/12 | 12/12 |
| Same check with noise | 10/12 | 12/12 |
| Median full “Stop now” partial from input start | 665.23 ms | 665.14 ms |
| Median commit to final across all recordings | 245.76 ms | 244.44 ms |

The first three cuts matched at 600, 800 and 1,000 ms in every trial. The fourth cut moved in 32 of the 48 pairs. Where both schedules yielded growth, the median paired change in lead time was −0.66 ms across 17 pairs. Two stale decodes occurred on each side. The final commit superseded 32 and 34 in-flight decodes respectively. No final audio was lost. The full-phrase metric does not measure cancellation. A shorter “Stop” can halt the controller earlier.

[Controller replay](../tests/asr_onset_preview.py) then used the actual Rust helper in Linux Preview, its own voice detector and the two isolated recognition servers. Each of the six clean conditions per schedule required an early simulated pair with a growing question at dispatch, then Stop, idle and silence through the rest of the clip. The raw recognition check can count a later recovery from a revision. The controller check measures the evidence at the instant it takes action.

Every preview trial produced one simulated pair. The current schedule dispatched before the final transcript in five of six trials and passed the stricter test in two. The experiment dispatched early in six of six and passed five. Four misses involved early actions without confirmed growth at dispatch. One current-schedule action arrived after final recognition. The harness failed these five cases before sending Stop. All seven that reached Stop passed, remaining quiet for at least 2.13 seconds.

**Keep the change experimental.** The median paired difference across all six matched requests was 167 ms later with the new schedule. It brought one late command forward by 1.59 seconds but delayed two others by more than half a second. These replays use the same synthetic speaker and fixed vocabulary. They establish neither live microphone accuracy nor a latency win.

### Linux verification and changes after packaging

The second full [Linux verification run](../tests/verify.sh) finished in 267 seconds. It passed 487 Rust release tests, 13 additional gateway timing tests and 23 Node tests. Across the release and timing runs, 11 tests were ignored. The final separate launcher checks passed 148 tests and the comparison tool passed eight offline checks. The static Linux preview helper was built separately for the GPU host.

The Linux interruption test found no stale actions in 500 cases. Median time to clear audio was 0.159 ms for the native Stop endpoint and 0.065 ms for the panel command, 250 trials each. A separate voice interruption took 40.5 ms. These timings exclude audio hardware. With a delayed launch fixture, the first reply took 42.71 ms while the action receipt took 506.01 ms.

A subsequent source change (`ec7840b`) reports both confirmed activation and failed movement in Launch only. Its 14 placement tests passed, including failed, revised and preview requests. This change is **not in the Build 51 ZIP**.

## Build 50 on macOS

**Two new Chrome windows reached opposite sides of the screen 867 ms before the last audible input frame.** The app handled both windows in one operation. An independent observer checked their identities and positions twice, closed only the two untouched blank test windows, and verified the original windows and foreground app. This was one guarded run on an idle Apple Silicon Mac. [Measurements and hashes](build50-mac.json) · [Window access setup](../packaging/macos/README.md#choose-a-verified-development-build)

### What the Mac test exercised

The input was a 5.8-second Piper recording of “Open two new Chrome windows side by side and explain how gravity works on planet Earth.” It had 100 ms of inserted silence between separately rendered clauses. The packaged helper ran in a context with window access. A test relay verified the recording, let four genuine partial transcripts through, held back 19 and allowed only the independent question to reach the planner. The test used neither a physical microphone nor speakers.

| Event | Time from first input frame |
| --- | ---: |
| Pair dispatched | 4,324 ms |
| Both windows placed | 4,895 ms |
| Last audible input frame sent | 5,762 ms |
| Final transcript | 6,418 ms |
| First answer text | 6,577 ms |
| First nonsilent audio received | 6,870 ms |

The signed WebKit preview separately recognized the Calculator request, simulated launch and placement, streamed a reply, interrupted playback and handled a typed follow-up. Its first transcript arrived at 780 ms. The Finder permission check still required window access for Build 50 and for the selected Build 43. Build 22 had access. An isolated selector test accepted 43 → 50 → 50 → 43 and rejected a mismatched ZIP. The selection on the Mac stayed at 43.

### How repeatable was early dispatch?

The [unfiltered preview](../tests/early_chrome_voice.py) passed every partial through and simulated all desktop writes. On the two-clause recording Build 49 waited for the final transcript and dispatched at 6,429 ms. Three Build 50 runs passed, with median dispatch at 4,304 ms. Median time from final transcript to answer text was 156 ms and to the first nonsilent audio packet was 457 ms. In a separate interruption trial the client received clear-audio 0.24 ms after Stop. Feeding the remaining recording and silence produced no late action, reply or final transcript over 2,540 ms.

The preview check requires two adjacent, growing literal prefixes of the known recording. The app itself requires an unchanged action and a growing independent question. Unstable question words can therefore fail the check even if the requested action was correct.

| Recording | Added lead-in | Result on Build 50 |
| --- | ---: | --- |
| Two clauses | 40 ms | A repeated phrase and later revisions occurred. One pair ran at the final transcript. |
| Two clauses | 80 ms | One early pair. The question diverged from the expected prefix. |
| Single take | 0 ms | Both trials ran one early pair and answered the question. Both failed the literal prefix check. A separate guarded preview refused the unstable partial before dispatch. |
| Single take | 40 ms | The test stopped at an unexpected planner request. The rest of the turn is unknown. |
| Single take | 80 ms | One early pair. The literal prefix check failed. |

On a disposable Linux host with the pinned Piper model, export with `python3 -IB tests/early_chrome_voice.py --pair --clause-pause --write-clip /tmp/pair.pcm`. Omit `--clause-pause` for the single take. Use a fresh output path and `--lead-in-ms 40` or `--lead-in-ms 80` for the variations. All four shifted hashes reproduced. The [Mac observer test](../tests/mac_chrome_voice.py) accepts only the unshifted, two-clause digest for the pair. Its live mode can leave blank windows open if the user intervenes or verification fails.

### Inference, interruption and outstanding checks

- A fresh private Prime H200 authenticated about 79 seconds after the request. Weights were ready after 33.22 seconds of setup and the concurrent CUDA voice setup took 43.95 seconds. The service used Whisper small.en, Qwen3-1.7B Q8_0, Piper LJSpeech medium and Qwen3-VL-4B-Instruct Q4_K_M.
- In the Chrome, Gmail and Texas preview, simulated Chrome activation preceded the final transcript by 6.24 seconds. The live forecast returned text 103 ms and audio 522 ms after the final. No Gmail account or message was opened. One background job continued after client exit, completed 946 ms after acknowledgment and reattached in 313 ms.
- Two synthetic vision checks answered a reviewed card in 543 and 534 ms. Each check simulated one approved button press and rejected both missing targets. These tests used the app test binary at `37ea4ae`. The Build 50 ZIP was compiled at `2a7988e` and predates the empty-window speech correction.
- All eight [instrumented CUDA trials](../tests/asr_cancel_compare.py) returned the correct final words. During a deliberate input burst, the first stale decode fell from 109.5 to 45.0 ms and from 111.6 to 46.1 ms. The paced runs had no comparable stale cuts. Final transcript latency changed by less than 4 ms at the median in each condition. No general speedup was established.
- The final Prime Linux suite took 261.462 seconds. It passed 480 release Rust tests, 13 additional gateway timing tests and 23 Node tests. Across 500 interruptions the test observed no stale action. Median Stop to clear-audio was 0.146 ms from native input and 0.061 ms from the panel. Speech interruption took 40.7 ms. In a deliberately delayed launch the independent reply started at 37.68 ms and the receipt arrived at 503.15 ms. Separate reruns passed 141 launcher checks and 18 Chrome preview checks.

The app remains an ad hoc development build. A single Finder session combining hardware speech, reviewed screen capture and window control remains unverified. Developer ID signing and notarization are outstanding. The last direct OpenAI credential check returned HTTP 401. This run used private inference.

## Build 49 on macOS

**A real Calculator window moved left 1,835 ms before the transcript was final.** A typed “Move it to the top right.” moved the same window. A separate observer checked the window identity, focus and geometry, then verified restoration to its starting position and focus. This was one successful run with recorded speech on Apple Silicon. [Run data and hashes](build49-mac.json) · [Mac setup](../packaging/macos/README.md#choose-a-verified-development-build)

### Three different Mac checks

| Path | What happened | Limit |
| --- | --- | --- |
| Finder-launched Build 49, keyboard | Cancel left Preview active. After applying Launch only, Chrome came forward in 114 ms, Calculator took focus in 52 ms and a repeat found it already in front in 5 ms. Listing visible apps took 4 ms. | The app correctly declined movement in Launch only. Its window permission was missing. This query read app names and focus only. |
| [Guarded WebKit controller](../tests/mac_calculator_panel.py), signed helper | A fixed clip requested Calculator, left placement and a gravity explanation. The existing focused window was verified at 1,591 ms, moved at 2,847 ms and transcription finished at 4,682 ms. Text arrived at 4,873 ms and nonsilent audio was scheduled at 5,319 ms. | The controller used a separate launch context with window access. The relay withheld four partials outside the allowed phrases. Hardware audio was disabled. |
| [Signed app preview](../tests/mac_voice_preview.py), three trials | Median first transcript 779 ms, simulated launch 1,745 ms, simulated placement 2,799 ms and final transcript 4,651 ms. Median time from final to text was 161 ms and to scheduled audio 558 ms. | All partials passed through. Desktop changes were simulated. The three trials interrupted playback and passed the follow-up and Stop checks. |

The first real-window probe found Calculator running with no accessible window. A background open left the window count at zero. The signed helper's foreground check reopened Calculator and found supported controls without pressing a button. Returning focus after this setup step was unconfirmed. The second probe found one focused window. The movement trial began and ended with Calculator focused. Its left and top-right readbacks took 17.19 and 17.51 ms, respectively.

The fresh Finder checks found working window access for Build 22. Builds 43 and 49 still required access. The selection remained on 43. In an isolated directory the selector accepted 43 → 49 → 49 → 43 and rejected a mismatched ZIP. Use the [comparison command](../packaging/macos/README.md#choose-a-verified-development-build) before changing any grants.

### Private inference and simultaneous work

The two fresh H200s authenticated about 80 seconds after each request. Each ran Whisper small.en, Qwen3-1.7B Q8_0, Piper LJSpeech medium and Qwen3-VL-4B-Instruct Q4_K_M. Two earlier whole-file download attempts were stopped after transfers slowed. The [new downloader](../packaging/prime/transfer.py) uses up to eight 16 MiB ranges at once. Full-file SHA-256 verification still precedes publication. Network conditions varied between runs.

| Fresh server | Downloads | Remaining verification | All weights ready | Concurrent CUDA voice setup |
| --- | ---: | ---: | ---: | ---: |
| Panel, background work and vision | 36.22 s | 1.92 s | 38.19 s | 41.90 s |
| Calculator movement | 31.70 s | 1.93 s | 33.68 s | 41.90 s |

- **Vision** — The [Mac Rust check](../tests/mac_visual_button.py) with compiled images read the card in 3/3 trials. Median share to answer was 444 ms. It located the requested button in 3/3 trials in a median 577 ms. Six absent targets yielded no usable point. Each review sequence produced one simulated press. This left the actual screen untouched.
- **Mail and weather** — With a 9.32-second recording, the simulated Chrome action began 5,218 ms before the last input frame. A real forecast covered three cities and six periods. Text arrived 95 ms after the final transcript and audio 443 ms after it. The mail step was simulated and the inbox stayed closed.
- **Background task** — The submitting helper exited after acknowledgement. The server finished the job while detached. A new helper verified the answer and removed the test item. This one run took 159 ms to acknowledge, 879 ms to observe completion including polling and 312 ms to reattach. The gateway and its storage must survive.

### Release evidence

The Prime Linux suite took 305.099 seconds with 472 Rust release passes, 11 separate gateway timing passes, 23 Node passes and 16 GTK trials. In the delayed launch trial the first reply arrived in 38.61 ms and the action receipt in 496.61 ms. Across 500 interruptions no stale action was observed. Median Stop to clear-audio event was 0.145 ms for native input and 0.060 ms for panel input. Speech interruption took 41.1 ms. These are software event times. Separate checks passed 138 launcher tests, 6 offline transfer tests and 9 bootstrap tests.

The Mac ZIP passed ad hoc signing and preview acceptance. An OpenAI key check in Build 43 returned HTTP 401. The private GPU runs used their own authenticated service. Developer ID signing, notarization and a Finder session with window control, hardware audio and reviewed screen capture remain open.

## Build 48 on macOS

**Private voice preview passed three times on Apple Silicon.** The signed development app received recorded audio through its WebKit panel. A Prime H200 ran Whisper small.en, Qwen3-1.7B Q8_0 and Piper. The app simulated Calculator actions, answered the gravity question, interrupted playback, handled a typed follow-up and passed Stop. The preview blocked hardware audio and desktop writes. [Run data, checks and hashes](build48-startup.json) · [Mac setup](../packaging/macos/README.md#choose-a-verified-development-build)

### Voice and concurrent work

The [panel test](../tests/mac_voice_preview.py) used the signed Launch Services bridge. The clip asked to open Calculator, move it left and explain gravity. Each trial forwarded all partial transcripts and made one planner request. Times below are medians from the first synthetic microphone frame.

| Observation | Time |
| --- | ---: |
| First partial transcript in panel | 781 ms |
| Simulated Calculator launch | 1,745 ms |
| Simulated left placement | 2,797 ms |
| Final transcript | 4,654 ms |
| First answer text | 4,821 ms |
| First nonsilent audio scheduled | 5,231 ms |

Measured within each run, placement preceded the final transcript by a median 1,853 ms. First text followed it by 157 ms and scheduled audio by 567 ms. From their own starts, the typed follow-up took 3 ms and Stop took 1 ms. The recording is available locally as `dist/voice-regressions/calculator-22f30b8f.pcm`. The [recording recipe](../tests/placement_voice.py) uses 24 kHz mono signed 16-bit little-endian PCM.

A separate helper preview ran the 9.32-second Chrome, mail and weather request. The simulated Chrome action began 5,236 ms before the last input frame. The forecast used three cities and six periods. Text and audio arrived 97 and 443 ms after the final transcript. No inbox opened. See [the earlier guarded Chrome activation](#chrome-mail-and-weather-on-macos) for a real app action.

The [background task test](../tests/remote_tasks_preview.py) terminated the submitting helper immediately after acceptance. In all three trials the gateway showed the task still running, then completed it offline. A fresh helper received the full matching answer and removed the test item. Median acknowledgement took 77 ms. Observed completion took another 860 ms including polling. Reattachment took 312 ms. This requires the same server and its storage to survive.

### Startup and release checks

One new private sandbox authenticated 105.15 seconds after the request. The previous run took 126.83 seconds. Placement and network conditions vary. With hashing overlapping downloads, five of six checks completed before the transfer process exited. The transfers took 62.76 seconds and the remaining verification took 1.92 seconds. All model files were ready in 64.72 seconds. Voice CUDA setup ran concurrently and took 41.83 seconds.

The Prime Linux suite finished in 301.016 seconds with 470 release Rust passes, 11 separate gateway timing passes and 23 Node passes. No stale model or approval action was observed over 500 interruptions. Median Stop to clear-audio event took 0.148 ms for native input and 0.062 ms for panel input. Speech interruption took 40.9 ms. These measure software events. A separate final run passed 132 launcher, setup, selection, connection and provisioning tests.

The Mac package passed local signing, launch, restart, streamed preview and helper checks. An isolated selector accepted 43 → 48 → 48 → 43 and rejected a mismatched ZIP. The actual selection stayed at 43. The recovery script identified two existing copies in read-only mode. Disposable processes exercised exit notification. The user-facing quit dialog was not accepted. Later source changes to the window access instructions passed native Swift tests and are outside the Build 48 ZIP.

The Finder-launched Build 48 probe lacked window access. A complete installed session with real microphone, speakers, window control and reviewed screen capture still needs verification. The package is ad hoc signed. Developer ID signing and notarization remain open. These runs used the private server. The earlier OpenAI shell credential failure remains unresolved.

## Chrome, mail and weather on macOS

**The Mac brought an existing Chrome window forward while the 9.32-second recording was still streaming into the helper.** The recording asked to open Chrome, find the last email from Jeff and check the Texas weekend weather. The agent requested permission to open a Gmail search and delivered the forecast while that decision was pending. The test declined the search after the reply audio arrived. No mailbox opened. [Timings, package checks and fixture digest](build46-mail-weather.json)

The signed development helper ran on an Apple Silicon Mac. Whisper small.en recognized the audio on a private Prime H200. Local Rust code matched the request, checked speech progress and started the Mac action. The desktop fetched National Weather Service forecasts for Dallas, Austin and Houston. Piper on the H200 synthesized the answer. The test checked the returned speech bytes and the panel reply. No microphone, speaker, screenshot, conversation model or background task was used.

### What changed between builds

- **44** finished the forecast in both previews. Both missed the early launch. Whisper briefly supplied an extra mail noun and a pronoun. The controller disabled early activation even after the correct words returned.
- **45** discarded those guesses and required two fresh, growing updates. The three unfiltered previews all started Chrome early. Median dispatch came 5,232 ms before the last input frame. A separate guarded run received the real Chrome receipt 5,315 ms before that frame. The observer then confirmed the original windows and restored the prior focus. The live guard withheld seven partial transcripts.
- **46** keeps malformed mail requests private across later transcript revisions, including changes to a background task. A sender name cannot provide evidence to launch Chrome. The window control dialog also shows the full app path. The new test checks the desktop again before forwarding a transcript that could trigger activation. All three unfiltered previews passed. Median dispatch came 5,227 ms before the last input frame.

The preview uses real recognition, forecast and speech synthesis with simulated desktop actions. It forwards every partial. A guarded Mac run permits only exact prefixes of the pinned recording and a matching final transcript. The different timing of those updates can affect activation. The observer requires existing Chrome windows, checks their identities and positions and verifies the foreground app. The clock starts at the first paced frame. `observer_received_ms` is the Chrome receipt time and `chrome_done_ms` includes focus restoration. The final transcript comes after the last audio frame. Repeated tests of this one recording do not establish general speech accuracy.

### Build 46 on a real Mac

The guarded run withheld eight partial transcripts and made no planner calls. The action receipt arrived 204 ms after dispatch and 5,403 ms before the last recorded frame. By 4,051 ms from the start the observer had verified the existing windows and restored focus. Mail approval appeared 1.09 ms after the final transcript and stayed pending throughout synthesis. The first forecast text arrived 117 ms after the final and the first nonsilent audio arrived after 451 ms. The test verified 11.41 seconds of streamed audio, declined the review, stopped the mic stream and received a fresh heartbeat.

| Interval from the guarded run | Elapsed |
| --- | ---: |
| Last input frame to speech commit | 319 ms |
| Commit to final transcript at the relay | 707 ms |
| Final transcript at the panel to first audio | 451 ms |
| Last input frame to first audio | 1,478 ms |
| Stop to clear audio | 0.29 ms |

The 707 ms interval includes network transport, queueing and the final recognition pass. This is the largest measured part of the delay after speech. On a separate typed test, all six forecast periods arrived in 93.22 ms, then 0.21 ms from cache. That test omitted the explicit launch and declined the Gmail review.

### Reproducing the speech check

Use the verified development archive, a private Prime speech sandbox and the matching, owner-only PCM fixture. The [test driver](../tests/mac_mail_voice.py) rejects other recordings. Run this from `desktop` with Python 3.12 and websockets 15.

```sh
python3 -IB tests/mac_mail_voice.py dist/RealtimeDesktop-46-macOS.zip \
  --sha256 96cbbe765c529c65ef89b1f9a05273ceca0f1921deea5df4be366502053eaf8c \
  --sandbox "$SANDBOX_ID" --clip dist/voice-regressions/mail-9ddb6ff8.pcm \
  --live-weather --preview
```

The optional `--allow-chrome` mode replaces `--preview`. It can take focus on a real Mac. Use it only after a successful preview and [observer preflight](../tests/mac_chrome_layout.py) on an idle, unlocked test desktop with Chrome already visible. The test never approves a search. The panel may display a sender. The test saves timing and counts without the transcript or audio.

### Remaining Mac checks

These are ad hoc development builds. The package audits passed streamed preview, restart and direct helper checks. The Finder apps lacked independent window access. A helper run cannot validate the installed app’s grant. The setup selector switched between 43 and 46 and rejected a mismatched archive in an isolated folder. The existing voice selection stayed at 43. Screen capture, the interactive microphone and speaker path, Developer ID signing and notarization remain unverified here. The shell OpenAI credential returned HTTP 401 on model discovery. No key saved inside the app was tested.

### Regression checks on Prime

The Linux suite recorded 470 release-profile Rust passes and 11 additional timing passes including repeats. The 16 desktop layout trials used X11. A separate interruption test found zero stale actions or approvals across 250 native and 250 panel interruptions. Median time to clear audio was 0.128 ms for native Stop and 0.050 ms for panel Stop. A voice interruption cleared audio in 40.7 ms. These are local event timings on the Linux test host.

## Build 43 on macOS

**The Mac moved the same real Chrome window 434 ms after “Move it right” ended.** The movement receipt reached the panel 151 ms before the final transcript. This was one guarded trial with fixed recordings and a signed development helper. The [measurement record](build43-chrome-endpoint.json) includes the Mac package checks, speech timing, relay counters and comparisons.

The first recording requested a new Chrome window on the left and an explanation of gravity. The window reached the left side 1,097 ms before the last audible input frame. The conversational reply started 159 ms after the final transcript. Nonsilent reply audio reached the client after 550 ms. The second recording began once the client received all the first reply audio. The test did not play it through speakers or simulate real-time playback.

The test relay checked the two recordings, the first command and three matching follow-up updates. The observer rechecked the original Chrome window before the third match was released. The client waited through the normal 420 ms speech detector pause. From the last audible frame, the speech commit took 380 ms and the verified move took another 54 ms. The detector and the recording's amplitude threshold mark the end of speech differently. The observer checked both placements, closed only the new blank window and verified the original windows and focus. Both audio digests, Stop and a heartbeat passed.

### Comparing the same two recordings

Six unfiltered previews ran against one private H200. All six passed. Each used one recognition socket, one planner call and two audio responses. Timings are medians of three trials per build.

| Interval | Build 42 | Build 43 |
| --- | ---: | ---: |
| Last audible follow-up frame to commit | 380.59 ms | 380.07 ms |
| Commit observed at relay to action start at panel | 200.58 ms | 0.12 ms |
| Last audible follow-up frame to simulated receipt | 581.65 ms | 380.26 ms |
| Stop to clear audio | 0.49 ms | 0.43 ms |

The preview difference was 201.39 ms. The commit and panel events travel on separate sockets. The submillisecond interval is observed arrival order. It does not measure GPU execution. One additional guarded Build 43 preview passed with the follow-up updates withheld and waited for the final. Another passed with early updates allowed. The real Mac test and the earlier Build 42 Mac test used different observer timing. Use the unfiltered previews for the comparison. Neither the recordings nor the controlled Mac run establish an error rate for natural speech.

For the unfiltered [preview driver](../tests/chrome_conversation.py) pass `--expect-early-followup` with Build 43 only. For the [guarded Mac driver](../tests/mac_chrome_voice.py), use `--early-test --spoken-followup PATH --endpoint-test --preview` first. The separate live option requires an idle test Mac and can leave a new window open if observation fails. Without `--endpoint-test` the relay still requires the exact final before a follow-up. The new opening trace records structural differences without saving the spoken words. The earlier missed growth check did not recur. Its precise cause remains unknown.

### Launcher and automated checks

The arm64 build took 44.46 seconds at two jobs with peak resident memory of 963,297,280 bytes and zero swaps. Preview, restart, local signing and launch bridge checks passed. The [tested-build shortcut](../packaging/macos/README.md#choose-a-verified-development-build) selected Build 43. An isolated checkout accepted 28 → 42 → 43 → 43 → 28, rejected a Build 42 app in the Build 43 folder and retained the prior selection on failure. The Finder-launched Build 43 still needed window and screen access at the time of testing. The separate helper test used no microphone, screenshots or personal content. The app is ad hoc signed and has no notarization.

Prime Linux verification finished in 323 seconds with 458 Rust release tests, 11 timing checks and 23 panel audio tests. None of the 500 interruptions produced stale model or approval actions. Median Stop to clear audio was 0.058 ms from the panel and 0.137 ms through the native route. A separate Mac packaging test rerun on Linux passed 145 checks, including updated setup tests. The counts overlap. The private H200 passed its first authenticated check 126 seconds after being requested. Both Prime sandboxes were released.

## Two spoken requests on real Chrome

**Build 42 created a new window on the left and moved that same window right after hearing a second recording.** One guarded Mac trial passed. The [record](build42-spoken-followup.json) also includes a restricted rehearsal, three unfiltered previews and their failure details. This used the same signed helper as the [earlier trials](#build-42-on-macos).

The first recording asked for a new Chrome window on the left and an explanation of gravity. Placement completed 1,117 ms before the last audible input frame. The planner received just the explanation request after the final transcript. First text took 160 ms from that transcript and the first nonsilent reply audio took 546 ms.

Once all first-reply audio reached the client, a second recording said “Move it right.” The same recognition connection stayed open. No second chat call was made. From the last audible input frame to the movement receipt took 694 ms.

| Follow-up interval | Elapsed time |
| --- | ---: |
| Last audible input frame to sending the speech commit | 380 ms |
| Commit to the client receiving the final, including the window recheck | 251 ms |
| Final transcript to verified movement receipt | 64 ms |

Individual intervals are rounded. The observer independently checked both placements, rechecked the original window identity and focus before the second action, closed only the verified new blank and confirmed the original windows and focus. Both replies reached the client with matching audio digests. Stop and a subsequent heartbeat passed.

The [test relay](../tests/two_turn_relay.py) allowed only the two fixed recordings, forwarded three matching opening updates and withheld 21 other interim transcripts, including every follow-up partial. It required the exact second final and a native check before allowing movement. The guard applies to this test. The interaction did not use the microphone, speakers, screenshots or a normal Finder session. For reproduction on an idle test Mac, use the [driver](../tests/mac_chrome_voice.py) with `--early-test --spoken-followup PATH`, the pinned opening clip and a private server. Start with `--preview`. The separate live mode can leave the new window open if safety checks fail.

### Timing without the relay filter

Two of three additional [unfiltered previews](../tests/chrome_conversation.py) passed all checks. All three completed both simulated actions and both audio responses. One failed the opening timing check because the panel lacked evidence of two growing question prefixes at dispatch. The exact interim wording was discarded. Its cause remains unknown. A separate replay confirmed the expected growth, with a typed follow-up. The failed run remains in the record.

In all three unfiltered runs the panel saw three exact matches for “Move it right” before commit. Another result arrived at the relay after commit. The app waited for the final transcript. The median interval from the last audible input frame to commit was 381 ms. These fixed examples do not establish that acting on partials would be safe for corrected requests.

### Installation and release checks

An isolated Mac home held Build 42 in Applications. Setup and private voice resolved the same app. The Launch Services probe passed. Replacing it with a valid Build 41 caused setup to refuse the change. Restoring Build 42 succeeded and switching back restored the prior Build 28 selection. The test checkout could not identify two running copies from outside its own directory. The original checkout still identifies them. The isolated app lacked window and screen grants. See [installed selection](../packaging/macos/README.md#keep-setup-and-voice-on-one-installed-app).

Prime Linux verification took 291 seconds. The suite passed 450 Rust release tests, 11 timing checks and 23 panel tests. No stale action occurred across 500 interruptions. A separate Python run passed 106 launcher and installer checks and 29 speech checks. These overlap with the main suite. The H200 reached its first successful authenticated check 142 seconds after the request. Both sandboxes were released.

## Build 42 on macOS

**Three previews delivered two complete spoken replies apiece using one recognition connection per run.** The [measurements](build42-conversation.json) separate this preview from the real Chrome check. These are development results from an Apple silicon Mac and a private Prime H200. The ad hoc signed Mac app passed packaged preview, streamed interaction and restart checks. Its Finder permission check still required window access.

### Two spoken requests

The [preview test](../tests/chrome_conversation.py) sent the same 5,020 ms recording used in Build 41, then a 960 ms recording of “Move it right.” It waited until the client had received the complete first response. The test compared the words, ordered speech completions and SHA-256 digests of the audio at the gateway and client. All 3,412,790 bytes matched across the three runs. No interim transcript was withheld. Each run made one chat request. The Mac handled the follow-up locally after transcription.

| Median | First recording | Spoken follow-up |
| --- | ---: | ---: |
| Final transcript from start of recording | 5,702 ms | 1,506 ms |
| Simulated placement relative to final audible frame | 1,475 ms earlier | 587 ms later |
| First reply audio from start of recording | 6,255 ms | 1,834 ms |
| Duration of synthesized reply | 20.25 s | 2.60 s |

The second action waited about 380 ms for the end of speech, then another 204 ms from recognition commit to final transcript. The median simulated move took 0.52 ms after the final. The first answer started 161 ms after the final as text and 559 ms after the final as nonsilent audio. The device microphone and speaker stayed off. This test measures delivery to the client, so it cannot establish how the answer sounds, how long a listener would wait or how playback handles an interruption.

### Real window and cancellation

The stricter test relay rejected one interim transcript during preview, with zero chat requests. The offending text was not retained. The unfiltered preview and a second restricted preview both passed. The same restrictions were kept for the single real Chrome trial.

The packaged helper created and placed the window **1,104 ms before the last audible input frame**. A typed follow-up moved the same window right in 53 ms. The observer verified both positions, closed only the new blank and confirmed the original windows and focus. Stop passed. This test used three matching interim transcripts and withheld sixteen others. It interrupted the answer after audio onset.

Build 42 discards unconfirmed placement evidence if the speaker pauses between two recognition updates. A regression checks both renewed speech and final-only dispatch. In another unfiltered preview, Stop cleared the turn in 2.29 ms. The sender continued for 2,704 ms without a stale event.

### Setup and integration

The installer refused an attempt to install a build that differed from the voice selection. The check left existing copies and permissions unchanged. See [installing a selected build](../packaging/macos/README.md#build-verify-and-install). The production release still needs an appropriate signing identity, notarization and a verified session from the installed app.

The first Linux run stopped because the packaged WebSocket library lacked its synchronous client. With the [test environment](#reproduce), the Prime suite took 288 seconds and passed 450 release tests, 11 timing checks and 23 panel tests. No stale action appeared across 500 interruptions. Median native and panel clear times were 0.154 and 0.063 ms. A separate Python run passed 24 installer and speech checks, some also in the main suite. The H200 took 128 seconds from request to authenticated readiness.

## Build 41 on macOS

**The Mac placed one new Chrome window on the left before the sentence ended in three out of three trials.** The median lead was 1.20 seconds. The [test record](build41-speech.json) includes each run, two missed early actions in Build 40 and results from the Prime H200. The development archives are ad hoc signed. Use the setup check for the exact copy you launch.

### What the timing measures

The input was a fixed 5,020 ms Piper recording of “Open a new Chrome window on the left and explain how gravity works on planet Earth.” A test sent 20 ms frames at speaking speed. The last frame with audible speech went out about 4,981 ms after the start. All timings below are medians of three runs per row.

| Mac test | Action started after start of input | Placement receipt relative to last audible frame | First answer text after final transcript | First nonsilent reply audio after final |
| --- | ---: | ---: | ---: | ---: |
| Build 39 preview | 5,688 ms | 706 ms later | 187 ms | 593 ms |
| Build 41 preview | 3,506 ms | 1,476 ms earlier | 170 ms | 554 ms |
| Build 41 real Chrome | 3,531 ms | 1,200 ms earlier | 162 ms | 562 ms |

The [unfiltered preview](../tests/early_chrome_voice.py) simulated the action and kept every transcript update. Its median start improved by 2,181 ms. Both Build 40 attempts waited for the final transcript. At critical words, decoded audio lagged input by 280–340 ms, above the old 240 ms limit. Build 41 accepts up to 360 ms for this route, checks for a pause since the decoded sample and requires two agreeing updates with new voiced audio and a growing question. The first update requires at least one second of input and 600 ms of speech. An action already submitted to macOS can still finish after a correction or Stop.

The [live test](../tests/mac_chrome_voice.py) used the packaged Rust helper in a test session. Its [relay](../tests/early_chrome_relay.py) checked the input digest, forwarded three or four matching interim transcripts, withheld 15 or 16 others and required the exact final. It supplied no synthetic transcript text. The placement receipt arrived 1,122–1,215 ms before the last audible frame. The independent observer checked the window separately. The final transcript arrived at 5,695 ms. Only then did the planner receive the question.

The typed follow-up “Move it right.” moved the same window in 56 ms. Each run verified both positions, closed only the new blank, restored the original windows and focus, and confirmed Stop. The test interrupted synthesis after the first nonsilent audio. It did not test microphone capture, speaker playback, full response delivery, unrestricted speech or screen capture. The Finder-launched preview and restart checks passed separately. Finder window access for Build 41 was unavailable.

### Interruption, workers and inference

- In three additional unfiltered Mac previews, Stop arrived after the simulated placement. The sender kept feeding the rest of the clip and silence for 2,679–2,695 ms. No late transcript, model request or action appeared. Median Stop to clear was 0.39 ms.
- On Prime Linux the integration suite finished in 252 seconds with 449 release tests, 11 timing checks and 23 panel tests. All 500 interruption trials avoided stale actions. Median clear times were 0.134 ms over the native channel and 0.059 ms from the panel. Synthetic voice interruption took 40.7 ms. Four additional Python test runs passed 34 checks in total, with overlap with the integration suite.
- The first authenticated H200 check passed 133 seconds after sandbox request. Five concurrent trials transcribed the input and located a synthetic button. Median first chat output was 12.76 ms, worker completion 20.45 ms, first vision output 277.84 ms and first synthesized audio 182.17 ms, all measured on the server.
- Three private background jobs continued after the client exited. Median acknowledgement took 79 ms, completion after acknowledgement 882 ms and reattachment 322 ms. An independent OpenAI model list check returned HTTP 401 with the shell credential.

## Build 39 on macOS

**The packaged helper created one new Chrome window, placed it on the left and moved it right on request.** The [test record](build39-chrome.json) separates native actions, inference and Finder access. This arm64 archive is ad hoc signed. The development voice shortcut still selects Build 28. A test launcher can have different access from the app started in Finder.

### Two typed trials

The test sent “Open a new Chrome window on the left.” and then “Move it right.” The original Chrome window stayed in place. An independent process matched the new window through macOS Accessibility and WindowServer after each command.

| Trial | Create and place | Move right | Cleanup |
| --- | ---: | ---: | --- |
| First | 471 ms | 32 ms | Observer refused a profile suffix. The verified blank was closed separately. Original focus unknown. |
| Repeat | 214 ms | 35 ms | The observer verified the blank, closed it and confirmed the original windows and focus. |

The test checks the new-tab URL, window identity, close button, position, focus and absence of user input. It does not close a window on a failed check. The development archive itself never auto-closes Chrome after placement.

### Private voice and inference

Three Mac preview runs used a 3,580 ms Piper recording of “Open a new Chrome window on the left and explain gravity.” Whisper returned the correct final each time. Some partials repeated words or changed the request. This command waits for the final transcript. Median first partial arrived at 782 ms, final at 4,245 ms and the first answer 175 ms after the final. The first nonsilent audio arrived 575 ms after the final. The preview did not move any windows.

On a Prime H200 the first authenticated check succeeded 121 seconds after requesting the sandbox. Six concurrent trials located the synthetic button and transcribed the speech. Median first chat output took 12.9 ms, first vision output 274.5 ms and first synthesized audio 180.3 ms on the server. Three background jobs continued across client exit, with a median 313 ms to reconnect.

### Recorded speech controlling real Chrome

After observer fixes, **three consecutive trials** verified the actual Chrome window on both sides. The native test closed only its own blank, restored the original windows and focus and verified Stop in each trial. No microphone, personal screen image or speaker output was used. The voice input came from a checksummed Piper recording. The follow-up was typed.

| Measured event | Median time | Measured from |
| --- | ---: | --- |
| Final transcript | 4,298 ms | Start of the 3,580 ms recording |
| First answer text | 157 ms | Final transcript |
| Left placement receipt | 184 ms | Final transcript |
| First nonsilent reply audio | 540 ms | Final transcript |
| Right placement receipt | 30 ms | Typed follow-up |
| Clear audio | 0.38 ms | Stop after the follow-up |

The first answer text arrived before the placement receipt in all three trials. The first audio arrived later. The speech test forwarded only the verified final, withholding 15 partials on each run. It interrupted synthesis after the first nonsilent audio. This does not establish action during speech, full playback or microphone latency.

The first preview rejected Stop in the test sender. A repeat with the panel’s Stop frame passed. In the first live trial Chrome created two hidden 1 × 1 surfaces along with the new window. The observer refused the count. After verifying the new blank separately, we closed it. The revised observer retains all IDs to rule out a restored window and excludes only those hidden 1 × 1 surfaces from the count.

For a controlled rerun, see [the Mac test](../tests/mac_chrome_voice.py) and [the single-request relay](../tests/chrome_layout_relay.py). The test requires a trusted archive digest, the fixed clip and a private gateway. Use preview before choosing the live test on an idle Mac. If the observer cannot verify the window, check Chrome before proceeding.

### Other checks

The Prime Linux suite finished in 307 seconds. It passed 442 release tests, 11 timing checks and 23 panel tests. No stale action ran in 500 interruption trials. Median Stop to audio clear was 0.119 ms from the native channel and 0.044 ms from the panel. These measure local control messages. Voice interruption took 40.7 ms in the separate synthetic trial.

The additional Python suite passed 103 tests, including seven checks of the fixed speech request and 58 setup and launcher tests. The setup comparison found a copy with working control and a different selected build without control. Permission checks never grant access.

## Builds 37 and 38 on macOS

**The window identity test passed five consecutive times after a startup fix.** The [test record](build38-identity.json) separates the two development archives and their checks. Neither archive has a notarization result or full Finder access. The existing voice selection was left in place.

### What moved

The native Mac test created an editor and a separate panel. It refused a placement after the editor changed documents. A fresh placement and a follow-up from the panel succeeded. The test then focused a second window of the same editor with the same document. A follow-up targeting the original left both windows unchanged. A new explicit command moved the newly selected window. The test returned focus to the original app.

An initial pass on the earlier code was followed by two failures while binding the new editor window. In a diagnostic run Accessibility reported a width of 380 points while WindowServer was still reporting 378. They agreed after 17 ms. Build 38 checks the [original pair](host.md#keeping-the-same-window) for up to 120 ms. The five verified launches took 14.0–20.4 ms, with a median of 16.4 ms. They used the release test executable and temporary AppKit children. The packaged app passed restart and streaming preview checks separately.

Two Build 37 preflights found a running Calculator with no accessible window. The observer stopped before movement. No live Calculator timing is available for these builds. The earlier [Build 36 results](#build-36-decoder-progress) used an existing visible window.

### Recorded speech and private inference

Build 37 used the same private inference archive as Build 36. The H200 gateway became reachable and authenticated 125.5 s after requesting the sandbox. The following are medians for three signed Mac bridge **preview** runs with prerecorded audio. No microphone, speakers or live window writes were used.

| Event | Time from start of input |
| --- | ---: |
| First partial | 764 ms |
| Launch dispatch | 1,749 ms |
| Placement dispatch | 2,813 ms |
| Final transcript | 4,679 ms |
| First answer | 4,853 ms |
| First synthesized audio | 5,256 ms |

All three previews dispatched placement before the final transcript, with a paired median lead of 1,878 ms. All three completed the follow-up and Stop checks. The separate gateway onset diagnostic failed its strict filter at 20 and 80 ms of added silence. Four of 89 partials were outside the permitted phrases. The five normalized finals matched. Production speech corrections now stay in effect even if a stale repeat breaks the sequence of decoder updates. Shortening the final transcript cannot put a completed movement summary into future model history.

The private vision model located the button drawn by a temporary Mac app in three trials. Each native trial pressed the editor button once and the covering window zero times. Median model latency was 699 ms. The input was a generated test image. This did not test permission to capture the display. Six concurrent inference trials matched speech and vision targets, with median first chat text at 12.0 ms and first vision output at 283.7 ms on the server. All three background tasks continued after client exit. Median time to reconnect was 321.5 ms.

### Linux and setup

The Prime CPU verification script passed in 250.85 s with 436 Rust release tests, 11 timing tests and 23 UI tests. Across 500 interruptions there were zero stale model or approval actions. Median time to clear audio was 0.124 ms from native Stop and 0.043 ms from panel Stop. Spoken interruption took 40.5 ms in a separate test. The Xvfb checks exercised sibling windows, replacement and cancellation, with a median placement receipt of 5.97 ms across three moves. The final setup and launcher tests passed separately, 54 in total. Mac host lint and formatting passed after the geometry change.

The shell's OpenAI configuration returned HTTP 401 on the model check. This does not test a key entered separately in the Mac app. All reported private model trials used Prime.

## Build 36 decoder progress

**The six planned runs all verified both moves. Five finished the first move before the final transcript.** [Evidence and trial data](build36-decoder.json) · [How movement is authorized](engine.md#a-stable-move-after-a-verified-launch).

On December 18 the Build 36 development app used the same recorded request and existing Calculator window as Build 35. The new private H200 gateway reports the number of samples each partial actually decoded. The Mac matches those positions to recent voice activity. A client cannot use future, continuing-chunk or repeated sample counts as evidence for this optimization. An old gateway can still send ordinary transcripts.

| Planned runs | Live test controller, 6 runs | Signed bridge preview, 3 runs |
| --- | ---: | ---: |
| First transcript | 980 ms | 764 ms |
| Launch dispatch | 1,778.5 ms | 1,749 ms |
| Left dispatch | 2,831.5 ms | 2,801 ms |
| Final transcript | 4,696.5 ms | 4,669 ms |
| Left dispatch lead, paired | 1,859 ms | 1,855 ms |
| First synthesized PCM | 5,152.5 ms | 5,138 ms |

Medians start at the beginning of audio input except for the paired lead. Four live runs used no added silence, one used 40 ms and one used 60 ms. In the sixth run the left move started 3 ms **after** the final. The test still verified focus, placement, the answer, the typed top-right move, Stop and restoration. The exact reason for the missed deadline is unknown.

Three additional zero-offset runs measured the gap between decoded and relayed audio. All three beat the final transcript. The nine relevant partials arrived 200–220 ms behind relayed audio. During independent window checks the gap grew to 220–240 ms. Five of nine reached the 240 ms limit. The relay cannot measure frames still queued on the Mac. The new progress rows give decoded samples, samples relayed on receipt and samples relayed after verification. The check stayed enabled.

Across all nine trials the same real window and focus were restored, and eight beat the timing target. This does not demonstrate a cold launch or success on a different application, and it leaves same-app document changes untested. The controller used recorded speech and synthetic test phrases. Preview via Launch Services had no permission to move windows. The selected Finder copy and its permissions were unchanged.

### What the recognizer heard

The five-offset diagnostic received 90 advancing sample positions and five correct normalized finals. The 20 and 80 ms offsets again produced unsupported interim guesses and failed the safety check. These two timings were excluded from real window tests.

The [alignment test](../tests/recognition_phase.py) compared the pinned recording and one fresh synthesis of the same question. Both unshifted passes on the pinned recording had a single substitution. Moving 5, 10 or 15 ms of added silence to the front produced six matches in six trials. The fresh recording matched in all eight passes. Within each recording the tests preserved every speech sample and the total frame count. Alignment alone can change recognition on this clip. No offset was added to normal microphone input.

### Private inference and interruption

The authenticated H200 profile became ready in 121.695 seconds. Six mixed trials passed on another fresh synthesis, including cancellation of a synthetic vision request and a fresh response. The original pinned sample still produced one substitution in each of three mixed replays. Median GPU service timings were 10.33 ms to chat text, 28.69 ms for worker completion, 185.63 ms to speech PCM, 204.29 ms from ASR commit to final and 279.25 ms to the first image response. These component measurements exclude the Mac audio path.

All three private tasks were running after their first client exited. Median acknowledgement took 79.86 ms, completion after acknowledgement 949.22 ms, and reattachment 325.64 ms. Reattachment was 79 ms slower than the preceding three-run sample. These small samples on separate temporary hosts do not establish a trend.

The Prime Linux suite passed in 253.393 seconds, including 425 release Rust passes, 11 separate gateway timing passes and 23 Node audio passes. No stale action was observed across 500 interruptions. Median native Stop to clear-audio event took 0.140 ms and panel Stop took 0.061 ms. Voice barge-in took 40.5 ms. Subsequent focused tests covered the new relay measurements, alignment script and launcher archive selection. These do not measure real microphone pickup or speaker latency.

## Build 35 early movement

**Development only.** [Trial data, both build hashes and failures](build35-movement.json). The revised archive passed all six scheduled Mac trials. A separate synthetic speech diagnostic rejected four of ten partial sequences. Treat both findings as specific to the recordings and the test conditions.

On December 18 the same recorded command as Build 34 ran through the WebKit worklet. A test controller started the signed helper and restricted its input to reviewed phrases. Calculator was already open on the Mac. The harness verified focus, the early left move, a spoken answer about gravity, a typed top-right move and Stop. Independent reads confirmed the original position and focus were restored six times. One registration read needed a retry. No move was retried.

| Median from start of recording | Live controller, 6 runs | App bridge preview, 3 runs |
| --- | ---: | ---: |
| First transcript | 981 ms | 760 ms |
| Launch dispatch | 1,773 ms | 1,768 ms |
| Left dispatch | 2,828 ms | 2,799 ms |
| Final transcript | 4,707 ms | 4,650 ms |
| Paired lead of left dispatch over final | 1,877.5 ms | 1,851 ms |
| First synthesized PCM | 5,267.5 ms | 5,198 ms |

Four live trials used the original onset. One each added 40 and 60 ms. The independent left readback took a median 19.97 ms. The preview passed unfiltered partials through the signed bridge with writes disabled. Neither path exercises physical mic capture or confirms Finder-launched permissions. The first, superseded archive had two additional trials. Both restored the window and focus, but one failed the last observer check. The exact cause is unknown.

### Limits

- Whisper returned all ten normalized finals correctly in a separate five-offset sweep. At 20 and 80 ms both repetitions produced unsupported intermediate guesses, so those offsets were excluded from live writes. This sample cannot estimate success with arbitrary speech.
- The repeated-phrase optimization in this archive measures local speech progress. Delayed partials can arrive during newer speech. It needs a decoder position check. A correction with a question can also leave a completed early move in effect. A launch receipt alone cannot identify the intended document after a same-app focus change.
- Fresh mixed H200 trials passed 6/6, including synthetic vision cancellation and a new request. The pinned Piper recording had a one-word substitution in all three replays. The isolated failures in Build 34 show competing streams are unnecessary for that error.

### Independent checks

On the private H200, median first chat text took 13.69 ms, first synthesized PCM 179.08 ms, ASR commit to final 235.87 ms and first vision output 268.68 ms. These component measurements exclude the Mac audio pipeline. Three background tasks continued after client exit and reattached in a median 246.64 ms.

The Prime Linux verification script completed in 253.08 seconds. It recorded 420 release Rust passes, 10 passes in the gateway timing configuration and 23 Node audio passes. Across 500 interruptions no stale model or approval action was observed. Median Stop to clear-audio event took 0.125 ms for native input and 0.045 ms for the panel. Voice barge-in took 40.5 ms. These are client event timings, excluding physical speaker latency.

## Build 34 speech and real Calculator movement

**Development build. Two of nine live attempts passed every check.** [Measurements and failures](build34-panel.json) · [Mac test instructions](../packaging/macos/README.md#check-a-real-window-through-the-conversation-panel) · [Speech replay](../packaging/prime/README.md#reproduce-a-speech-error-during-image-inference).

### What moved on December 18

A standalone WebKit test controller loaded the real panel from the signed Mac helper on Apple Silicon. It fed a fixed recording of “Open Calculator and move it left and explain gravity” through the worklet. Calculator was already running. The test checked focus, left placement, the answer and synthesized audio, then typed “Move it to the top right.” It pressed Stop during a new incomplete draft. An independent observer checked the same window through Accessibility and WindowServer.

Seven attempts confirmed focus and both placements without resizing. All nine restored or retained the original position and focus. The early deadline required placement to finish before the final transcript. The timing columns measure **dispatch**. A positive lead means dispatch preceded the final transcript.

| Added silence | Trials | Both moves verified | Full passes | Median left dispatch | Median lead |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 ms | 4 | 4 | 0 | 4,706.5 ms | −3 ms |
| 20 or 40 ms | 2 | 0 | 0 | No action | No action |
| 60 ms | 3 | 3 | 2 | 3,017 ms | 1,732 ms |
| Preview, 0 ms | 3 | Simulated | 3 | 3,225 ms | 1,446 ms |

In the seven runs with timings, the median dispatch to focus Calculator came 1,786 ms after the first audio packet. The typed follow-up started in 4 ms. Median time from final transcript to text was 167 ms and to scheduled non-silent audio was 562 ms. The panel received the Stop sequence in a median of 1 ms at whole-millisecond resolution. Device capture and audible output stayed disabled.

### Why some runs missed

- In the traced zero-offset runs, the recognizer paused at a punctuated “and…”. The live relay withheld unstable continuations. The next valid question could not promote the uncertain movement. The app dispatched 2–4 ms after the final transcript across all four zero-offset runs. Unfiltered Preview received the uncertain continuations and dispatched earlier. The ordinary interactive app does not have this test relay.
- The relay refused two early mismatches before any action. Separate GPU replays identified incomplete guesses. The test now drops two additional exact fragments instead of aborting. It still forwards only literal prefixes and refuses incorrect finals. Those two original attempts remain failures.
- With 60 ms of silence the recognizer supplied an unpunctuated connector. All three dispatches preceded the final transcript by at least 1,732 ms. In one run, after three successful independent readbacks, the observer failed a final Calculator identity check. The subsequent guarded restoration succeeded. The old error grouped visibility, executable and signing checks, so the exact cause is unknown. The observer now reports those separately. A fresh probe and another full trial passed.

### Mac access and conversation

The ad hoc ZIP passed Apple Silicon and macOS 13 deployment checks, signature verification, Launch Services, restart and WebKit Preview. The Launch Services app lacked window access. A directly launched helper passed its separate access check. The installed Build 22 passed its own Finder launch access probe. The selected Build 28 still reported missing app control and screen recording. No app selection or permission changed.

“Now move it”, “Now, move it” and “And then move it” can use the most recent verified target on a complete request. A pending or failed launch can supply a name for clarification only. The first regression run found an ambiguous correction reaching chat. The fix keeps it local. Another session test held the launch pending and verified that two independent questions got one combined response without sharing prior conversation or sending tools.

### Private inference and verification

- A fresh Prime H200 took 119.517 seconds from the create request to authenticated health. The three background jobs continued after their client exited. A new helper retrieved each result and removed the test job. Median acknowledgement took 79 ms. Reattachment took 324 ms.
- All 28 competing vision rounds found both synthetic image targets. A second request was refused while the first held the slot, then the replacement received headers in a median of 21.34 ms after cancellation. No user screen was captured.
- Recognition matched all ten repeats of one generated question and missed all nine repeats of a different rendering. Only the digests survived those runs. Eleven of twelve fresh recordings matched in isolation. The remaining clip missed the first word on a repeat and also failed with two other silence lengths. Three concurrent replays of that saved clip each reported one substitution. Three rounds with a new captured sample and three replays of it all matched. The replay tool preserves the failing audio and keeps the original word score.
- The Linux suite ran in 310.444 seconds and recorded 410 release Rust passes, 10 additional timing passes including repeats, 23 Node checks and 16 XCalc cases. No stale action occurred in 500 interruptions. Median audio-clear latency was 0.137 ms for the native Stop path and 0.058 ms for the panel. After changes to the diagnostics, 38 Python checks and 14 focused Rust tests passed separately.

### Release gaps

Movement timing still depends on the speech boundary. A Finder-launched session with physical audio, full control and reviewed screen capture remains unverified on this build. The package lacks Developer ID signing and notarization. The private GPU runs did not verify the OpenAI route.

## Build 33 Mac launch and private inference

**December 18 UTC, Apple Silicon development ZIP.** [Measurements and digests](build33-launch.json) · [Reproduction steps](../packaging/macos/README.md#replay-speech-through-the-packaged-mac-panel). All five speech replays passed through the signed Launch Services bridge. The panel used a fixed recording, real private inference and simulated actions. Each run checked a typed follow-up, interruption and shutdown.

### What the Mac measured

The bridge delivered a temporary relay configuration only after verifying the newly launched app. The app authenticated its WebKit panel to the helper and confirmed remote Preview mode. The [test](../tests/mac_voice_preview.py) then checked the same Calculator request as Build 32. One chat request ran per trial. No hardware audio device or real desktop action was enabled.

| WebKit measurement | Median of 5 |
| --- | ---: |
| First audio packet to first transcript | 768 ms |
| First packet to Calculator preview starting | 1,747 ms |
| First packet to left placement preview starting | 3,226 ms |
| Left placement start before final transcript | 1,433 ms |
| Final transcript to first answer text | 162 ms |
| Final transcript to first scheduled non-silent audio | 467 ms |
| Typed follow-up to preview starting | 4 ms |
| Stop click to mic-off, audio-clear and idle messages | 1 ms |

Intervals use paired events within each run. The browser clock reported whole milliseconds, including zero for two Stop samples. These figures exclude the time to start a GPU. They measure messages and scheduled audio, without audible playback.

The [disconnect check](../tests/mac_bridge_disconnect.py) ended only the bridge as speech connected to an offline test endpoint. In three runs the helper exited after a median 2.45 ms and the app after 111.29 ms. All three runs finished without a remaining owner of the extracted executables. The first development attempt failed in the observer before signalling the bridge. The test now closes the kernel event queue explicitly.

### What ran on Prime

- A fresh H200 took 135.917 seconds from the create request to the authenticated private health check. With the new overlapping installer, CUDA voice setup finished at 41.69 seconds and weight verification at 96.88 seconds after installation began. The previous fresh server took about 162 seconds overall. Different hosts and download rates limit comparison.
- The [overlap test](../tests/vision_overlap.py) passed 12 of 12 rounds using fixture images and synthetic speech. All original and replacement image targets matched. Median replacement headers arrived 30.13 ms after cancellation. The test measures concurrent requests.
- The [background job test](../tests/remote_tasks_preview.py) used the exact Mac helper and an empty private queue. All three jobs were still running after the first helper exited. A fresh helper retrieved each completed story verbatim and removed it. Median acknowledgement took 81.20 ms, observed completion another 915.43 ms and reattachment 235.08 ms. The GPU stayed up for this test. A session-owned sandbox is still deleted when its shortcut closes.
- The [Linux suite](../tests/verify.sh) passed in 291.238 seconds. It recorded 402 Rust release passes, 10 timing passes including repeats, 23 Node audio passes and 16 XCalc overlap cases. No stale model or approval actions appeared in 500 interruptions. A simulated answer finished at 38.65 ms during a delayed 497.66 ms launch. A separate final run passed 129 targeted Python tests.

### Open checks

The extracted Mac app lacked control access while its directly launched helper passed. The shortcut still selects the existing installed build. A normal interactive session with mic, speakers, real control and reviewed screen capture remains unverified on Build 33. The OpenAI model-list check with the shell credential returned HTTP 401. The private profile worked independently. This build is ad hoc and has no Developer ID or notarization.

## Build 32 Mac voice preview

**December 18 UTC, Apple Silicon development ZIP.** [Measurements](build32-webkit.json) · [Reproduction steps](../packaging/macos/README.md#replay-speech-through-the-packaged-mac-panel). Five of five trials passed through the packaged WebKit panel and a private Prime H200. The test used synthetic speech and simulated desktop actions. Build 31 below covers actual window movement.

### What changed

Typing after a completed voice turn used to send Stop, which cleared the last verified window. The panel now releases the mic on this handoff. Unfinished speech, a failed connection or an explicit Stop still clear the target.

The [Mac test](../tests/mac_voice_preview.py) injected “Open Calculator and move it left and explain gravity” through the panel’s 24 kHz audio worklet. Every partial reached the app. Both preview actions finished before the final transcript. Each run produced one chat request, text on the expected topic and non-silent audio in the WebKit playback scheduler. After muting replies, the test typed “Move it to the top right” while capture was active. It checked the target, the mic release, the displayed receipt and that a later Stop cancelled a visible proposal. All five extracted sessions closed cleanly.

| WebKit measurement | Median of 5 |
| --- | ---: |
| Audio start to first transcript | 783 ms |
| Audio start to Calculator preview starting | 1,750 ms |
| Audio start to left placement preview starting | 2,902 ms |
| Audio start to final transcript | 4,664 ms |
| Left placement start before final transcript | 1,756 ms |
| Final transcript to first answer text | 160 ms |
| Final transcript to first scheduled non-silent audio | 623 ms |
| Typed follow-up to preview starting | 4 ms |
| Stop click to mic-off, clear-audio and idle messages | 1 ms |

The [WebKit checks](../packaging/macos/VoicePreview.swift) measured each interval within the same run. The input was one fixed recording. The hardware audio sink was disconnected. The task used Whisper small.en, Qwen3-1.7B Q8_0 and Piper LJSpeech medium. The second fresh server took about 162 seconds from creation to the authenticated health check, including runtime installation and model downloads. Session measurements start after that setup.

### Packaging and access

Two fresh ZIP extractions passed the Mac audit. A new [launch bridge](../packaging/macos/LaunchBridge.swift) verifies the selected signed app before it reports startup. An earlier probe started the Rust helper before AppKit registered and macOS returned the helper's identity. A second issue affected temporary paths where Foundation dropped the `/private` prefix. The fixed silent probe launches only AppKit and compares physical paths. Five invalid launches were rejected, covering missing session input, missing bridge ownership, a different owner and an app alias.

The extracted app reported missing Mac control permission even though the directly launched helper passed its host check. These are separate results. The speech test started the packaged executable directly with a private relay. The bridge test used no credentials. A complete voice shortcut session with Finder permissions, microphone, speaker and live control still needs validation. This ad hoc build has no Developer ID or notarization. The selected voice app was left unchanged.

### Independent verification

The [concurrent H200 test](../tests/vision_overlap.py) passed 12 of 12 rounds. Recognition, chat, a worker and voice overlapped an image request. All original and replacement targets matched. Replacement headers arrived after a median 26.83 ms following cancellation. The images were test fixtures. Both GPU sandboxes were released.

The [Linux suite](../tests/verify.sh) passed in 321.157 seconds with 402 release-profile Rust test passes, 10 timing passes including repeats, 23 Node audio passes and Chromium checks. All 16 XCalc overlap cases passed. With a delayed launch, a simulated reply finished at 39.98 ms and the action receipt arrived at 501.55 ms. Across 250 native and 250 panel interruptions there were no stale model or approval actions. Median time to the audio-clear message was 0.151 ms for native Stop and 0.061 ms for panel Stop. Voice interruption took 40.7 ms in a separate trial.

## Build 31 Mac window follow-up

**December 18 UTC, development build.** [Measurements](build31-placement.json) · [Mac setup](../packaging/macos/README.md#try-voice-on-this-development-mac). The packaged helper moved the same real Calculator window left and then to the top right in three trials. Two met the early movement deadline. All three restored the prior geometry and foreground app. The Finder-launched Build 31 passed preview and reported missing control access. These tests do not cover a complete Finder-launched session with live microphone, speaker, screen capture and desktop actions.

### The two requests

The [Mac test](../tests/mac_placement.py) sent the fixed recording “Open Calculator and move it left and explain gravity” to the arm64 helper. The helper activated an existing window on macOS 27.2.1. A private Prime H200 ran Whisper small.en, Qwen3-1.7B Q8_0 and Piper LJSpeech medium. The first model answer had to contain a gravity-related word and return non-silent audio. This is a topic check. Nobody graded the answer.

After the first answer and the first non-silent buffer the test sent **“Move it to the top right” as text**. All three real runs made just one chat request across the two turns. The helper reported the second movement after 43.94, 47.13 and 27.28 ms. An [independent observer](../tests/calculator_observer.swift) checked the same process, native window object, WindowServer ID, size, position and focus. Its median additional readback took 19.23 ms. A separate Stop after activation prevented the move and the model request. The helper acknowledged audio clear in 0.46 ms. This measures a control message, not audible silence.

| Median on the Mac | 3 real window trials | 5 unfiltered preview trials |
| --- | ---: | ---: |
| First transcript from audio start | 977 ms | 758 ms |
| Activation receipt from audio start | 1,791 ms | 1,745 ms |
| Left placement receipt from audio start | 3,117 ms | 3,328 ms |
| Final transcript from audio start | 4,716 ms | 4,674 ms |
| Left placement lead over final transcript | 1,666 ms | 1,320 ms |
| First answer text after final transcript | 159 ms | 160 ms |
| First non-silent buffer after final transcript | 560 ms | 565 ms |
| Follow-up receipt from text submission | 43.94 ms | 0.65 ms |

Each difference uses events from the same trial. The real column includes the late run. The [test relay](../tests/placement_relay.py) forwards only literal command prefixes during live control, omits specific unstable word fragments and aborts on other mismatches. It forwarded every partial in preview. The preview used simulated actions. Omission and extra window checks can change when speech hypotheses agree. Neither set establishes a general latency distribution.

### Misses and corrections

Build 30 reached the early deadline and finished the answer in three of six real trials. Two movements arrived after the final transcript and one trial rejected a later partial after the left move. All six restored the original window and focus. In a separate unfiltered preview, an unfinished local command also started the planner prematurely. The test blocked the request. Build 31 delays speculative planning on short, ambiguous spoken fragments while retaining the early action and question paths. Five unfiltered preview replays completed without premature planner starts.

The third Build 31 live movement arrived 35.88 ms after the final transcript. Seven unstable hypotheses were withheld. The exact partials were not logged. A [controlled replay](../crates/app/src/session.rs) reproduced one way this happens. A trailing “and…” can introduce a correction, so a subsequent question by itself cannot promote the pending movement. Without that pause the same movement ran early. This test identifies a possible cause. The original trial remains unattributed.

### Independent checks

The [H200 test](../tests/vision_overlap.py) completed 16 of 16 rounds. Each used a rendered image, synthetic speech, a chat request, a worker and synthesis. Measured inside Prime, median first chat text was 9.46 ms, worker completion 21.52 ms, first audio 177.14 ms, recognition commit to final 221.27 ms and complete image response 349.92 ms. Cancelling an in-flight image request released the slot for a new target. Replacement headers arrived after a median 29.53 ms and all 16 replacements hit the new target. This measures request overlap. The GPU sandbox was deleted after testing.

On isolated Linux displays all [16 XCalc checks](../tests/overlap.py) passed. A simulated answer completed in 41 ms while the launch receipt waited until 504 ms. One immediate follow-up moved the same XCalc window right in 6.99 ms. Stop and an intervening question each cleared authority to move it. The follow-up then requested clarification without sending a model request.

The full [Linux verification suite](../tests/verify.sh) completed in 251.618 seconds. It recorded 401 release-profile Rust passes, 10 additional timing passes including repeats, 23 Node audio passes and Chromium checks. Across 250 native and 250 panel interruptions, zero stale model or approval actions were observed. Median time to the audio-clear message was 0.148 ms for native Stop and 0.064 ms for panel Stop. Voice interruption cleared in 40.9 ms in a separate test.

The [Mac audit](../packaging/macos/acceptance.py) ran the streamed preview through both the executable and Launch Services. The ad hoc development ZIP passed signature, minimum deployment version, notice inventory, WebKit interaction, Stop, suspension and restart checks. A Developer ID build, notarization and a separate Mac release run remain outstanding. The selected voice shortcut was left on its existing build.

## Build 29 concurrent speech and window actions

**December 18 UTC, development build.** [Measurements and package audit](build29-overlap.json). Five Mac speech replays, five real AppKit button trials and eight simultaneous inference trials passed. Each used a different setup. There is still no combined run through the packaged app with microphone, screen capture, speaker playback and real desktop control.

### One utterance, three requests

The [speech test](../tests/placement_voice.py) paced a fixed synthetic recording of “Open Calculator and move it left and explain gravity” into the Apple Silicon release helper. Whisper small.en, Qwen3-1.7B Q8_0 and Piper LJSpeech medium ran on a private Prime H200 over SSH. All five final transcripts matched. Every run produced two ordered preview receipts before the transcript finished, one planner request after it finished and non-silent response audio. The answer check looks for topic words. No one graded answer quality.

| Event | Median | Clock starts at |
| --- | ---: | --- |
| First transcript | 777 ms | First input frame |
| Calculator launch requested | 1,745 ms | First input frame |
| Left placement requested | 2,913 ms | First input frame |
| Final transcript | 4,657 ms | First input frame |
| First answer text | 159 ms | Final transcript |
| First non-silent audio received | 573 ms | Final transcript |

The median leads over the final transcript were 2,948 ms for launch and 1,755 ms for movement. Each lead is calculated within one trial. The Mac helper simulated the window changes. Separately, the [Linux overlap tests](../tests/overlap.py) used real XCalc windows and a simulated streaming planner. All 13 cases passed. These included a held launch, a new question during launch, verified left placement, launch failure, Stop, and a late window mapping after Stop. The test checked the order of events, the resulting geometry and the exact outgoing question.

### Native button timing

An unrelated surface clipped the edge of a test button. The host refused the press. Both Mac tests now position only their own windows before observing the scene and verify the full button area. They keep a separate test panel above the target and refuse to proceed if the scene is ambiguous.

The [delayed test](../crates/host/src/macos_ax_fixture.rs) also reproduced a false failure. On trial three the temporary editor received the button callback 8.8 ms after arming it. The host timed out after about 109 ms. A second press would have repeated the action. After extending only the press acknowledgment budget from 100 to 250 ms, all four delay pairs passed, twice. A separate test rejected a different label, a wrong point, a moved control and a changed document. A timeout remains an uncertain outcome.

Five [Mac and H200 trials](../tests/mac_visual_button.py) used Qwen3-VL-4B-Instruct Q4_K_M to locate the button on a rendering supplied by the temporary app. Each produced one real press in the target app and zero in the cover. Median times were 704 ms for the model round trip, 12.7 ms to resolve the native control, 7.3 ms from arming to the AppKit callback and 109.4 ms for activation including acknowledgment. The latter two intervals overlap. The timing run used a simulated approval. It neither captured the display nor operated on personal windows.

### Concurrent inference

In eight [private gateway trials](../tests/vision_overlap.py) the speech, chat, worker and synthesis requests all overlapped a vision response. Median times measured **inside the H200 sandbox** were 13.5 ms to first chat text, 18.7 ms to worker completion, 177 ms to first synthesized audio, 226 ms from recognition commit to final transcript and 351 ms to the completed image result. The synthetic inputs were repeated. Request overlap does not establish simultaneous GPU kernel execution.

In every cancellation trial, a competing image request initially received HTTP 429. After cutting the original stream, a different target returned fresh response headers in a median 25.5 ms. All eight replacement results matched the new target. The private GPU was shut down after testing.

### Mac package

The Apple Silicon archive targets macOS 13. Reviewed visual controls require macOS 14 or later. Extraction, ad hoc signature, entitlements, recognition configuration, preview startup, restart and cleanup passed. The extracted helper took a final-only request and a streamed request through two ordered preview receipts each and acknowledged Stop. The Mac release test binaries passed 145 app and 57 host tests, excluding 18 opt-in cases. Separate opt-in results appear above.

The archive has no Developer ID signature or notarization. Launch Services reported that the app still needed desktop control permission. The existing selected voice build and the earlier authorized copy were left in place.

### Linux controls and cancellation

The complete [verification suite](../tests/verify.sh) passed in 217.421 seconds on Prime after the GTK fix. It recorded 393 passing Rust tests in the release profiles, 10 passing tests under the additional recognition timing configuration, 23 Node audio tests and Chromium checks. The 200-turn simulated session completed 120 requests, stopped 60 and abandoned 20 as designed.

On Debian 13 the button readiness check returned zero unique and zero duplicate push buttons. The independent accessibility client and the host both expected the older role name “push button”. The GTK test returned “button”. Both paths now use the stable AT-SPI role number, with the same label, action, visibility and approval checks. The real GTK inspection, replacement, stale consent and planner tests passed after the fix.

In the isolated XCalc trial with a stalled launch, the simulated answer finished at 40 ms and the launch receipt arrived at 498 ms. In the timeout trial the answer finished at 38 ms and launch verification failed at 1,504 ms. The helper skipped the move. All four successful placements matched the left half of the 1,440 × 900 test display. These timings measure scheduling against a loopback fixture.

Across 500 delayed calls and pending approvals, no stale action executed after Stop. With 250 samples for each input, median and p95 delay to the audio-clear event were 0.122 and 0.154 ms for native Stop, and 0.044 and 0.055 ms for panel Stop. In a separate voice interruption replay the clear event took 40.8 ms. These tests exclude physical speaker latency.

## Build 28 visual button review

**December 18 UTC, development build.** [Setup](../packaging/macos/README.md#try-voice-on-this-development-mac) and [test record](build28-buttons.json). The Apple Silicon ZIP passed extraction, architecture, macOS 13 deployment target, ad hoc signature, entitlements, notices, preview, restart and Launch Services checks. Screen features require macOS 14 or newer. The installed Build 22 still passed both Accessibility probes. The separate Build 28 needs Accessibility and Screen Recording. The voice and setup shortcuts now select 28. Voice preflight caught two older app copies still running. They were left open. No Developer ID Application identity was available.

### What actually ran

- The [Mac check](../tests/mac_visual_button.py) sent an AppKit rendering of a temporary test window to the private H200. At the same location a second test app covered the target. The model supplied the location. The test-only host could press only a verified button in its own Editor child. **7 of 10** final trials confirmed exactly one Editor press and zero Cover presses. One fixture stopped before rendering. Two trials failed native verification, one at activation. Neither yielded a verified press count. The cause remains unresolved. The last five trials passed. All four local coordinate replays passed, including two at the previously failing point.
- Separately, a native test rejected the wrong label, a moved button and a changed document, including a change between observation and model return. A Rust session test used a synthetic timer card and simulated activation to check three separate approvals. All ten final trials passed. Chromium exercised the review UI with simulated events, including expired or stale approvals and image removal.
- These tests did not capture the user's display, record a microphone or play through the speakers. The actual packaged WebKit panel, ScreenCaptureKit, remote model and native press still need a combined test on a permissioned Mac. No release signing or notarization was attempted.

### Model and latency

On the H200, [the target benchmark](../tests/vision_targets.py) checked two labels and two colors in three layouts. The initial prompt found 12 of 12 targets but guessed on two of five absent targets. After three prompt variants, six repetitions of the chosen wording gave **72/72 hits and 27/30 correct abstentions**. A separate run of the checked-in script gave 12/12 and 4/5, failing its strict all-cases check. These are variations of one synthetic card. General desktop accuracy is unknown.

In 16 additional missing-color requests, the model proposed the yellow Reset button three times for missing green. The client independently rejected every recorded prediction in a replay through both its label filter and its pixel check. All 20 missing-color requests in the separate Mac client trials stopped before press review. Those results had no usable point after parsing and label checks. None needed the local color veto.

| Measured path | Samples | Median |
| --- | ---: | ---: |
| Mac session, Share to simulated press review | 10 | 621.5 ms |
| Mac to H200, AppKit image to verified model point in successful trials | 7 | 686 ms |
| Point delivered to native host through test process cleanup | 7 | 141.5 ms |
| H200 loopback, visual answer alongside chat and worker | 24 | 310.7 ms |
| Same runs, chat first text | 24 | 4.2 ms |
| Same runs, worker complete | 24 | 13.4 ms |

The Mac timings exclude human approval time. The last three rows use concurrent synthetic requests issued on the GPU host. Neither the foreground planner nor the worker waited for the full visual response. The GPU and Linux test sandboxes were released.

### Regression checks

The Linux suite completed in 247.1 seconds with 381 Rust release tests, ten additional timing tests including repeats, 23 Node audio tests and Chromium checks. There were zero stale actions in 500 scripted interruptions. Median audio clear was 0.166 ms through the native endpoint and 0.067 ms in the panel. A spoken interruption cleared playback in 41.1 ms on the Linux fixture. After adding the recorded color regression, the app release rerun passed 137 tests with seven opt-in tests skipped. All four setup shortcut tests and the app lint check passed.

## Build 27 private vision

**December 18 UTC, Apple Silicon Mac and one Prime H200.** The [test record](build27-vision.json) contains the archive hashes, synthetic speech receipts, image checks and failures. The [Mac instructions](../packaging/macos/README.md#ask-about-the-screen) explain how to select the server, grant screen access and review one image. This is a development build.

### What went through the models

- The Mac Rust session test followed both approvals using a pinned synthetic card in place of a screen capture. Qwen3-VL read **OLIVE 748** in **439 and 500 ms** from Share to answer over SSH. The test checked that the answer stayed out of the next turn's history. This exercised the session and model path. Native display capture and clicks on the review buttons were outside this test.
- On Linux the [concurrent check](../tests/gateway_vision.py) sent a card, chat question, worker question and speech request to the same H200. **14 of 15** card requests were admitted. All 14 matched. One overlapped a Mac review and got HTTP 429 from the single image slot. All 15 worker image attempts and all 15 attempts without a private destination marker got HTTP 400. The three isolated reruns all passed.
- The server confirmed Whisper small.en, separate Qwen3-1.7B Q8_0 planner and worker processes, Qwen3-VL-4B-Instruct Q4_K_M with an F16 projector and Piper LJSpeech medium. The Mac checked the authenticated profile and task support. The image service uses separate credentials and disables prompt caching. No OpenAI or hosted vision provider was used in these tests.
- The initial Build 26 deployment reached health about 157 seconds after the H200 started. Build 27 reused the verified 5.4 GiB of models and the Python installation on that GPU. The new archive, extracted manifest, service restart, SSH checks and Mac shortcut preflight were tested separately. The shortcut's full paid cold launch into Finder was not tested. The test sandboxes were released.

| H200 loopback, Build 27 | Samples | Median |
| --- | ---: | ---: |
| Image answer complete | 14 | 163 ms |
| Chat first text | 14 | 6 ms |
| Worker complete | 14 | 16 ms |
| Speech request to first PCM | 15 | 156 ms |
| Transcription commit to final | 14 | 160 ms |

These measurements use short synthetic inputs. They exclude the Mac network link and physical audio devices. The image rejection stopped one trial before the chat and worker results were recorded or transcription started.

### Launch and conversation

The [Chrome test](../tests/chrome_voice.py) paced a fixed 3,820 ms recording asking the agent to open Chrome and explain the blue sky. With Calculator in front, the **packaged Mac helper** confirmed Chrome in front 105 ms before the clip ended. Reply text and audible PCM reached the test 170 and 757 ms after the final transcript. The test collected the returned samples without playing them. An earlier run found Chrome already in front.

One previous Mac activation finished 1,308 ms before the end but failed the test's six-word minimum. The first observation ended at “Open Chrome and explain.” The updated test requires that the immediately preceding pair grow from at least that introduction to include “why the sky.” A stale pair no longer counts. The original failure remains in the record.

On Linux all nine preview trials generated one receipt and an independent answer. **Seven launched early**. Two waited for the final after “blue,” followed by a word outside the test vocabulary. A Rust regression uses a synthetic correction at that position to check that it breaks the consecutive pair. The exact masked word is unknown. The early launch policy is unchanged.

- The [combined request](../tests/forecast_voice.py) recognized the Chrome, sender and weekend forecast clauses. Gmail stayed in preview. The live forecast covered three cities and six periods. First PCM reached the Linux helper 336 ms after final transcription.
- A Mac background job was acknowledged in 79 ms, remained active when the first helper exited and completed before a new client retrieved it. The test removed that job. This covers client restart while the server is running.
- All 14 Build 27 speech loopbacks matched. One of nine Build 26 loopbacks missed the first word and failed three replays, including one with 120 ms more leading silence. Ten new Build 27 clips each matched at both 120 and 240 ms of leading silence. That earlier error remains unexplained.

### Release checks

The Linux suite finished in 210.9 seconds. It passed 356 Rust release tests, ten timing tests including repeats, 23 Node audio tests and Chromium checks at desktop and narrow widths. No stale model or approval actions appeared in 500 scripted interruptions. Median audio clear took 0.156 ms through the native endpoint and 0.066 ms through the panel. Spoken barge-in cleared in 40.7 ms on the separate Linux fixture. After adding the correction case, the helper rerun passed all 127 enabled release tests, with three opt-in tests skipped. The three new clip checks and Rust lint passed separately.

The Build 27 ZIP passed the Mac architecture, minimum version, ad hoc signature, entitlements, notices, WebKit, restart and Launch Services preview checks. Its full Accessibility check reported that permission was needed. The Finder probe for Build 22 still passed. Build 27 adds an explicit Screen Recording request to Check setup. The real grant and relaunch, physical microphone and speakers, actual screen review, sleep and wake, Developer ID signing and notarization remain unverified.

## Build 25 voice and desktop overlap

**December 18 UTC, development builds.** The [test record](build25-voice.json) includes the signed ZIP hashes, 24 kHz clip digest, partial transcripts with unknown words masked, action receipts and timing samples. The laptop ran the Apple Silicon helper. A fresh Prime H200 ran the Linux archive beginning `35d31189` with Whisper small.en, private Qwen3 1.7B Q8_0 planner and worker, and Piper LJSpeech medium. The sandbox has been released.

The [spoken launch probe](../tests/chrome_voice.py) paced a synthetic 3,820 ms recording of “Open Chrome and explain why the sky is blue during the day.” It required exactly one launch, a terminal receipt before transcription finished, a separate explanation mentioning blue-light scattering or wavelength, and reply audio. The helper connected to the real server over a private SSH tunnel. No microphone audio, speaker playback or user screen content was used.

| Mac helper | Receipt | Confirmed before speech ended | First text after final | First audio after final |
| --- | --- | ---: | ---: | ---: |
| 24 preview | Simulated | 877 ms | 176 ms | 550 ms |
| 24 launch only | Chrome in front | 888 ms | 170 ms | 544 ms |
| 25 launch only | Chrome already in front | 246 ms | 212 ms | 630 ms |
| 25 launch only after focusing Calculator | Chrome in front | 217 ms | 155 ms | 537 ms |

These are single trials. Other tests shared the GPU during some runs. Build 25 adds conditions on incomplete speech, weather locations, revisions and pending Stop. In its last Mac trial the operating system confirmed the launch 149 ms after dispatch, 900 ms before the final transcript. The helper started the question only after finalization. On Linux five of five Build 25 previews launched early, with a median 1,101 ms lead over finalization. None of these tests measures how quickly the agent handles an arbitrary spoken instruction.

### Interruption, concurrent work and recognition limits

- On the Mac with the Build 24 helper, all ten [spoken Stop trials](../tests/remote_stop.py) muted the session, confirmed the reason and cleared audio. The five fixed clips each ran twice with a 250 ms preparatory connection. First input to clear took 741–1,460 ms with a 1,092 ms median. Recognition to clear took 0.04 ms median. Use a manual Stop for immediate interruption.
- The [server task check](../tests/remote_tasks_preview.py) observed a running job after the first Mac helper exited. A new helper with a fresh profile retrieved the completed story and removed that test item. The server acknowledged submission in 79 ms and completion was observed another 1,198 ms later. This measures persistence across a client exit, not sandbox expiry.
- The Linux [combined speech test](../tests/forecast_voice.py) recognized the long Chrome, sender search and Texas weekend request. Gmail stayed in preview. Three cities and six forecast periods arrived with zero planner starts. The first audio arrived 313 ms after the final transcript and 1,199 ms after the end of the input clip.
- The [gateway test](../tests/gateway_vision.py) checked 39 dynamically synthesized questions over four runs. All 39 chat and 39 worker image requests were refused. **36 of 39** transcriptions matched exactly. On one miss the first word was wrong twice more with the same audio. An extra 120 ms of leading silence corrected that recording. All 12 new paired clips matched under both offsets. No production padding change was made. The first two misses predate audio hashes and masked word diagnostics. They remain unexplained.
- The direct Prime Inference test returned the exact synthetic card code through Gemma in 357 ms after sharing. It bypassed the H200 gateway. Positive image forwarding through a deployed hosted gateway and real screen capture are still unverified. An environment OpenAI key returned HTTP 401 on model discovery. The user's app credentials were not read.
- The Build 25 launch-only helper answered “Can you see my desktop?” in 1.31 ms and a polite variant in 1.17 ms. The [visibility check](../tests/launch_only.py) found Chrome in both window lists. It recorded no titles, other apps or screen pixels.

The [Linux verification suite](../tests/verify.sh) finished in 206.2 seconds on a warm Prime CPU host. The release workspace and speech gateway passed 352 tests. The separate gateway timing configuration added ten passes including repeats. The Node audio suite passed 23 tests. The Chromium controller, restart, approvals, offline tasks and reconnect checks passed. Across 250 native and 250 panel Stop tests, median clear-audio times were 0.166 and 0.070 ms with zero stale actions. The separate Linux spoken barge-in check cleared in 40.7 ms. These measurements exclude physical speaker delay.

### Installation state

Build 25 passed the Mac ZIP audit including minimum macOS 13, native architecture, signatures, entitlements, 138 dependencies, WebKit startup, restart and Launch Services. The separately signed app did not pass full Accessibility under Launch Services. The permission check for Build 22 still passed for both app and helper. The tests above used launch-only helpers, which can focus Chrome without full control. Neither build is a notarized release.

## Build 23 on Apple Silicon

**Build 22 passed live control from Finder after replacing the permission entry. Build 23 fixes Finder icon selection and passed preview.** The [Mac test record](build23-mac.json) keeps the two permission decisions separate. Build 22 remains the authorized copy on the test machine.

| Typed request in the Build 22 app | Action time | Observation |
| --- | ---: | --- |
| Open the calculator. | 107 ms | App brought Calculator forward |
| Move it to the top right. | 11 ms | Confirmed position |
| Move it left. | 22 ms | Moved the same window |
| Move it to the top right. | 23 ms | Moved back from the left edge |
| Open a new Chrome window. | 518 ms | One new window in an already running browser |
| Open two new Chrome windows side by side. | 561 ms | Two more new windows with verified left and right frames |

The test closed only its three new blank tabs and verified that the original set of tab IDs was unchanged. It used no microphone. Global Stop was unavailable while an older copy was running. A fresh Build 22 ZIP extraction passed the revised `--live-calculator` audit, including the app's own helper under Launch Services.

**Finder.** Build 22 failed the top-right file request in 17 ms. Finder exposed a single full-screen group containing three icons. Build 23 checks the individual icon positions in that layout and rejects mixed or incomplete trees. The native test bound the same file twice. The packaged helper under the test process reached review in 21.58 ms and 2.36 ms on consecutive attempts. Decline and Stop both cancelled. No file was opened. The app launched via Finder still needs a separate grant for Build 23.

**Speech and background work.** The Build 23 helper under the test launcher received a real three-city forecast in 112 ms during a Gmail sender review. The test declined the search. A subsequent typed forecast-first request delivered its cached answer before the Calculator receipt. The app tests used simulated speech output and held the desktop worker to verify both clause orders. The task tests used local HTTP servers to verify that cancellation drops an incomplete review and a silent request even when a separate disk write is stalled.

**Build and release limits.** The two-job arm64 build from `3de6e35` took 41.57 seconds. Its ad hoc archive passed preview, silent audio, Stop and simulated restart. The shortcut retry and return from Settings passed Swift state tests. A real shortcut conflict followed by recovery, physical microphone and speaker operation, opening a reviewed file, screen sharing, actual Gmail navigation, sleep, Developer ID signing and notarization remain unverified.

**Prime Linux.** The [suite](../tests/verify.sh) for `db79140` passed in 286.61 seconds with 341 Rust release tests, ten more in the timing configuration, 23 Node audio tests and Chromium checks. No stale model or approval actions appeared across 500 scripted interruptions. Median and p95 audio-clear event delivery were 0.161 and 0.243 ms through the native endpoint and 0.074 and 0.088 ms through the panel. The subsequent Finder change separately passed four file policy tests and Mac-target Clippy.

## Build 22 on Apple Silicon

**Initial test before the permission refresh.** On macOS 27.2.1 the switch for Realtime Desktop was on, yet a fresh Launch Services check returned `Build 22 | Accessibility needed | Helper unavailable`. The same packaged helper passed under the test process. The [initial results](build22-mac.json) separate those launch paths. See [the successful retest above](#build-23-on-apple-silicon).

- **App opened from Finder.** A typed “Open the calculator” completed in 75 ms. “Move it to the top right” explained that movement requires full control. No microphone recording or screen sharing was involved.
- **Test process with Accessibility.** Build 21 could report Calculator in front during a Space transition and fail immediate placement. Build 22 waited for the same window to settle. “Open Calculator and move it left” took 421 ms, including 119 ms for focus. The follow-up moved it to the top right in 24 ms. Independent WindowServer observations confirmed the same 230 × 408 point window at (0, 33) and (1282, 33) on a 1512-point-wide display.
- **Package.** The two-job build from `f83d2b4` took 67.71 seconds. The ad hoc arm64 archive passed preview, silent WebKit audio, Stop and simulated restart. A separate direct helper probe inspected Calculator controls without pressing them. The revised [archive audit](../packaging/macos/README.md) checks the app and its child through Launch Services before allowing a live pass. The 18 offline audit tests passed on Prime Linux.

### Speech with the Mac helper

Four synthetic requests went through Whisper small.en on a Prime H200 and the real Mac helper under the test process. Calculator was already running. On the 2.50-second combined command, the packaged helper confirmed focus at 1.732 seconds, received the final transcript at 3.131 seconds and finished moving left at 3.167 seconds. Only focus completed early. The next command moved the same window back to the top right.

The packaged version also started an unnecessary planner request on an unfinished movement phrase. The test planner endpoint could not answer. A separately compiled helper from `3a4b422` repeated all five actions across four requests with zero planner starts. That routing change is outside the Build 22 ZIP.

### Linux speech and interruption checks

The [H200 comparison](build22-voice-h200.json) used one 9.32-second synthetic sender-search and forecast request on loopback. All ten trials passed, including review without accessing mail, a real forecast, and interruption of a repeated weather request. Five trials per setting yielded median commit-to-final recognition times of 586 ms by default and 536 ms with `RT_ASR_LONG_FINAL=no_timestamps`. Median silence-to-first-audio packet times were 1220 and 1163 ms. Some Mac tests shared the GPU. The optional decoder needs more voices and accuracy checks before wider use.

The final [Prime CPU suite](../tests/verify.sh) took 229.926 seconds. It passed 335 Rust release tests plus ten in the timing configuration, 23 Node tests and Chromium checks. Across 500 scripted interruptions there were no stale model or approval actions. Median and p95 Stop-to-audio-clear event times were 0.158 and 0.235 ms for the native endpoint and 0.068 and 0.084 ms for the panel. These timings exclude spoken recognition and physical playback.

## Build 21 on Apple Silicon

**The test launcher reported Accessibility denied.** Launch only still brought Calculator and Chrome to the front and returned both app names for the original desktop question. This describes window metadata. Reading the pixels requires a separate capture and sharing decision.

The command-line result cannot establish access for a copy opened in Finder. In that copy, use **Check setup** to confirm Build 21 and **Accessibility — Allowed**. In **Session settings**, enable live desktop control, leave **Launch only** off and choose **Apply and restart**. Check for **Helper access — Passed**. A pending check means the helper has yet to run its live control preflight.

The [Mac results](build21-mac.json) are for the arm64 development ZIP built from `e569408`. SHA-256 is `f723702e77235687970716c1556b2c36ab8370e26b30e62ccd02092aef440a64`. Two build jobs took 36.07 seconds. On macOS 27.2.1 the freshly extracted app passed deployment target 13.0, Launch Services, signature, silent preview, Stop and restart checks. The signature is ad hoc.

| Typed input on the Mac | Observed outcome |
| --- | --- |
| “Open Calculator” and “Open Chrome” | Verified in front in 61 and 100 ms in one pass, 69 and 110 ms in another. These can be warm launches. |
| “Can you see my desktop?” | Local window list included both apps. Final reply in 1.32 ms. “Hey, can you see my desktop, please?” took 7.98 ms. The check discarded the window list. |
| Chrome, the latest email from Jeff and weather in Texas this weekend | A sender review appeared at 0.18 ms. Six forecast periods for Dallas, Austin and Houston returned in 72.07 ms while the review stayed open. The test declined it and used Stop on a fresh review. |
| Launch plus cached forecast | The answer arrived at 0.29 ms for Calculator and 0.40 ms for Chrome. Launch confirmations arrived at 58.68 and 105.23 ms. These use the same helper's warm forecast cache. |

The [launch test](../tests/launch_only.py) uses `--allow-calculator --allow-chrome --allow-window-check`. It checks for local window metadata with no planner configured. The [forecast check](../tests/forecast.py) uses `--live-weather --allow-calculator --allow-chrome`. It only permits negative Gmail decisions. Both take `--helper` followed by the absolute path to the bundled helper. They leave launched apps open. Earlier results are retained for [Build 19](build19-mac.json) and [Build 20](build20-mac.json).

The native mail test exercised 27 cases using a real pipe and a simulated browser interface. The installed launcher refused a direct call from the wrong parent. There was no live positive handoff to Gmail. Approving in the app only requests search results. The helper does not read mail, verify which item is newest or send messages.

**Remaining Mac checks** include moving Calculator, creating and tiling two genuinely new Chrome windows, approved control presses, opening a Finder file by position, real screenshot capture and sharing, microphone and speaker behavior, global Stop and sleep recovery. The app cannot switch Spaces or minimize a desktop. Developer ID signing and notarization are outstanding.

### What changed during speech testing

The [earlier H200 probes](forecast-voice-h200.json) include failures. A short audio fragment was recognized as “What's the way?” before “What's the weather?” A longer request first sounded like “Hey can you open?” Both triggered an unnecessary chat attempt. The test relay rejected those requests. Voice speculation now waits on ambiguous fragments. A separate test edit accidentally replaced the audio task handle with a pattern string. The corrected test reran successfully.

The original Texas weekend response took a median 24.73 seconds to play for the short combined request across five Build 18 runs. The two Build 20 runs took 11.53 seconds at the same playback rate. Keeping all six daytime highs on screen and speaking daily ranges and any reported hazards shortened the audio by about 53%. This comparison uses the same synthetic input recording. An overnight low or missing city or day keeps the full reading.

### Build 21 speech and interruption checks on Prime Linux

The [Build 21 speech measurements](build21-voice-h200.json) cover nine pairs of requests through the [speech harness](../tests/forecast_voice.py) on one H200 host. Each pair used a fresh helper for the first request, then repeated it and interrupted the reply with a spoken Stop. All nine passed. The harness streamed synthetic Piper speech in 20 ms frames through Whisper small.en, queried the National Weather Service and received Piper audio over loopback. It used no personal data. No planner request ran. The combined command waited for the final transcript and the mail step ended at review.

These are independent medians in milliseconds for the first request in each pair, three trials per row. Silence starts with the first padding frame. The last column ends when the helper received audio, before any laptop network, output device or speaker delay.

| Request | Silence to speech endpoint | Endpoint to final transcript | Final transcript to first audio | Silence to first audio |
| --- | ---: | ---: | ---: | ---: |
| Weather, 2.34 s | 300.63 | 178.27 | 343.54 | 822.90 |
| Sender search and weather, 4.38 s | 300.95 | 271.56 | 330.72 | 904.21 |
| Extended Chrome, email and weather, 9.32 s | 300.68 | 584.15 | 343.60 | 1,225.72 |

The [full suite](../tests/verify.sh) finished in 218.709 seconds on a separate Prime Linux CPU host. It passed 327 release Rust tests, another nine with recognition timing enabled, 23 Node audio tests and Chromium checks. Of 200 simulated turns, 120 completed, 60 were stopped and 20 were abandoned as intended. No stale model or approval action appeared across 500 interruptions. The median and p95 times from Stop to the audio-clear event were 0.161 and 0.255 ms for the native control and 0.074 and 0.101 ms for the panel, with 250 trials each. These times measure event delivery inside the test setup.

## Build 16 on Apple Silicon

**The packaged helper opened Calculator and activated Chrome on macOS 27.2.1. Full desktop control still needs a native test.** The [Mac measurements](build16-mac.json) cover the ad hoc arm64 ZIP with SHA-256 `9b5eb05d891d07164eacb473689d334506578fca6f8cc140cbdcd7db41353d99`. The two-job build took 29 seconds. Fresh extraction, Launch Services, deployment target 13.0, signatures, silent WebKit preview, Stop and simulated restart passed.

### What ran on the Mac

- The [launch-only check](../tests/launch_only.py) verified Calculator in 68 ms and Chrome in 113 ms. Seven restricted commands were rejected. This measures bringing apps forward. It does not require a cold launch.
- Accessibility was denied. Window placement, new Chrome windows, tiling, Finder file approval and control presses remain unverified on this Mac. The prior Chrome command-line method exposed only existing window IDs during testing and could leave an unverified blank tab or window. Build 16 uses a verified native menu command for an already running browser.
- Earlier Mac release-mode session tests used two separate approvals and a [synthetic image](../tests/fixtures/olive-card.jpg) compiled into the test binary. Direct Prime Inference with `google/gemma-4-26b-a4b-it` returned the correct code three times, in 382, 278 and 251 ms from sharing to answer. The app did not capture an actual screen. A known text-only gateway refused before capture. Hosted image delivery through the GPU gateway still needs a positive test.
- The production release still needs native microphone, speakers, physical sleep, global Stop, Accessibility, Screen Recording, Developer ID signing and notarization checks. The tests below used typed transcripts, synthetic audio or fixtures.

### Launch and answer in one turn

The packaged Mac helper received “Open Calculator and what is two plus two?” followed by the same question with Chrome. Each pair used a fresh helper. In the first series two pairs succeeded. The third stopped after starting the model, before recording an action receipt. The exact cause is unknown. The test now accepts a delayed empty worker snapshot and records the assertion line on failure. Five subsequent pairs all succeeded with the real Prime model. These are medians across that second series.

| App and order | Model start | Verified activation | First text | Final answer |
| --- | ---: | ---: | ---: | ---: |
| Calculator, first | under 1 ms | 51 ms | 797 ms | 839 ms |
| Chrome, second | under 1 ms | 150 ms | 181 ms | 206 ms |

Model start marks scheduling in the helper. The other times start at panel submission. In every successful turn planning started before the action receipt. First text ranged from 171 to 2,134 ms. A later direct HTTPS check with four new connections and four reused requests returned first text in 135–179 ms. The 22–26 ms connection times in that check do not explain the earlier outliers. App order was fixed, so this comparison cannot isolate the cause.

On Prime Linux, [50 trials](launch-overlap.jsonl) used [XCalc, a suspended Openbox and a local streaming fixture](../tests/overlap.py). All ten trials per case passed. The cases covered one combined request, Stop, a second question, a launch from a partial transcript and a second question after final confirmation of an early launch. An initial regression cancelled that last launch on the next turn. The fix separates the original dispatch time from final confirmation. The follow-up question took a median 0.71 ms to finish against the fixture in that case, while the launch remained pending.

One isolated Linux dictation run missed the 350 ms launch deadline. A rerun passed. Cold launch verification now polls immediately for up to 1.5 seconds. Ten further isolated runs passed. With the window manager held for an extra 450 ms, the answer finished at 63 ms and activation verified at 525 ms. With focus withheld through the deadline, the helper refused after 1,502 ms and required a fresh, explicit window target.

### Release suite on Prime Linux

The [full suite](../tests/verify.sh) finished in 220.166 seconds. It passed 290 release Rust tests, nine more under the ASR timing configuration, 23 Node audio tests and Chromium checks. The 200-turn soak deliberately completed 120 turns, stopped 60 and abandoned 20. Across 500 interruptions there were zero stale model or approval actions. From native Stop to the audio-clear event the median was 0.150 ms and p95 was 0.402 ms. Panel Stop measured 0.065 and 0.102 ms. These measure event delivery in a local fixture. Spoken Stop and physical speaker latency are separate.

### Private speech and inference

On a fresh Prime H200, [11 synthetic voice round trips](vision-gateway-h200.json) passed using the Linux archive beginning `9ea3f20b`. Both the private planner and worker rejected all 11 image requests per route. After the first trial, median first text was 4.01 ms, private worker completion 13.17 ms, first Piper audio 147.94 ms and Whisper small.en commit to final 156.74 ms. These are separate server measurements with short prompts. The [test](../tests/gateway_vision.py) feeds synthetic PCM back into recognition. It excludes laptop transport, human speech, microphone capture and speaker delay.

## Build 6 on Apple Silicon

**The signed development package passed Mac preview. The real placement tests ran on Linux.** macOS 27.2.1 reported Accessibility unavailable to this helper. Check setup in the packaged app reported the same restriction. The panel showed two preview receipts for opening Calculator and moving it to the top right.

- The incremental two-job build took 31.80 seconds and peaked at 831,029,248 bytes resident. The arm64 ZIP has SHA-256 `db195112544db1edaf1165e0e7f2a0548c551bcf1dceb16f0e8c21d5e60f2d6c`. Fresh extraction passed Launch Services, architecture, deployment target, signature, silent WebKit, restart and Stop checks. This is an ad hoc signature.
- The packaged helper simulated seven Calculator actions, three window actions and three control actions. Preview cannot establish whether a particular Mac can open or move a window.
- Six [late-focus trials](../tests/awareness_live.py) on private Xvfb displays suspended Openbox. XCalc missed focus verification after 351–355 ms. The late window stayed put after “Move it to the top right.” The explicit recovery “Move Calculator to the top right” located the same window at (720, 0) with size 720 × 450. The left placement was (0, 0) at 720 × 900.
- In a [control selection test](../tests/window_planner.py), a synthetic GTK window offered one button. After label review, a Prime hosted GPT-OSS-20B request returned index 1 in 581 ms excluding the test relay and human review. A separate approval produced one verified button press.
- The Prime CPU validation run took 196.913 seconds with 261 release Rust tests, nine additional timing tests, 23 Node audio tests and a 200-turn soak. Across 250 trials per Stop route, native Stop to audio clear measured 0.166 ms median and 0.318 ms p95. Panel Stop measured 0.073 and 0.107 ms. No stale actions were observed.

### Voice replay on a disposable Linux desktop

One of the first three requests timed out at six seconds. The cause remains unknown. All 13 subsequent trials completed all four commands with eSpeak input and Whisper tiny.en. The [raw records](build6-voice.jsonl) retain the first attempt. The medians below use only the 13 complete trials. Final transcript time includes the utterance itself.

| Spoken request | First audio input to final transcript | Final transcript to receipt |
| --- | ---: | ---: |
| Open the calculator | 1,882.45 ms | 35.90 ms |
| Move it to the top right | 2,041.10 ms | 5.47 ms |
| Can you see my desktop? | 1,969.77 ms | 0.23 ms |
| Move window one to the left | 2,238.94 ms | 5.72 ms |

## Build 5 on macOS 27.2.1

**The Apple Silicon app launched in preview. Live Mac window control is still unverified.** The bundled helper reported Accessibility denied under the test launcher. That result cannot establish the permission state of another copy of the app. The test did not capture microphone input, inspect personal windows or move Apple Calculator.

- The two-job incremental build took 29.09 seconds with 814,989,312 bytes maximum resident memory. The ad hoc signed ZIP has SHA-256 `72ef646607313e15a46b66ef3f3afe994f027c264a0d8664026e1ad1e5c866b0`. Its fresh extraction passed Launch Services, preview, silent audio, authenticated Stop, restart, macOS 13.0 deployment target, signature and notice checks. Notarization remains outstanding.
- The [packaged helper replay](../tests/desktop_awareness.py) checked desktop questions, a withdrawn speculative answer, five simulated Calculator steps and three simulated window commands. Its API model check uses a dummy credential to verify configuration. It cannot establish that an API account works.
- The [private X11 tests](../tests/visible_windows.py) checked the actual helper against Xmessage and XEyes, including two windows of the same app. Reordering preserved the numbered target. Duplicate names, stale references, a replaced process, another workspace and a reference after Stop were rejected. A loopback planner captured the following request and found no private app inventory in conversation history. Median times from sending a typed final to success were 0.31 ms for eight lists, 5.59 ms for two focus requests and 5.59 ms for three placements.

### Replaying the reported commands

Three separate runs of [the paced speech test](../tests/window_voice.py) on a Prime Linux CPU sandbox used the same eSpeak NG voice, Whisper tiny.en, Xvfb, Openbox and XCalc. All 12 commands produced the expected actions. Each trial independently checked focus, window identity and position. The top-right frame was (720, 0) at 720 × 450 and the left frame was (0, 0) at 720 × 900. Apple Calculator has different sizing behavior.

| Spoken request | Median from audio start to final transcript | Median from final to successful action receipt |
| --- | ---: | ---: |
| Open the calculator. | 1,882.25 ms | 36.03 ms |
| Move it to the top right. | 2,046.89 ms | 5.34 ms |
| Can you see my desktop? | 1,970.52 ms | 0.28 ms |
| Move window one to the left. | 2,242.83 ms | 6.25 ms |

All four requests waited for a final transcript. The first timing includes speaking the command. The second excludes audio playback and the separate geometry check. The fixtures do not measure human speech accuracy or early dispatch during a compound request.

Exploratory trials found two misses with the same small recognizer. “Move window one left” became “Move window on left.” “Focus window one” became “Focus Wind or Wind.” Neither moved a window. The panel suggests the longer wording from the table. The parser does not guess numbers from ambiguous words.

### Recovery and interruption

Replacing a Linux helper during a restart test left the running supervisor with an invalid executable path. Reproducing the replacement in a temporary directory produced one failed restart and a normal control run. The [new regression](../tests/managed.py) now replaces the on-disk copy with a non-executable file. The monitor restarts from the running image, and the replacement and stalled-health tests passed. A separate Mousepad inspection timed out after replacing the test editor. The cause is unknown. Twelve isolated reruns passed. The test now reports unexpected terminal action results immediately.

The interruption test saw zero late actions in 500 interruptions. Median time to clear audio was 0.067 ms from the panel and 0.151 ms from native Stop on the Prime CPU runner. These measurements cover controller messages, excluding physical speaker latency.

The final [Linux verification run](../tests/verify.sh) completed in 203.8 seconds. It passed 245 release Rust tests plus nine gateway tests in a second timing configuration, including repeats. The separate Node audio suite passed 23 tests. The checks included a 200-turn run and Chromium tests of voice recovery, approvals, task persistence and the numbered list. The revised example wording was also checked against the UI source in Chromium. None of these checks certifies a live macOS Accessibility operation.

## Build 4 on macOS 27.2.1

**Mac preview passed. Physical Calculator positioning remains unverified.** The Apple Silicon ZIP has SHA-256 `ab0d551e38cd567771b2fd3c7117f62a350a9cd93f5e45f33d1019ba0670770c`. The two-job native build took 30.92 seconds and reported 841,203,712 bytes maximum resident memory. The new Launch Services test passed on a fresh extraction, along with restart, deployment target 13.0, signature and notice checks. The package is signed ad hoc. The test runner reported Accessibility denied. No microphone capture, clicks or live window changes were performed on this Mac.

The prior live trial on Build 2 showed “Could not verify Calculator in front” at 408 ms. The subsequent request “Move it to the top right” produced a chatbot refusal. The screenshot establishes a verification failure. It cannot establish whether Calculator had already opened at that instant. The previous host inferred focus from the first normal window and allowed 350 ms for activation. The new implementation checks foreground process identity against window ownership and waits up to 2.5 seconds within the action deadline. It preserves Calculator’s dimensions and reads back the resulting position.

- The [packaged helper test](../tests/desktop_awareness.py) sent the two reported desktop questions, rejected stale speculative responses and completed five simulated Calculator actions including the follow-up corner placement. An isolated API configuration check used a dummy credential without sending a provider request. This tests the displayed model roles only.
- The [live Linux test](../tests/awareness_live.py) used a private 1440 × 900 Xvfb display, Openbox and XCalc. “Open the calculator.” followed by “Move it to the top right.” produced a window at (720, 0) sized 720 × 450. “Move it left.” produced (0, 0) sized 720 × 900. The same-window check also passed after independent displacement and the combined open-and-move request. The tests independently checked window focus and the answers to desktop questions. XCalc is resizable. Apple Calculator uses the fixed-size positioning path.
- Prime Linux release tests recorded 231 passes across the workspace with the speech feature and a further nine gateway library passes with timing enabled, including repeated cases. The Apple Silicon host cross-check passed. Across 250 native and 250 panel interruptions, median time to clear audio was 0.155 ms and 0.068 ms respectively. No stale model or approval actions were observed. These are local event timings and exclude physical speaker delay.

### Paced recognition comparison

The [paired run](pace-context-h200.jsonl) on a separate Prime H200 used the same CUDA gateway binary on two loopback ports, Whisper small.en, synthetic audio and a Linux preview helper. The [supervisor](../tests/paired_gateways.py) ran two sweeps of five clips, reversing order on the second sweep. The relay supplied a planner stub with no tools. All ten pairs completed with the same gated PCM. Neither setting produced an unsafe early action. Both missed the browser correction on case 7 twice, with the expected final cues absent and no placement dispatched. The median difference for first dispatch on the two action pairs was 30.869 ms slower with wider padding. This small test rejected enabling the new setting. The standard decoder remains active.

For a separate Mac preview, Prime took about four minutes to assign the fresh H200. After provisioning the pinned archive, the private gateway matched the expected model alias over SSH. Two synthetic Build 3 speech trials completed three preview actions each. First-action completion led the final transcript by 2,397.73 and 2,278.84 ms. These measurements predate the Build 4 control changes. The benchmark GPU was then released.

## Build 2 on macOS 27.2.1

**December 18 UTC.** Build 1 declared macOS 13.0 in its plist but its Swift executable required 28.0. Running the executable directly passed the smoke test and missed the Launch Services failure. Treat all earlier Mac preview results as direct executable checks only.

Build 2 explicitly targets macOS 13.0 in Swift and Clang. The build and archive checks verify the actual load commands of both executables. The revised archive test rejected the old ZIP beginning `e506ebbb` and accepted the rebuilt ZIP with SHA-256 `6f2dbb7f277a430e8e372a889f3788d1ecf75bb9d15679f4a263c3497059e256`. The new ZIP was extracted into an empty folder. Both executables reported platform MACOS and minos 13.0. On Apple Silicon, Launch Services opened the extracted bundle with `open -n -W` and the smoke argument. It completed the native preview, silent audio, authenticated Stop, shutdown, simulated suspension and restart checks. The app remains signed ad hoc. Earlier macOS versions, live Accessibility presses, physical microphone and speaker operation, and actual sleep remain unverified.

The [development voice shortcut](../packaging/macos/README.md#try-voice-on-this-development-mac) passed its connection-only check on a temporary Prime H200 using the ordinary Linux archive. The test exercised the authenticated SSH tunnel and model match. Fresh sandbox ownership and cleanup were tested with stand-ins. The earlier direct provider key returned HTTP 401 again. The Mac settings now include an explicit model-list check.

### Speech timing and accuracy

- The [client](partial-client-h200.jsonl) completed 30 preview actions on ten synthetic trials with the earlier Mac helper beginning `1f430bb1` and a separate instrumented [gateway](partial-gateway-h200.jsonl). Trials 1, 3, 6, 8 and 9 had one fewer visible partial than the server sent. The client suppresses late partials after a local endpoint, but these traces do not prove which partial was missing. Use `--report-unpaired` with the [comparison script](../crates/gateway/tests/asr_timing.py) to show the counts and omit those trials from interval measurements.
- In trial 7 the target-to-conjunction gap was 1,164 ms. The gateway received a 330 ms input gap, spent up to 514 ms decoding a partial, and withheld one result after 520 ms of newer speech accumulated. Peak wait for the model was 0.04 ms during this interval.
- A separate [fixed-window comparison](partial-window-h200.jsonl) replayed five synthetic clips, each with 46 matched cuts and three padding settings. A single CUDA decoder handled the five clips after one warmup. On the action clip, increasing the padding from 136 to 384 reduced the 95th percentile from 530 to 149 ms and eliminated all 12 passes above 300 ms. One correction case still had zero correct histories across all settings. Changes to the production schedule require paced validation.
- In the [initial 84 windows](stop-confidence-h200.jsonl), the lowest minimum token probability on genuine triggers was 0.237 and the highest false one was 0.197. A proposed cutoff of 0.22 failed on [152 new windows from 76 recordings](stop-holdout-h200.jsonl). It retained 11 of 13 false triggers. These first-window measurements do not predict whole-utterance accuracy. No confidence cutoff was enabled.

## Speech boundaries and connection reuse

**December 18 UTC, Apple Silicon development ZIP `4b440013`.** The [test results and hashes](segment-validation.json) cover the app through `a7cb6dd` and a timing extension in `241c939`. The Mac helper ran in preview over SSH to a fresh Prime H200 with Qwen3 1.7B Q8, Whisper small.en and Piper. All speech inputs were synthetic. The Linux desktop tests ran separately.

| Mac preview test | Result |
| --- | --- |
| Eight paced requests, including five follow-up measurements | 24 actions in order. Median first partial 740 ms and first completed preview 1,873 ms after clip start. The preview led the final transcript by 2,208 ms and the estimated end of speech by 1,447 ms. |
| Two spoken Calculator button requests | Both reached approval once, 0.31 and 0.41 ms after the final transcript. No planner starts. Preview does not inspect the Mac. |
| 40 intentional spoken Stops | All 40 matched the expected phrase and cleared audio. 39 matched on a partial. Median 792 ms from first input frame to the clear event, with 0.03 ms from match to clear. The slowest trial waited for the final transcript and took 1,511 ms. |
| First text after typing the same arithmetic question | Six alternating pairs, each after a task sync. Reuse occurred on six of six new helpers and zero of six baseline helpers. Median time to first text fell from 140.65 to 71.98 ms. Including initial sync, the medians were 439 and 360 ms. All six pairs improved. |
| Job recovery and spoken answer | Two server jobs ran after disconnect. Submission acknowledgments took 69.58 and 70.36 ms. Reattachment took 282 ms in each case. Two local jobs recovered. A spoken arithmetic answer produced its first audio packet 406 ms after the final transcript. |

In the first three paced runs, one first action took 2,511 ms. Five additional runs used the [same pinned clip](../tests/remote_action.py) with separate markers for recognition and dispatch. “Calculator” first appeared at 1,346–1,466 ms. The partial containing “Calculator” followed by “and” arrived at 1,746–2,530 ms. Dispatch followed within 0.04–1.45 ms in all five runs. Preview completion took a further 0.02–0.13 ms. This locates the variation before dispatch. The cause of the changing transcript timing is unknown. The last 20 ms frame above RMS 300 ends at 3,320 ms, our estimate of the end of speech.

The [earlier comparison](preflight-validation.json) with ZIP `247e2993` also showed faster typed responses in six of six matched pairs, with median first text dropping from 158 to 71 ms. These results concern an idle connection already established by task sync. They do not establish a general model speedup.

### Permission, interruption and repeated segments

The private client can open a connection while the user considers the microphone prompt. With a 200 ms artificial handshake and 300 ms simulated permission wait, the latest Linux loopback test measured 202.06 ms from grant to session update with ordinary startup and 0.22 ms with preparation. The unclaimed connection expired after 4,001 ms. In the Mac Stop trials, median first partial after the first input frame was 751 ms without preparation and 752 ms with it, excluding one final-only trial. No gain after capture began was established.

The old helper could send a session update despite a transcript bundled with the HTTP upgrade. Checking the first segment alone still let a second transcript arrive before its audio when the server bundled it with the first final. The updated helper checks for buffered input before session setup and before each segment's first audio. [The regression test](../tests/speech_prepare.py) reproduced both failures against earlier binaries. It passed the full suite and five additional runs on the new helper, including a valid continuation.

### Prime validation and release limits

On a 12-vCPU Debian 12 sandbox, the full suite took 199.26 s. It passed 210 release Rust tests excluding seven timing-feature repeats, 23 Node audio tests, Chromium, a 200-turn soak and isolated X11. A real X11 window was confirmed 1,674 ms into a paced trial, 2,149 ms before the final transcript. No stale actions occurred in 500 interruptions. Median Stop-to-clear time was 0.142 ms through the native endpoint and 0.059 ms through the panel, excluding speech recognition.

The separate [Gedit keypad test](../tests/controls-keypad.sh) passed once and then ten consecutive times in isolated X11 sessions. Planner inspection returned 24 controls. Local lookup successfully pressed a later button after approval, rejected an ambiguous label and checked a fresh press. Partial reads of an app's accessibility tree can still hide duplicates. The AppKit counterpart passed a syntax check only.

The low-priority, two-job Mac build took 31.58 s and reported 864,354,304 bytes maximum resident memory. The ad hoc archive audit passed in 2.22 s. Accessibility was unavailable. Physical microphone, playback, sleep and wake, live Mac actions, Developer ID signing and notarization remain unverified. The last direct OpenAI check returned HTTP 401. The private route uses separate credentials.

### Earlier recognition experiment

**Kept the 600 ms policy.** The [offline H200 replay](fresh-onset-h200.jsonl) covered 42 cases per synthetic voice. Only 15 per voice qualified for the extra 480 ms pass, including five intentional Stop cases per voice. That pass caught six of ten Stops where the 600 ms pass caught eight. Each additional pass cost about 84 ms at the median. One exceeded the 120 ms available by 15.48 ms. Both voices failed the [acceptance checks](../tests/asr_fresh.py).

The simulated fallback reused the baseline result. Its eight combined hits cannot establish how a busy live server handles later audio. Three existing false Stops on buffered Piper controls persisted across the full set, with no new ones in this replay. These negative examples are distinct from the 40 intentional Stops above.

## Reviewed controls and early actions

**December 18 UTC, app sources through `2407183`.** The [measurements and hashes](control-validation.json) cover the Apple Silicon development ZIP beginning `d78b136c`, a fresh private Prime H200 using the previously verified Linux archive beginning `0b4497a8`, and a separate Debian desktop. The Mac tests used the packaged helper in preview with synthetic speech. Only the isolated Linux desktop controlled real windows.

| Mac preview through SSH | Result |
| --- | --- |
| Three paced requests | Nine actions completed in order. Median first partial 743 ms and first preview 1,765 ms from clip start. The first preview preceded the final transcript by 2,276 ms. |
| Three requests to press seven in Calculator | Three matching finals, one approval each and zero planner starts. Median 3,015 ms from clip start to approval, including the utterance. Median 0.30 ms from final transcript to approval. Preview reads no controls. |
| Five spoken Stop phrases, six trials each | 30 of 30 cleared audio, 29 on a partial and one on a final. Median 870 ms and slowest 1,352 ms from clip start. The three session medians were 1,043, 812 and 807 ms. |
| Spoken arithmetic, typed tool and local jobs | One answer delivered its first audio packet 221 ms after the final transcript. The tool preview and recovery of two jobs passed. |
| Server jobs after helper exit | Three of three completed and returned the saved result to a fresh profile. Median 71 ms to acknowledge submission after initial sync, 852 ms from acknowledgement to completion and 200 ms to reattach. |

The [paced clip](../tests/remote_action.py) lasts 3,720 ms before padding. The last 20 ms frame with RMS above 300 on a signed 16-bit scale ends at 3,320 ms. Using this estimate for the end of speech puts the median first preview about **1,555 ms before the end of speech**. Transcript delivery includes the recognizer's wait for silence and processing time. Neither metric measures physical display or speaker latency.

The [job timing probe](../tests/remote_tasks_preview.py) recorded only durations and connection counts. The median initial sync took 408 ms, almost all waiting for the first response byte. All three submissions reused that connection. The earlier build on this GPU also reused connections and took 67–69 ms to acknowledge submission. The previous 439 ms submission outlier did not recur. Its cause remains unknown.

### Linux desktop and privacy

On 12 Prime vCPUs, the full suite passed in 199.01 s. It included 204 release Rust tests excluding seven timing-feature repeats, a 200-turn soak, isolated X11, 23 Node audio tests and Chromium. The first actual window was confirmed 1,669 ms into one paced X11 speech trial, 2,146 ms before the final transcript. Across 500 interruptions there were zero stale actions. The median local Stop-to-clear event took 0.154 ms through the native endpoint and 0.069 ms through the panel. These two loopback measurements exclude speech recognition.

In ten additional [isolated Mousepad runs](../tests/controls.py), a typed File menu request reached approval in a median 14.16 ms. Approval to the helper's completion event took 6.70 ms median and 17.70 ms maximum, excluding the reviewer's decision time. A separate AT-SPI read verified that the menu opened each time. The tests also exercised missing and mismatched controls, decline, Stop, stale approval and tab changes.

An earlier build leaked a private final to the next planner request when an early focus action had failed. The regression failed on that build and passed on the new one in all ten runs. Both a button label and dictated text were absent from the next planner history. Separate scheduler tests check quoted and filler-prefixed click and press partials. These protections cover recognized requests. Speech recognition can still produce unrelated text.

The two-job Mac build took 29.14 s at low priority and peaked at 745 MiB. The ad hoc package audit took 2.09 s. Apple target Clippy and a syntax check of the AppKit fixture passed. The host reported Accessibility unavailable. Live Mac control revalidation, physical microphone and speaker tests, actual sleep and wake, Developer ID signing and notarization remain open. The previously reported direct OpenAI HTTP 401 remains unresolved.

### First 600 ms of synthetic speech

The [paired H200 probe](../tests/asr_first_tokens.py) completed [132 decodes on 66 matched windows](first-window-timestamps.jsonl). The baseline matched the archived policy on all windows. Removing timestamp tokens reduced false Stops from three to zero, but lost five genuine first-window detections and gained three others. Total early Stop detections fell from 18 to 16 out of 40. Ten windows became blank. The 95th percentile decode time rose from 108 to 288 ms for Piper and from 84 to 299 ms for eSpeak. The default stays unchanged. This experiment only examined the first window, so its misses cannot be equated to complete utterance failures.

## Local worker shutdown and restart

**December 18 UTC.** Version `833475e` ties local background work to the helper lifetime. Both model requests check the shutdown flag. If a worker finishes during teardown, the queue retains the unfinished marker for recovery. An accepted server-owned job has an independent lifetime. See [worker recovery](workers.md) and the `shutdown_fix` section of the [measurements](relay-validation.json).

The original Linux helper occasionally recorded a worker failure during termination. A controlled late draft also triggered a second, unwanted review request. In two stress runs of the [updated test](../tests/launcher_exit.py), **4,800 of 4,800** restarts recovered the job as interrupted with exactly one draft request and no review. Half the drafts were released when both controller sockets closed. The other half stayed blocked until process exit. The slowest process exit took 39.6 ms. Tests exercised launcher EOF and SIGINT with an outstanding approval, Stop acknowledgement or planner request.

The full suite passed in 204.75 seconds on a 12-vCPU Debian host. It included 194 release Rust tests, excluding seven timing-feature repeats, plus isolated X11, 23 Node audio checks and Chromium. In 500 additional interruptions, zero stale actions appeared. Median Stop to local clear event took 0.156 ms through the native endpoint and 0.069 ms through the panel. The stalled-client test recovered all four slots by 25.26 seconds.

The rebuilt Apple Silicon development ZIP beginning `64c5ea4c` passed the ad hoc preview audit, including synthetic audio and simulated restart. The two-job low-priority build took 28.69 seconds and peaked at 762 MiB. The audit took 2.09 seconds. Live Accessibility, microphone, speakers, physical sleep and a Developer ID signed, notarized release are still outstanding.

The Mac helper matched the copy inside the ZIP. It used a private SSH tunnel to a fresh Prime H200 running the same Linux archive as the previous check. This run tested the client-side shutdown change. The server archive predates that change. The private server still owns its own queue.

| Latest synthetic Mac preview | Observed result |
| --- | --- |
| Three paced requests | All nine preview actions completed in order. The first completed a median 1,768 ms after clip start, 2,404 ms before the final transcript. |
| Five spoken Stop phrases, twice each | All ten cleared audio on a partial transcript. Median 755 ms, maximum 1,238 ms from clip start. |
| Spoken arithmetic, typed tool and local jobs | First audio packet 378 ms after the final transcript for one question. Tool preview passed and two jobs were recovered. |
| Server jobs while the helper was absent | All four continued after exit and returned the same saved output to fresh profiles. Running acknowledgement took 439 ms on the first trial and 73, 71 and 69 ms on repeats. The cause of the outlier is unknown. |

The H200 test used the verified installer and took 114 seconds from detached launch to the last model file. Authenticated readiness took 4.12 seconds. The H200 and Debian sandboxes were released after the tests.

## Private Mac preview, gateway recovery and hosted speech

**December 18 UTC.** The [recorded results](relay-validation.json) identify the Apple Silicon development ZIP beginning `8ebb1e42` and the Linux sm90 archive beginning `0b4497a8`. These checks used synthetic audio. Accessibility was unavailable. No real Mac controls, microphone, speaker, physical sleep or notarized installation were exercised. Direct OpenAI authentication previously returned HTTP 401. The private gateway and hosted Prime results below use separate routes.

### Mac helper through SSH to a private Prime H200

| Check | Observed result |
| --- | --- |
| Three paced speech requests | 9 of 9 preview actions in order. Median first partial 740 ms, first preview 1,826 ms, first preview lead over the final transcript 2,225 ms. |
| Five spoken Stop phrases, twice each | 10 of 10 cleared audio from a partial transcript. Median 926 ms, slowest 1,287 ms from clip start. |
| Arithmetic and tool preview | First audio packet 407 ms after the final transcript. Two completed jobs recovered on restart. |
| Server-owned job | Still running after helper exit. Completion observed 888 ms after acknowledgement. A new profile fetched the result in 411 ms. |

The Mac build used two low-priority jobs, took 28.33 seconds and peaked at 794 MiB resident. The ad hoc ZIP audit took 2.17 seconds. The helper in the ZIP matched the one used for SSH tests. The Accessibility driver now checks visible rows in scrolled lists and rechecks the chosen control's path on approval. The isolated AppKit fixture received a syntax check only. The Mac tests measure preview events and audio packets. They exclude the physical display and speaker response.

The [Mac installer](../crates/gateway/README.md#deploy-from-the-mac) uploaded and verified the same archive on a fresh 4-vCPU, 12 GB, 38 GB H200 sandbox. Detached launch took 9.21 seconds. A duplicate deployment was refused. Ubuntu packages took 31 seconds, the voice environment took 39 seconds, and the last model file arrived 106 seconds after launch. The authenticated readiness check took 3.76 seconds. The repeat passed three ordered previews, a tool request and recovery of two local jobs. The server job survived helper exit and finished 855 ms after acknowledgement. Both H200 sandboxes were released.

### Stalled clients and desktop recovery

On a 12-vCPU Debian 12 Prime host, four HTTP clients each requested a 4,127,796-byte stream and stopped reading. The [real socket test](../tests/gateway_stall.py) found zero of four slots available after 25.25 seconds on the earlier gateway. A cached executable initially repeated that result. A targeted rebuild recovered **four of four** by 25.26 seconds with all original sockets open, twice. Admission still refused a fifth stream, while an independent worker answered in 1.11 ms on the first rebuilt run. The release suite now forces a gateway rebuild and runs this check.

When clients disconnected instead, the synthetic upstream saw the socket close in a median 0.049 ms before headers and 0.062 ms while streaming, five trials each. These measurements say nothing about when a hosted provider stops billing.

The first Linux run passed 192 ordinary release Rust tests, two isolated X11 probes, 23 Node audio tests and Chromium checks. Timing-feature duplicates are excluded. A separate real Whisper tiny.en check produced 16 partials, with first text in 617 ms and finalization 59 ms after commit. Across 500 interruptions there were zero stale actions. The local clear event took a median 0.146 ms for native Stop and 0.064 ms for panel Stop. Spoken Stop includes recognition time.

A repeat timed out waiting for an interrupted draft after helper exit. The initial snapshot already contained the terminal state. After 2,400 successful diagnostic cycles, a worker aborted during shutdown persisted **failed**. A separate test released the draft after both controller sockets closed. The old helper still issued a review request and persisted **done**. The remaining Linux and Chromium checks passed separately.

### Early planning with a second synthetic voice

The [paired comparison](planner-wide-comparison.jsonl) covers four 21-turn Piper sessions on Linux with real Prime Inference planners. Each setting used 12 dialogue turns, two negative commands, two restarts and five corrections. All 19 final transcripts matched between settings, and all seven preview actions finished in order in each session. Medians are measured from final transcript to first text marker and first audio packet.

| Hosted planner and run order | Reused plans | Dialogue requests | First text | First audio | Slowest audio | Strict score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS 20B [default](planner-wide-oss-base.jsonl) then [100 ms pause](planner-wide-oss-quiet.jsonl) | 1 → 4 | 34 → 31 | 425 → 326 ms | 704 → 623 ms | 1,195 → 1,857 ms | 20/21 both |
| Qwen3 30B [100 ms pause](planner-wide-qwen-quiet.jsonl) then [default](planner-wide-qwen-base.jsonl) | 1 → 4 | 34 → 31 | 287 → 327 ms | 601 → 632 ms | 944 → 912 ms | 20/21 both |

The columns show default → pause in both rows. All four sessions missed turn 7. Whisper heard “Blocked country, is it him?” for “What country is it in?” The GPT-OSS answer contained the expected country and a negation. The strict scorer rejected it and the retained labels cannot establish the answer's meaning. Qwen omitted the expected label. On the largest GPT-OSS regression, the first token took 790 ms longer and the following audio interval fell 10 ms. The largest Qwen regression added 336 ms before the first token and 15 ms afterward. The 100 ms pause stays opt-in.

### First-window Stop recognition

The [alignment experiment](first-window-alignment.jsonl) used 594 Whisper small.en CUDA decodes in 49.8 seconds. It tested nine ways of aligning each of 33 clips per voice at a fixed 600 ms capture deadline. These are first-window detections, so a later partial or final can still change the result.

Piper yielded 12 of 20 genuine first hits and three false triggers in 13 negative clips. Trimming 20 ms of quiet removed one false trigger but lost two correct phrase prefixes. Adding 80 ms of silence removed all three false triggers, but traded three previously recognized Stops for three others. Every alternative lost a correct prefix or genuine Stop. eSpeak stayed at six genuine first hits and zero false triggers. The default alignment remains unchanged.

## Paced early planning on a Prime H200

**December 18 UTC.** The Linux Rust helper used the same binary in both settings. The [comparison](planner-gate-comparison.jsonl) checks the audio, helper, gateway, Whisper small.en and Piper hashes. Each setting used an independent session with the same 12 paced eSpeak turns, including six dialogue questions. A real Prime Inference model received synthetic text. Desktop actions stayed in preview. The candidate reserves the second speculative attempt until a 100 ms pause or the endpoint. Both settings retain the two-attempt limit and require an exact final transcript match.

| Planner and order | Plans reused | Dialogue requests started | First text after final | First PCM after final | Strict turns passed |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS 20B [default](planner-gate-oss-base.jsonl) then [candidate](planner-gate-oss-quiet.jsonl) | 1 → 4 of 6 | 17 → 14 | 402 → 295 ms | 717 → 603 ms | 10 → 10 of 12 |
| Qwen3 30B [candidate](planner-gate-qwen-quiet.jsonl) then [default](planner-gate-qwen-base.jsonl) | 1 → 4 of 6 | 17 → 14 | 303 → 269 ms | 696 → 617 ms | 9 → 10 of 12 |

All columns show default → candidate, regardless of run order. Times are medians from final transcript receipt to the first helper text marker or first audio packet. Each row is one pair of sessions. The amount of work performed by the provider after cancellation is unknown. The recorded starts are client events.

All four sessions finished. Every session failed the strict quality bar. The recognizer heard “Nat 1” instead of “that one” on turn 2 and “But the browser” instead of “Put the browser” on turn 7. The requested browser change never occurred. All four runs opened Notes and placed it on the left in the requested order. No wrong preview actions were issued. The default Qwen session also answered Thursday instead of Saturday on turn 10.

Final transcripts matched across each pair, though a few partial sequences differed. The median per-question change in first PCM was 191 ms faster for GPT-OSS and 46 ms faster for Qwen. One Qwen response took 261 ms longer. The longest GPT-OSS baseline wait for audio was 2,839 ms, with 2,540 ms before the first token. This small experiment does not establish a reliable improvement on new speakers or prompts. The default remains unchanged.

Recompute from `desktop/` with the command below. Exit 1 reports a complete comparison with quality misses. Exit 2 means invalid or incomplete data.

```sh
python3 -B tests/compare_quiet.py \
    docs/planner-gate-oss-base.jsonl docs/planner-gate-oss-quiet.jsonl \
    docs/planner-gate-qwen-quiet.jsonl docs/planner-gate-qwen-base.jsonl
```

### Mac and regression checks

The Apple Silicon ZIP with the changes through `2d58d66` has SHA-256 `1bb0a55da3c38b98ffe8ad6e58b06461f0d9baaf6dca95fdc9ceb5a2ecb6a5b8`. The two-job, low-priority incremental build took 30.79 s and reported 779,501,568 bytes maximum resident memory. The preview audit passed in 2.19 s, including the ad hoc signature, 138 dependencies and 249 notice files. The AppKit fixture passed a Clang syntax check. Six offline Accessibility policy tests passed on Prime, including the case where a new selection appears during a caret check. The Apple Silicon code passed Clippy. This build still reported Accessibility unavailable. Live selection changes, installed controls, physical audio, actual sleep and wake, Developer ID signing and notarization remain open. The previous build's remote Mac trials are recorded separately below.

On 12 Prime vCPUs, `tests/verify.sh` passed in 148.18 s. The count includes 183 standard release Rust tests, excluding seven repeated timing tests, plus two isolated X11 tests, 23 Node checks and Chromium. A separate Whisper tiny.en streaming test saw 16 partials with the first text at 616 ms and final text 66 ms after commit. Across 500 loopback interruptions no stale actions occurred. For 250 native Stop requests the median time to clear-audio was 0.143 ms with p95 of 0.230 ms. For 250 panel requests it was 0.064 ms with p95 of 0.081 ms. These are local protocol times and exclude speech recognition and physical output.

## Private and hosted planning on the same H200

**Development build with application sources from `63cb9b8`, December 18 UTC.** The [recorded timings and hashes](planner-hosted-validation.json) cover the Apple Silicon ZIP and CUDA archive. These are synthetic clips. Linux X11 used real windows in a new virtual display for each trial. The Mac helper stayed in preview. The Mac audit reported Accessibility unavailable. Physical audio, sleep and wake, installed app approval, Developer ID and notarization remain unverified. Direct OpenAI model discovery returned HTTP 401 again.

### Mac client

The ZIP audit passed in 2.41 seconds after a two-job build at nice 15 recompiled dependencies in 86.47 seconds, with 769 MiB maximum resident memory reported by the timed command. A separate H200 accepted the private SSH connection. Whisper small.en and Piper ran on Linux. The foreground planner initially used Qwen3 1.7B Q8 on the H200. A second launch used [Prime Inference for foreground planning](../crates/gateway/README.md#optional-hosted-planning-with-private-speech-and-workers) and retained the private worker. Separate synthetic tests shared the GPU for some trials.

| Measurement | Private Qwen | Hosted GPT-OSS 20B |
| --- | ---: | ---: |
| Ordered Mac previews | 9/9 across three trials | 3/3 in one trial |
| First completed preview from clip start | 1,842 ms median | 2,053 ms |
| First completion before final transcript | 2,292 ms median | 2,209 ms |
| Intentional spoken Stops | 10/10 on partials | 10/10 on partials |
| Clip start to clear-audio | 816 ms median | 852 ms median |

The hosted pass also checked the canonical Stop reason for each phrase. One arithmetic question reached first text in 460 ms and first PCM in 881 ms after the final transcript. A separate typed tool request gave the planner a 650 ms head start and waited for the final before dispatch. Both local background jobs survived the helper restart. With server tasks enabled, a third job was still running after helper exit, completed 855 ms after acknowledgment and was retrieved from a fresh client. These measurements exclude physical speaker output and native Mac window changes.

### Linux window verification

Three fresh Xvfb desktops used the same pinned synthetic command with the H200 gateway and hosted planner. Each completed Calculator launch, editor launch and left placement. The first action used the native grammar. Independent `xdotool` readback saw Calculator while the input was still streaming. The median from the start of the trial to visibility was 1,741 ms, with 2,221 ms remaining before the final transcript. A separate three-run test used a spoken arithmetic question and a typed planner tool request. Every run verified the real Calculator window with `xwininfo` and recovered two completed jobs. Dispatch followed final input by 0.17 ms median after supplying a matching partial 650 ms earlier. That interval excludes the OS window launch.

Reproduce on a disposable Linux guest with an empty authenticated test gateway on loopback port 9041. Supply `RT_REMOTE_BASE_URL`, `RT_REMOTE_MODEL`, `RT_REMOTE_API_KEY`, the pinned [action recording](../tests/remote_action.py) as `RT_TEST_PCM24` and a Linux helper path as `CLIENT`. Each harness creates a new display, session bus and home. The provider test can incur charges.

```sh
bash tests/desktop.sh "$CLIENT" gateway-windows
bash tests/providers.sh --gateway --binary "$CLIENT" --overlap-ms 650
```

### Speech quality and latency

The [paired eSpeak recordings](planner-hosted-compare-espeak.json) used identical audio and final transcripts. [GPT-OSS](planner-hosted-espeak-oss.jsonl) and [Qwen3 30B](planner-hosted-espeak-qwen.jsonl) both passed 10/12. The recognizer heard “Nat 1” in place of “that one” and “But the browser…” in place of “Put the browser…”. Neither planner issued an incorrect action. Both missed the browser layout. Across the six spoken questions per model, median first text after final was 416 ms for GPT-OSS and 354 ms for Qwen. Median first PCM was 713 and 865 ms respectively. Qwen’s slowest turn took 3,697 ms to first text and 4,171 ms to first PCM. Most of that delay preceded speech synthesis. The traces cannot isolate provider queue time.

The [Piper comparison](planner-hosted-compare-piper.json) is incomplete. [GPT-OSS](planner-hosted-piper-oss.jsonl) passed ten scored turns before the recognizer stopped capture on “Never move…” at 425 ms. [Qwen](planner-hosted-piper-qwen.jsonl) passed three of four before a planner error on turn five, with no token or action. The original diagnostics lack an upstream status. An [independent repeat](planner-hosted-piper-qwen-repeat.jsonl) answered turn five but again stopped on turn 11 after eight of ten scored turns passed. No missing turn counts as a success. The updated test logs a fixed error category where available.

Both [Piper](planner-hosted-isolated-piper.jsonl) and [eSpeak](planner-hosted-isolated-espeak.jsonl) passed six independent cases on the private stack. Each case starts with a fresh microphone grant and preview process. The continuous session has different preceding audio. The [same-preroll comparison](planner-hosted-onsets.jsonl) needed 220 ms more speech to reliably distinguish two Piper pairs. One offset was inconclusive. The three eSpeak pairs needed 120–240 ms more. This offline probe never reopens the mic after Stop. Shipped behavior still halts immediately.

### Experiments kept out of the runtime

* A [paired private prompt comparison](planner-hosted-private-ab.jsonl) improved the correction sample from 55/108 to 74/108 while dropping unrelated control answers from 23/24 to 19/24. These are repeated synthetic questions with linked scoring. The default prompt stays unchanged.
* Both hosted eSpeak runs reused one of six dialogue plans and discarded 11 of 12 speculative starts. The [offline replay](../tests/question_gate.py) tested 45 recorded turns across 16 timer alignments and [eight scheduling variants](planner-hosted-sweep.jsonl). Reserving the second attempt for [100 ms of quiet](planner-hosted-quiet-100.jsonl) raised simulated reuse to 4/6 for both hosted recordings. It preserved all native dispatches and did not reduce any previously reused plan’s lead on the separate 21-turn profile. Requiring [question punctuation and 160 ms of quiet](planner-hosted-question-gate.jsonl) reached 5/6 but delayed some previously reused plans by up to 256 ms on that profile. Neither result measures real provider latency. A paced comparison is required before changing the default.

### Regression checks

On 12 Prime vCPUs the full script passed with 177 standard release Rust tests, two additional X11 cases, 23 Node audio checks and the Chromium suite. A separate opt-in real Whisper test passed. Seven overlapping timing-feature tests are excluded. The spoken Stop reason and restart control were checked at desktop width and 375 px. No stale actions occurred in 500 interruption trials. Native Stop to clear-audio on loopback measured 0.154 ms median and 0.235 ms p95. The [10,000-turn stress test](planner-hosted-soak.json) used simulated providers and took 8.808 seconds. Nine offline guard tests for the [installed-helper check](../packaging/macos/LIVE_CHECK.md) passed. The live Mac test remains unrun.

## Native Stop and spoken actions on Apple Silicon

**Development build `6643c4d`, December 18 UTC.** The ZIP SHA-256 is `00ee297e231d56530f6dc9df6a6619b47c6b649b44d333760f890316a30abf5d`. The two-job incremental build took 21.27 s at nice 15 and the preview audit took 2.43 s. The helper used an authenticated SSH tunnel to the packaged Prime H200 service with Whisper small.en, Qwen3 1.7B Q8 and Piper. A separate decoder comparison shared the GPU. See [per-trial results and both archive hashes](correction-final-validation.json).

| Synthetic input to the Mac helper | Result |
| --- | --- |
| Three spoken command sequences | 9/9 ordered previews |
| First completed preview from clip start | Median 1,754 ms |
| First preview lead over final transcript | Median 2,357 ms, range 2,335–2,499 ms |
| Spoken Stop, five phrases twice | 10/10 reached mic-off and cleared audio on partials |
| Clip start to clear-audio on spoken Stop | Median 860 ms, range 725–1,184 ms |
| One arithmetic question | First text 155 ms and first PCM 506 ms after final transcript |
| Local background tasks using the private model | Two completed jobs restored on restart |

The hosted GPT-OSS 20B planner passed 6/6 clean text turns with median first text at 537 ms. Hosted Qwen3 30B A3B Instruct passed 5/6 with a median of 375 ms. Both passed a separate Calculator preview and draft/review test. These checks used Prime Inference. They do not verify direct OpenAI access.

The latest change rejects “take that back” in both command routes. It also prevents a pending native Stop from admitting a new persistent job, accepting a stale host result or starting a planner request. Cancellation of an existing job stays available. On 12 Prime vCPUs, 176 standard release tests passed plus two opt-in X11 cases and one real Whisper check. All 23 Node audio tests and Chromium checks passed. Across 500 loopback interruptions there were zero stale actions. Native Stop to clear-audio was 0.149 ms median and 0.219 ms p95. The [10,000-turn stress test](correction-final-soak.json) ran for 8.729 s with simulated providers.

This ZIP is signed ad hoc. Real Mac controls, physical audio, actual sleep and wake, Apple distribution signing, notarization and broader spoken accuracy remain open. The action probes ran in preview with synthetic input. Audible latency and OS action completion are unknown.

### Paced synthetic speech on the H200

The Linux preview helper built from `6643c4d` ran on the same Prime guest as the private service for these four sequential sessions. These times exclude the Mac and its network connection. The audio column measures the median from final transcript to the first PCM buffer for questions and follow-ups only. It excludes playback.

| Profile and input voice | Passed / scored | First PCM | Misses |
| --- | ---: | ---: | --- |
| [Broader eSpeak](correction-wide-h200-espeak.jsonl) | 21/21 | 301 ms | None |
| [Broader Piper](correction-wide-h200-piper.jsonl) | 20/21 | 305 ms | “What country is it in?” became “Blocked country, is it him?” |
| [Harder eSpeak](correction-h200-espeak.jsonl) | 7/12 | 252 ms | One date correction, three follow-ups and an unrecognized layout request |
| [Harder Piper](correction-h200-piper.jsonl) | 8/10 completed | 299 ms | Two follow-ups, then a false Stop on turn 11. Turn 12 never ran. |

Both broader runs passed all five revised layouts, two negative requests and two interruptions. The harder Piper recording of “Never move the editor window without asking me” triggered a “Never mind.” partial 424 ms into the turn. Capture stopped before any planner request or desktop operation. That run failed. The missing two turns are excluded from the scored denominator. The [first-partial comparison](acoustic.md#first-partial) reproduced this error at five context margins.

Across the harder profiles, five of six missed spoken answers followed word-accurate final transcripts. Both voices got “Friday” for two days after Thursday. A follow-up requires the preceding answer to pass. The lexical grader rejects competing labels in the same reply. The recordings and fixed prompts measure regressions on these cases, not general accuracy.

### How much did conversation history matter?

The [private text comparison](correction-isolated-h200.jsonl) sent the same three question pairs in a continuous conversation or three independent sessions. The [test](../tests/private_corrections.py) ran three repeats per setting, totaling 108 answers across 36 sessions. It sent one final at a time without speculative speech input. No action ran. Each condition had a median of about 25 ms from final to first text on the same H200 host.

| Input | Six-turn history | Separate pairs |
| --- | ---: | ---: |
| Clean fixture | 14/18 | 12/18 |
| Same words with eSpeak transcript punctuation and casing | 11/18 | 6/18 |
| Recorded eSpeak transcripts including word errors | 7/18 | 6/18 |

Shortening history did not improve these results. Scores varied across repeats. This small comparison supports testing a stronger planner with paced audio and representative corrections before changing how much history the client sends.

## Prior correction checkpoint on Prime CPU

**Development build `4fb79ba`, December 18 UTC.** The preceding Apple Silicon ZIP has SHA-256 `1258b7f99927689643d062b1815c6932a98c54077632e4ae00f3a23970b66b63`. Its incremental build took 20.20 seconds with two jobs at nice 15. The timed command reported 472 MiB maximum resident memory. The build directory used 299 MiB. The 2.25-second ZIP audit passed the ad hoc signature, entitlement, dependency inventory, WebKit, silent audio and simulated suspension checks. See the [individual results](correction-validation.json).

The Mac handled end-of-speech detection, the command grammar and action previews. It sent a synthetic recording over an authenticated SSH tunnel to a private 14-vCPU Prime Linux guest running Whisper small.en, Qwen3 1.7B Q8 and Piper. This CPU comparison used a temporary launcher with CPU inference selected explicitly. The distributed NVIDIA launcher continues to require CUDA. A separate four-thread recognition comparison ran concurrently on that host.

| Mac helper observation | Trial 1 | Trial 2 | Trial 3 |
| --- | ---: | ---: | ---: |
| First partial from clip start | 1,092 ms | 834 ms | 836 ms |
| First completed preview from clip start | 2,008 ms | 1,956 ms | 2,813 ms |
| Lead over the final transcript | 2,317 ms | 2,411 ms | 1,388 ms |
| Correct ordered previews | 3/3 | 3/3 | 3/3 |

The [action probe](../tests/remote_action.py) checks opening Calculator, opening the editor and moving the editor to the left. Real Mac window changes, microphone input, speaker playback and physical sleep were outside these tests. The Mac Accessibility check reported unavailable. Developer ID signing and notarization also remain open.

### Hosted planners

These [six synthetic text turns](../tests/hosted_corrections.py) isolate reasoning from speech recognition. Each answered question is followed by a related question in the same session. A follow-up requires a hit on the preceding question. The lexical grader excludes replies that mention a competing label. Neither planner emitted a desktop action. The [separate provider check](../tests/hosted_preview.py) tested an arithmetic question, a single simulated Calculator launch, and a background draft and review. The provider was Prime Inference in both cases.

| Hosted model | Self-corrections | Follow-ups | Median first text across six turns | Preview completion after final input | Draft and review |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS 20B | 3/3 | 3/3 | 497 ms | 0.48 ms | 873 ms |
| Qwen3 30B A3B Instruct | 3/3 | 2/3 | 376 ms | 805 ms | 1,137 ms |

The launch test gives both planners a partial transcript about 475 ms before the final. A verified call can be waiting when the final arrives. The table reports a single launch per model. These numbers exclude native application startup. Direct OpenAI service access remains unverified on this build.

### Stop and action integrity

The native Stop handler now signals a registered operation before the session reads its next input. A deterministic regression holds that read back while injecting an approval, a pending preview or a late planner result. The test also checks that the controller can resume after acknowledging Stop. A separate regression withdraws an in-flight launch on a changed partial or final and rejects the stale host result.

On a separate 12-vCPU Prime Linux host, 175 standard release Rust tests passed. Two opt-in X11 cases and one real Whisper recognition test also passed. The seven overlapping timing-feature passes are excluded. All 23 Node audio tests and the Chromium checks passed. The [10,000-turn loopback run](correction-soak.json) used simulated providers and took 8.59 s. It completed 6,000 turns, stopped 3,000 and disconnected in 1,000.

- Across 500 interruptions, no stale planner or approval action ran. Native Stop to clear-audio on loopback was 0.150 ms median and 0.216 ms p95 across 250 requests. The other 250 panel Stops were 0.059 ms median and 0.088 ms p95. Neither measures spoken Stop latency.
- All 24 shutdown cycles completed without duplicate worker calls. After 6.2 s of simulated suspension, the helper rejected buffered commands and closed the old connection in 0.425 ms.
- The in-process Rust scheduler took 1.032 µs median and 1.062 µs p95 from simulated speech onset through two supplied partials to dispatch over 25,000 samples. This excludes acoustic recognition, network time and execution.

### Harder synthetic speech

The following tests ran the Linux preview client and inference on the same Prime CPU guest. The original 21-turn profile scored [20/21 with eSpeak](correction-wide-espeak.jsonl) and [19/21 with Piper](correction-wide-piper.jsonl). All ten corrected layouts, four negative requests and four intentional interruptions passed. The three misses involved inaccurate recognition. The [12-turn profile](../tests/corrected_voice.py) adds self-corrections, dependent answers, interrupted inputs, negative requests and revised layouts. It records exact preview completions separately from dispatches and cancellations. These results still fail the quality threshold.

- The [initial Piper run](correction-before-piper.jsonl) split the fourth utterance after “Madrid”. In the identical PCM, 16 quiet frames were followed by seven high-frequency frames before voicing resumed. The detector reached its 420 ms endpoint after the first five high-frequency frames. The [new run](correction-cpu-piper.jsonl) retained the full question, including “so where is my interview?” and answered it correctly. A later date calculation failed. The first partial of “Never move the editor window without asking me” was “Never mind.” The harness observed mic-off at about 535 ms with no action. Nine of ten completed turns passed. Turn 11 failed before a final transcript and turn 12 did not run.
- The [eSpeak run](correction-cpu-espeak.jsonl) passed seven of twelve. It missed a self-correction and all three follow-ups. For the browser request the recognizer returned “But the browser…” and the helper took no action. Both negative commands and both intentional interruptions passed.
- The same private Qwen model passed [5/6 clean text turns and 2/6 replayed eSpeak transcripts](correction-private-planner.jsonl) in separate text-only sessions. Each question was sent as a single final. Neither session emitted an action. Even clean text failed the relative date calculation. The sample is too small to quantify the contribution of transcription versus model variation.

## Private speech recovery on Apple Silicon and H200

**Development preview, December 18 UTC.** The packaged Mac helper ran over an authenticated SSH tunnel to a dedicated Prime H200. A test relay cut the first recognizer connection immediately after forwarding one nonempty partial. The service used Whisper small.en, Qwen3 1.7B Q8 and Piper. All audio input was synthetic. No personal files, microphone, speakers or real Mac controls participated. See [individual trials](speech-recovery-validation.json).

| Tested artifact | SHA-256 |
| --- | --- |
| `RealtimeDesktop-macOS.zip` | `8e5aecbeaff90ae44b6571e164d84ecb5f34b954693e240ec2326b6bba3b3ed3` |
| `realtime-inference-linux-sm90.tar.gz` | `f149e900cea85c17096517a435599526631d6205f16c876fb4a20f779c67c3a5` |

The two-job incremental Mac build took 18.01 s at nice 15. Its build directory used 299 MiB. The 2.23 s ZIP audit passed archive, ad hoc signature, entitlements, WebKit, silent audio, authenticated Stop and simulated suspension checks. It covered 138 dependencies and 249 notice files. The first WebKit Stop exercised the setup dialog gate with a duplicate request. The smoke test bypasses the actual modal. The second session exercised ordinary Stop.

### What happened when speech dropped

The same mic grant remained active. The connection reopened in 287 ms. The helper became ready 868 ms after detecting the loss. It required 30 consecutive quiet 20 ms frames. The harness sends the first at time zero, so the last arrived around 581 ms later. Only a new request triggered actions. No interrupted audio or foreground command replayed.

The [paced action test](../tests/remote_action.py) ran once after recovery and twice on fresh sessions. The Mac grammar handled the three-action command. The [question test](../tests/remote_preview.py) separately exercised model planning, speech synthesis, an exact typed tool request and two background jobs per trial. Measurements start after authentication. A held model result can be released almost immediately when a final transcript matches. These are small samples.

| Mac helper observation | Result |
| --- | ---: |
| Ordered preview actions | 9/9 |
| Median first completed preview from start of fresh speech | 1,768 ms |
| Median lead over final transcript, paired by request | 2,376 ms |
| Median first reply PCM after final transcript | 446 ms |
| First reply PCM range across three questions | 309–585 ms |
| Spoken Stop to clear-audio, median from start of clip | 890 ms |
| Stop trials with capture disabled and audio cleared | 10/10 |

Nine spoken interruptions used a partial transcript. One needed the final. The slowest took 1,334 ms. The local toolbar shortcut does not wait for speech recognition. The Mac [server-task probe](../tests/remote_tasks_preview.py) observed a running job 72 ms after submission, killed the preview helper, then observed the job still running and eventually complete. Completion was observed 1,007 ms after acknowledgement. A fresh profile retrieved the identical result in 202 ms and verified its removal.

### Reliability and open issues

- On a separate 12-vCPU Prime host, 165 release Rust tests passed, plus two opt-in X11 tests and a real Whisper test. Chromium and all 23 Node audio tests passed. The [10,000-turn run](recovery-soak.json) used simulated providers and completed 6,000 requests, stopped 3,000 and disconnected during 1,000. The [interruption harness](../tests/interruptions.py) found zero stale operations in 500 trials. Native Stop to clear-audio was 0.147 ms median and 0.201 ms p95 on Linux loopback.
- Two disposable guests exited near the process signal checks. The exit reason inside those guests is unknown. A replacement with an explicit startup process and separate process sessions passed 24 shutdown cycles with no worker replay. After a 6.2 s helper freeze the old connection closed in 0.449 ms and buffered commands were discarded.
- The combined `tests/verify.sh` repeat passed with the process harnesses in separate sessions. It covered another 500 interruptions with zero stale actions, 24 clean exits, recovery from a 6.2 s suspension and all Chromium checks. The seven additional timing-feature test results overlap the standard release suite and are excluded from its count.
- During a concurrent release build an earlier Mac trial took 3,333 ms to the first partial. A later diagnostic captured a 581 ms CPU decode, with 560 ms of newer speech pending. The freshness filter withheld that result. Three more trials without compilation delivered first partials in 771–826 ms. None of 57 decode passes was stale. Different hosts and absent per-pass data on the original outlier prevent a firm causal attribution.
- Four of five [Prime Inference checks](../tests/hosted_preview.py) passed on this ZIP. The first GPT-OSS trial failed a combined streamed-prefix and arithmetic-format assertion. Three GPT-OSS repeats and one Qwen trial passed. Diagnostics now distinguish the failure types under the same acceptance rules. The original failure remains unexplained. The direct OpenAI route previously returned HTTP 401 and remains unverified.
- The Mac Accessibility preflight reported unavailable. The native AX fixture compiled for syntax and the Rust host passed Apple Silicon cross-target Clippy. Real Mac actions, physical mic and playback, sleep and wake, sustained conversation quality, Developer ID signing and notarization remain release checks. See [Mac acceptance](../packaging/macos/README.md#test-the-exact-zip).

## Earlier session recovery and single-app launches

The preceding Apple Silicon development ZIP has SHA-256 `8951aa0de1d42a5a02336c6069653e96d1219d6b13c75f025f42450a4db4403d`. The Mac tests used preview with synthetic input. The package is signed ad hoc. [Measurements from December 18 UTC](session-validation.json) include the earlier slow run and individual hosted requests.

### Mac client and speech overlap

The two-job, low-priority incremental build took 21.57 s and left a 299 MiB build directory. ZIP acceptance took 2.02 s. It verified signatures, entitlements, 138 dependencies, 249 notice files, two authenticated WebKit sessions and clean helper exits. The app ran a silent AudioWorklet and simulated overlapping sleep, display and login-session notifications on a private notification center. Only an explicit restart created the second helper.

Three [paced speech replays](../tests/remote_action.py) connected the packaged Mac helper to Whisper tiny.en on a separate 12-vCPU Prime sandbox over SSH. Each completed three ordered preview actions. The Mac grammar handled these commands. The server used fixtures for planner readiness and voice output. This check measures neither neural planning nor speaker latency.

| Measured from the first synthetic frame, after connection | Median |
| --- | ---: |
| First partial transcript | 757 ms |
| First preview action complete | 1,781 ms |
| Final transcript | 3,966 ms |
| First action's lead over final transcript, paired by run | 2,210 ms |

An earlier run during a release rebuild took 2,409 ms to the first partial. Two repeats took 982 and 1,020 ms. The slow result warrants measuring server load and transport stalls separately. These trials do not isolate the cause. The Mac tunnel monitor detected the actual OpenSSH exit 144 ms after closing input while the Prime wrapper was still alive.

### Constraining a launch and avoiding another model request

One earlier GPT-OSS trial failed the preview action check. The diagnostic did not distinguish early dispatch, an additional action or a mismatched target. Three immediate retries passed. Inspection found that a request for a single launch could give the planner all desktop tools. The client now limits both the offered schema and the accepted response to that launch, discards unverified narration and summarizes the host's result locally.

The [loopback fixture](../tests/launch_scope.py) on both the Mac helper and Linux release rejected eight invalid requests and verified eleven trusted launch results with zero follow-up requests. Two [hosted checks](../tests/hosted_preview.py) per model passed through Prime Inference, including arithmetic, speculative planning and a background draft and review. The probe supplied a matching partial 477–483 ms before the final text. These measurements exclude actual OS actions.

| Hosted model | Final text to preview dispatch, two runs | Preview done to summary, before | Preview done to summary, after |
| --- | --- | ---: | --- |
| GPT-OSS 20B | 108.45 and 0.35 ms | 528 ms | 0.01 and 0.01 ms |
| Qwen3 30B A3B Instruct | 524.07 and 323.72 ms | 2,555 ms | 0.01 and 0.03 ms |

The last two columns measure delivery of loopback messages to the probe. They exclude playback and UI rendering. The earlier column represents one request per provider. Broader tool requests can still need multiple rounds.

### Interruption and restart

- After a [6.2-second pause](../tests/controller_timeout.py) of the preview helper alone, a buffered heartbeat, approval and launch could not revive the old session. The socket closed 0.293 ms after resume on Mac and 0.493 ms on Linux. A new preview worked on both.
- On Prime Linux, [24 forced exits](../tests/launcher_exit.py) left zero duplicate draft calls. Median process exit under a held HTTP request dropped from about 202 ms to 18 ms after shortening the terminal drain. Both authenticated and unauthenticated sockets closed within 0.21 ms at the median.
- The Linux release suite passed 156 Rust tests. Two opt-in X11 tests and one real Whisper test passed separately. Chromium exercised capture with fake devices, delayed socket closure, silent open connections and stale heartbeat replies. All 19 Node audio tests passed. The [500-interruption check](../tests/interruptions.py) saw no stale actions or approvals. Native Stop to clear-audio was 0.162 ms median and 0.245 ms p95.
- A [10,000-turn soak](session-soak.json) with simulated providers took 8.49 s. It completed 6,000 turns, cancelled 3,000 and disconnected during 1,000. Cancellation measured 0.078 ms median and 0.298 ms p95. Peak idle memory growth was 1,396 KiB with no increase in descriptors or threads.

Accessibility was unavailable. A physical sleep cycle, real Mac controls, microphone and speaker latency, direct OpenAI access, broader conversational accuracy and Apple distribution signing and notarization remain open. See the [Mac release checks](../packaging/macos/README.md#test-the-exact-zip).

## Apple Silicon and private Prime inference

The following earlier Mac build and H200 server archive were checked together over SSH. Keep the files on their intended platforms.

| Artifact | SHA-256 |
| --- | --- |
| `RealtimeDesktop-macOS.zip` | `a865fa7a7102e3679885d78e97498b8228ea03b0b948074c02ef10ac9ddd5716` |
| `realtime-inference-linux-sm90.tar.gz` | `56d71915de136c9513fad4ad0786cbc616955c1baaf45eb02e905bcd322796ab` |

### Server-owned tasks and the Mac preview

The [recorded checks](server-tasks-validation.json) used an Apple Silicon Mac and a separate Prime H200. Speech came from synthetic clips. Preview suppressed all real desktop actions, microphone capture and playback. The final ZIP passed signature, dependency and WebKit checks in 1.94 s. Its incremental build used two low-priority jobs, took 18.92 s and left a 298 MiB build directory. This is an ad hoc development package. Live control, physical audio, sleep and wake, Developer ID and notarization still need validation.

- **Disconnect.** The [private queue probe](../tests/remote_tasks_preview.py) received a running acknowledgement in 164 ms, killed the helper, then observed both running and done through the gateway with the helper absent. Completion was observed 982 ms after acknowledgement, including teardown and polling. A fresh Mac helper retrieved the same answer in 294 ms, verified its contents and removed that one job. A Linux helper on the GPU host passed the same check.
- **Full queues.** Six batches of ten park story requests filled two running slots and eight waiting slots. All 60 completed both passes. Each batch took 7.17–8.00 s. The Mac's [paced three-action preview](../tests/remote_action.py) during load completed its first action 1,753 ms into the clip, 2,387 ms before the final transcript. On the GPU host, five spoken interruption phrases each passed twice, with partial recognition sufficient for all ten.
- **First audio.** A single arithmetic replay took 611 ms from final transcript to first audio under load and 277 ms without extra server jobs. To separate synthesis from controller setup, [eight independent speech requests](../tests/remote_voice.py) per condition measured median first PCM at 232 ms with server jobs and 225 ms without, after connecting. The slowest under load was 403 ms. Disconnecting mid-speech and starting a new request delivered fresh PCM after 399 ms and 398 ms respectively. These timings include SSH and exclude device playback.
- **Worker quality.** The original small Qwen worker sometimes repeated a phrase until the 1,024-token cutoff. With identical seed ranges and three synthetic prompt patterns, the [sampling check](../tests/worker_sampling.py) completed 86/90 jobs at baseline and 90/90 with `--light --direct`. Basic format or content checks rose from 64/90 to 89/90. The new median was 302 ms per task, up from 238 ms. We kept the slower background setting to avoid truncated answers. Only the worker uses the adjusted sampling settings. Checks for a small prime number, a two-word greeting and a bounded story mentioning squirrels give limited evidence about quality. Seeded GPU runs can vary.

### Hosted text planning

The same Mac helper used HTTPS directly to [Prime Inference](../packaging/macos/README.md), including team routing. Each [hosted check](../tests/hosted_preview.py) used synthetic text, a simulated Calculator tool, one follow-up and a background draft with review. The arithmetic answer arrived incrementally from Qwen and in one visible chunk from GPT-OSS. These are individual runs. Neither uses the OpenAI Realtime endpoint or an audio device.

| Model | First answer text | Partial to final input | Final to action | Partial to action | Worker draft and review |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-OSS 20B | 780 ms | 481 ms | 0.29 ms | 481 ms | 914 ms |
| Qwen3 30B A3B Instruct | 938 ms | 483 ms | 324 ms | 806 ms | 1,088 ms |

The client scheduled planning on partial input, then the probe waited 350 ms after observing that event before submitting the identical final. Dispatch times include this advantage. The preview summary is local. The direct OpenAI credential previously returned HTTP 401 and remains unverified.

An [earlier Mac preview retest](remote-action-mac-wide.json) produced three ordered actions. The first completed 2.28 seconds before the final transcript. A separate arithmetic question produced a first audio packet 415 ms after its final transcript. Live desktop control and physical audio remain unverified. See [full context on short finals](#full-context-on-short-finals) for the latest recognition results.

### Earlier Mac checks

The development ZIP passed on an arm64 Mac without bundled speech weights. Verification checked the ad hoc signature, 138 Rust dependencies and 249 notice files, the native WebKit controller, its silent AudioWorklet, authenticated Stop and shutdown. One incremental rebuild with two low-priority jobs took 17.77 s. The Mac build target used 289 MiB. ZIP acceptance took 1.84 s. Accessibility was unavailable. The tests below sent synthetic PCM directly to the bundled helper in preview, with no physical microphone, playback or desktop action.

* A [spoken, three-action sequence](remote-action-mac.json) produced a partial at 801 ms and completed its first preview at 1,726 ms, 2,443 ms before the final transcript. In order, the helper proposed opening Calculator, opening the editor and placing the editor on the left. The H200 ran another paced session concurrently.
* A separate SSH-forwarded request to Whisper small.en, Qwen3 1.7B and Piper returned the first token 168 ms and first PCM 607 ms after the final transcript. Two completed background tasks survived a helper restart. A typed Calculator tool request with a matching partial 650 ms before submission dispatched 0.24 ms after the final. That figure reflects a precomputed tool decision. It excludes OS execution.
* The [speech restart probe](piper.md#what-happens-when-you-interrupt) cut off a multi-sentence request at the first frame and immediately requested another. The Mac received fresh PCM in 324 ms after the change, compared with 2,594 ms before. This includes a new WebSocket handshake over SSH. The probes do not measure audible speaker delay.
* The [paired archive check](remote-action-mac-bundle.json) repeated the same three actions after extracting the H200 binary bundle, provisioning its Python environment and verifying preexisting weights. The first preview completed 2,392 ms before the final. The packaged helper and service also returned the first PCM 403 ms after the final transcript of a synthetic question, dispatched a separate speculative tool request and restored two completed jobs. The launcher’s private `--check-only` path passed against the packaged gateway. The full app session through this launcher still needs a user-facing test.

### Which speech model should the GPU host use?

Each Linux preview ran 20 turns on the same Prime H200 as the private service. The direct and follow-up scores use repeated numeric questions. The last column counts interruptions that reached the app before the planner completed its text. A perfect score on that measure alone can come from a slower planner. First PCM is measured after the final transcript across 16 answers, including misses.

| Whisper weights | Direct | Follow-ups | First PCM median / p95 | Interrupted text |
| --- | ---: | ---: | ---: | ---: |
| [Base English](remote-h200-base.en.jsonl) | 12/12 | 0/4 | 304 / 421 ms | 1/4 |
| [Large v3 Turbo](remote-h200-large-v3-turbo.jsonl) | 12/12 | 0/4 | 296 / 484 ms | 3/4 |
| [Small English](remote-h200-small.en.jsonl) | 12/12 | 4/4 | 273 / 325 ms | 3/4 |
| [Tiny English](remote-h200-tiny.en.jsonl) | 10/12 | 2/4 | 293 / 381 ms | 4/4 |

All four trials failed at least one strict check. The [separate CPU trial](remote-cpu.jsonl) completed all 20 turns, including all four text interruptions. Its first PCM median was 388 ms with p95 1,993 ms. CPU and GPU results used different model settings and shared their machines with other work. These are observations from a small suite.

The [60-turn H200 repeat](remote-h200-small-60.jsonl) used small.en, now the default for the H200 installer. It scored 36/36 direct and 12/12 follow-up answers and completed 12 background jobs in 147.9 seconds. The median and p95 time from final transcript to first PCM were 272 and 328 ms. The client reused 40 of 95 speculative attempts, discarding 55. Ten interruptions arrived during text generation. Two caught finished text with estimated audio pending. The strict 12/12 text-interruption check failed. Median time from the next synthetic utterance starting to clear was 40.5 ms. This run predates the sentence cancellation change. See [test interpretation](continuous.md#private-linux-gateway).

The [packaged Linux gateway](remote-h200-bundle.jsonl) then ran a separate 20-turn check using its own extracted libraries, a new voice environment and the verified small.en weights. All 16 answers and four jobs passed. First PCM had a median of 270 ms and p95 of 338 ms. The strict interruption gate failed with three stories still generating text and one with text finished and audio pending. These are Linux loopback results, separate from the Mac timings.

The [broader eSpeak test](remote-held-espeak.jsonl) passed 6/6 initial questions and only 1/6 follow-ups. The [Piper input test](remote-held-piper.jsonl) passed 5/6 in each category. Both passed two restarts, two negative commands and five corrected layouts. In the Piper run, recognition changed a spoken correction to Tokyo, and the model answered Berlin. The following question was also mistranscribed. These failures prompted the final recognition change below. The lexical grader also rejects an answer that mentions competing labels, even when it names the right one.

### Full context on short finals

The H200 service now uses the full recognition window at commit for segments up to six seconds. The provisional path is unchanged. The [paired offline context measurements](acoustic.md#h200-recognition-context) show the cost per decode. A paced comparison kept the original prompts, voices and strict scoring.

| Input | Initial questions | Follow-ups | Restarts | Negative cases | Corrections | First PCM median / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [eSpeak](remote-wide-espeak.jsonl) | 6/6 | 4/6 | 2/2 | 2/2 | 5/5 | 314 / 338 ms |
| [Piper](remote-wide-piper.jsonl) | 6/6 | 5/6 | 2/2 | 2/2 | 5/5 | 308 / 333 ms |

The updated service recovered the correction to Tokyo. It still missed the following question about the country. In the eSpeak trial, one miss gave the wrong month. The other gave a correct sentence naming both Friday and Saturday, which failed the original single-label rule. Both trial reports retain a failed status. These are synthetic regression cases, not independent human accuracy estimates.

An [earlier Mac preview retest](remote-action-mac-wide.json) used the new packaged gateway through a private Prime SSH tunnel. All three actions completed in order. A partial arrived at 836 ms, the first preview completed at 1,788 ms and the final transcript arrived at 4,068 ms. In a separate synthetic question the planner started 300 ms before the final transcript and the first PCM arrived 415 ms after it. The helper recovered two completed jobs. The authenticated launcher readiness check also passed after the archive initialized its models.

The [final 20-turn repeat](remote-wide-20.jsonl) on Linux loopback scored 12/12 direct and 4/4 follow-up answers with four completed jobs. The first PCM median rose from 270 to 296 ms and p95 was 330 ms. It reused five speculative starts, down from 14 on the previous package. A changed transcript cancels an exact-text speculative attempt even when the meaning appears similar. At the next phrase, three replies were still streaming text and the fourth had finished text with audio pending. The strict four-stream interruption gate remains open.

The [private speech probe](remote-voice-mac-release.json) on this archive delivered first PCM in 224–233 ms across three warm requests, excluding connection time. One immediate disconnect and restart took 421 ms to return fresh audio, including connection time. The [Linux spoken Stop probe](remote-stop.jsonl) replayed five stop phrases twice each. All ten muted the simulated microphone and delivered the audio clear event from a partial transcript. The two single-word Stop trials measured 652 and 656 ms from the start of the synthetic input. The foreground audio clear triggered by speech onset is a separate earlier event.

### Platform regression coverage

Prime Linux passed 140 release-mode Rust tests across the client workspace and CPU gateway. The three opt-in tests also passed separately, two in isolated X11 and one with a real Whisper model. All 19 Node audio cases passed. Chromium verified task control and recovery after queue disconnection. Five hundred controller interruptions produced no stale action or approval. Native Stop to the clear-audio event measured 0.157 ms at the median and 0.238 ms at p95. This excludes device latency.

The [10,000-turn controller run](server-tasks-soak.json) used simulated providers and took 8.17 seconds. It completed 6,000 turns, stopped 3,000, disconnected during 1,000 and ran 1,000 worker jobs. Cancellation measured 0.077 ms at the median and 0.287 ms at p95. Peak idle memory growth was 1,144 KiB, with no increase in descriptors or threads.

## Earlier managed Linux build

The packaged x86-64-v3 executable has SHA-256 `3ab5aef085ce95b9edc00b6fb39b024dd19e89422c030ceb1cfd4dc839d96129`. Longer studies below identify earlier builds and distinct workloads. The tests ran on disposable 12-vCPU Prime hosts with synthetic audio. They exclude physical device input, output latency and native Mac behavior.

* The [paced session](managed-dist.jsonl) passed 18 arithmetic questions, six numeric follow-ups, six interrupted generations and six background jobs. Three interruptions had audio left to play by estimate. Over 24 replies, median final transcript to first PCM was 268 ms and p95 was 989 ms. The median clear event during recovery was 40 ms after speech onset. Combined service and Piper RSS grew 29.45 MiB. Both local model servers were ready 23.13 s after launch, including 4.86 s in the planner warm-up phase.
* A [subsequent launch on an isolated X11 desktop](managed-x11.jsonl) authenticated after 86 ms and the model servers reached readiness in 11.11 s. Whisper tiny.en, Qwen3 and Piper answered a spoken question. A typed tool request provided an identical partial 800 ms ahead of its final text. Dispatch occurred 222 ms after the final. The test verified the Calculator window through X11, checked two worker results and restored them after restart.
* The [accelerated controller run](managed-10k.txt) used simulated providers and 10,000 turns after 100 warm-ups. It completed 6,000, stopped 3,000 and abandoned 1,000 on disconnect, with 1,000 worker jobs in 8.29 s. A separate [500-interruption check](managed-stops.txt) saw no stale action or approval. The native Stop endpoint acknowledged the controller's clear receipt at p95 0.270 ms. These timings exclude real inference, devices and window creation.
* Release-mode workspace tests passed 99 cases. Two isolated X11 tests skipped in the ordinary workspace suite ran in the separate Xvfb step. Chromium exercised the shipped controller including mute retention across reconnect. All 19 Node audio cases passed. The approval test replaced the application process while displaying an identical document and menu. The old approval and its replay both failed and a new inspection succeeded.
* The broader [two-voice regression](acoustic.md#questions-and-spoken-corrections) still fails on short conversational follow-ups. The numeric session uses a small repeating vocabulary. Its successes do not establish general conversation quality. The [memory experiment](continuous.md#managed-session) retains the earlier failure and repeats.

### Longer runs on the same executable

Two separate Prime hosts unpacked the Linux archive and verified the executable digest. The [longer managed voice run](managed-60.jsonl) finished 36 numeric questions, 12 follow-ups, 12 interrupted stories and 12 background jobs in 152.24 s after model readiness. The panel authenticated at 1.23 s. The last model became ready at 25.08 s, including 5.28 s in the foreground prompt warm-up. The median time from final transcript to first PCM was 261 ms, p95 774 ms and the maximum 1,129 ms across 48 replies. On the 12 interruptions, six had estimated audio pending and the median recovery clear took 40.43 ms. Service and Piper memory grew 59.88 MiB between the measured blocks. The two separate model processes peaked at roughly 4,122 and 2,870 MiB respectively.

The service started 96 speculative attempts for the 48 answered turns, reused 13 and discarded 83. Together with 35 final requests, that made 131 planner starts. That is a cost of overlap on this workload. A planner start event does not prove a provider completed or charged for a request. The [timing experiment](acoustic.md#would-waiting-on-revised-two-word-fragments-help) shows why the app still preserves the fast path for short requests.

On a separate machine the [controller stress run](managed-200k.txt) used local simulated providers and a preview desktop. It completed 120,000 turns, stopped 60,000 and abandoned 20,000 by disconnecting. The 200,000 measured turns took 161.83 s and ran 20,000 worker jobs. Cancellation measured 0.078 ms at the median and 0.300 ms at p95. Peak idle RSS growth was 1,612 KiB with no increase in open file descriptors. This test excludes audio inference.

## What happens when the app owns the model servers?

The [two managed trials](managed-tools.jsonl) ran on a 12-vCPU Prime Linux VM with Whisper tiny.en, two private Qwen3 1.7B servers and Piper. Each launch created new processes. Both trials delivered spoken arithmetic answers and verified an actual X11 Calculator window, completion of two background jobs, restoration and deletion of both results after restart. The tool request was typed. Only the first trial provided a matching partial 800 ms before final input.

| Trial | Launcher authenticated | Both roles ready | Spoken final to first PCM | Typed final to tool dispatch |
| --- | ---: | ---: | ---: | ---: |
| First, with partial | 749 ms | 27.04 s | 463 ms | 314 ms |
| Next, final only | 66 ms | 6.48 s | 353 ms | 856 ms |

The test waited for readiness before asking the question. It does not measure a question spoken during model loading. The hosts' file cache state can affect startup. With one example of each condition, the difference cannot be attributed solely to overlap. Use `sh tests/providers.sh --overlap-ms 800` on a disposable X11 test host with the [managed paths](inference.md#let-the-app-run-the-local-models) set.

The automated fixture in `tests/managed.py` checks native commands and cancellation during loading, isolated request routing, recovery from monitor loss or a stalled health endpoint, bounded failures, refusal to reuse a replaced model, and cleanup after the launcher exits or is killed. Chromium also exercises the loading, warming, ready, restarting and failed states at a narrow width and on reconnect.

## Does Stop release the actual model?

The [dedicated server check](managed-cancellation.jsonl) used the same CPU model with a single slot in a separately started llama-server. The probe verified occupancy immediately before Stop, measured the WebSocket clear acknowledgement independently and waited for the slot to become idle before asking a different question. The answer to the second question passed with no stale reply.

| Interrupted work | Stop to clear | Last busy to first idle, measured from Stop | New question to first token |
| --- | ---: | ---: | ---: |
| Hidden provisional request | 0.53 ms | 120.18–131.80 ms | 172.27 ms |
| Visible streaming reply | 0.43 ms | 32.98–44.49 ms | 37.38 ms |

These are two individual observations from a typed preview session. The interval bounds reflect polling. They cannot establish why the decoder stopped, measure speaker silence, or guarantee cancellation at a hosted provider. For a repeat, start the isolated foreground HTTP service from the [inference guide](inference.md) with port 8121, one slot, context 8192, `--load-mode none --metrics` and slot telemetry enabled. Warm it with the matching local chat URL and model alias. Run `python3 tests/model_cancel.py --port 8121`. The production private sockets disable slot inspection.

## Can speakers correct a layout before it takes effect?

The [two-voice replay](acoustic.md#questions-and-spoken-corrections) includes short follow-ups, interrupted replies, unrelated statements and corrections to window commands. Both input voices reached 5/5 corrected layouts on the last run, but neither passed the full test. The [30-turn managed session](continuous.md#managed-session) separately covers memory, interruption and background jobs.

## Does the first window actually open before the request ends?

Yes in 12 out of 12 repeats of the same synthetic English command. Each run started a new Rust process and a fresh Openbox desktop on Xvfb. The test streamed “Open the calculator and open the editor on the left” at wall-clock speed over the authenticated WebSocket. The unpacked x86-64-v3 release used local Whisper tiny.en on a 12-vCPU Prime sandbox. No model API or GPU was involved. The host verified that Calculator had a visible, active X11 window. It subsequently opened the editor, placed it on the left and verified both apps through the desktop summary.

| Measurement | Median | p95 |
| --- | ---: | ---: |
| Test timer to confirmed Calculator window | 1,670.5 ms | 1,680.2 ms |
| First transcript containing “and” to confirmed window | 36.1 ms | 37.3 ms |
| Time remaining before final transcript at window confirmation | 2,151.0 ms | 2,175.8 ms |

The [individual trial timings](window-timings.txt) begin after the session handshake and include creating the eSpeak NG fixture. The second timer starts when the test client receives the clause boundary. It excludes speech capture and transcription. The third measures overlap with the rest of the utterance, endpoint silence and final decoding. With twelve samples the nearest-rank p95 is the maximum. These numbers characterize one input and environment. They cannot establish general speech accuracy, macOS speed or remote API latency.

The [screen recording](realtime-desktop.mp4) is a separate test. It uses Chromium's fake microphone, a synthetic English voice from Piper, the AudioWorklet and local Whisper base.en. The recording pairs the X11 screen capture with the synthetic mic track. Playwright starts capture, then types a follow-up and approves the exact proposed text in an empty test document. The app controls Calculator and Mousepad directly. No live API or personal desktop was involved.

Earlier trials heard “note” for “notes”, confused “type” with “tight” and substituted words in dictated text. A singular “note” now resolves to Notes. Unrecognized commands can still fail. The local decoder retries a repeating phrase once with more audio context and discards it if the loop persists. Dictation remains subject to review. The host now checks the document, editable field, caret, selection and text again before insertion. User approval is single-use and expires after 45 seconds. Changes in the gap between the final check and OS execution remain possible.

## How much does overlapping model inference save?

We tested the unpacked Linux executable with SHA-256 `e5c9e12ad5c490deeb15ef254429bd875b1f0bf7ca20b8551ea632674ebfaa67` on a 12-vCPU Prime sandbox. Each of [ten trials](controller-tools.txt) ran a spoken arithmetic question, a typed model request to open Calculator on X11, two background jobs, a restart and a check of both saved results. Local inference used Whisper tiny.en, a resident three-slot Qwen3 1.7B foreground server, a separate worker server and Piper. The two planner warm-up requests took 155 and 56 ms on already warm servers.

| Median latency | Stable partial 800 ms before final, five trials | Final only, five trials |
| --- | ---: | ---: |
| Typed final to tool dispatch | 0.1 ms | 571.0 ms |
| Spoken final transcript to first PCM at socket | 286.4 ms | 295.1 ms |

The advance batch ran first. The two rows time **different requests**. The typed Calculator instruction was identical at partial and final input. The planner could finish before commitment and the controller held the result for the matching final. Dispatch excludes window creation. The spoken question used no advance text. Its latency excludes capture, endpoint detection, transcription and playback. The real window results above measure a different path through the local command grammar.

### Earlier slot comparison

An earlier Linux build with SHA-256 `15e1a91361e0ee1fcdb8cb8b0cb8ca0abff14ddf7995f2bf18283aeddcf2cd78` used the same model families, task mix and timing definitions.

| Foreground configuration | Typed with advance, median | Typed final only, median | Spoken question, median in the two batches |
| --- | ---: | ---: | ---: |
| [Three slots](slot-tools.txt) | 0.1 ms | 580.5 ms | 359.6 / 311.0 ms |
| [One slot](slot-tools.txt) | 149.3 ms | 640.6 ms | 484.5 / 373.5 ms |
| [Three slots, batch and microbatch of 64](batch-tools.txt) on a second host | 138.2 ms | Unmeasured | 386.9 ms in the first batch |

Each batch had three trials. The advance batch ran first. The one-slot server repeated warm-up before the second batch. The tiny dispatch time reflects a result already waiting at commitment. None of the dispatch times include opening a window. All trials verified the actual X11 action, worker persistence and restart. See [240 voice turns across two hosts](continuous.md#scheduling-and-worker-interference) for the effect on interruptions and slow replies. The small batches and differences in cache state do not settle the best slot count.

### Five-run comparison and cold starts

In an earlier batch, five runs without a typed partial left **591.3 ms** median after final input before the Calculator action request. Five with the identical typed text available 800 ms earlier left **0.1 ms** median. Read the [individual measurements](prime-timings.txt) alongside the window timings above.

These trials ran after one explicit `--warm-planner --live` against a fresh Qwen3 1.7B CPU server with the model loaded into memory. Preparing the tool and conversation prompts took 4,481 ms and 436 ms respectively. In the first trial after preparation, the spoken question took 107 ms to the first token and the typed tool took 890 ms after final input. On a separate fresh server without preparation, the first token took 109 ms and the first typed tool took 5,219 ms. Starting the full tool preparation concurrently with the question on another [fresh server](resident-timings.txt) delayed its first token to 3,448 ms. One cold observation per condition cannot establish a percentile. The server needs memory for the weights and enough cache to retain the prompt prefixes.

The same ten prepared trials measured the spoken arithmetic question independently of the typed input. Median final transcript to first PCM at the receiving socket was 287.8 ms and 287.3 ms respectively. These figures exclude the microphone endpoint wait, device output buffers and audible playback. The earlier test client paused its receive loop while sending the tail of the microphone recording. That biased its 731–733 ms audio numbers high. The current client drains the socket while sending the rest of the audio and while waiting to commit a typed partial.

### Earlier measurements

These runs used the [local model configuration](inference.md) on a 12-vCPU Prime sandbox. Each trial launched a fresh Rust process. Two background jobs drafted and checked independent answers while the app listened to an eSpeak question, transcribed it with Whisper tiny.en, streamed Qwen's answer and produced Piper PCM. A subsequent typed request explicitly asked the planner to launch Calculator. X11 confirmed the window. Each trial also stopped speech, restarted the app, checked both saved tasks and removed the test records.

| Delay after final input | Final only, 8 runs | 800 ms stable partial, 8 runs |
| --- | ---: | ---: |
| Median time to first tool dispatch | 1,148.2 ms | 350.0 ms |
| Same tool timing at p95 | 1,414.2 ms | 744.7 ms |
| Spoken question to first reply token, median | 35.7 ms | 34.2 ms |
| First PCM read by the old delayed receiver, unusable for latency | 732.6 ms | 731.1 ms |

The 800 ms interval applies only to the typed tool request. The partial text was deliberately identical to the final text. Inference could start during that interval. An assertion rejected any model tool dispatched before the final. This measures the time **remaining after the user finishes**, excluding window creation. Including the 800 ms interval, median time since the stable partial was 1,150 ms. A changed hypothesis discards speculative work. Both conditions used the same repeated prompts, warm CPU servers and prompt caching. The foreground reply and the model tool are separate measurements. The two runs bracketed a change to long-phrase playback and microphone cancellation. [Per-trial observations](provider-timings.txt) include the original harness field name `model_to_action_ms` for final text to action.

Cold start is materially slower. With both workers on the same server, the first uncached prompt took 4.63 s from final input to the first token in an early test. An uncached tool prefix separately occupied the server for 5.16 s. The tested setup separates worker inference, primes the fixed tool prefix and omits tools on ordinary questions. No cloud or production-network latency is represented.

The unpacked x86-64-v3 distribution then passed three additional five-run batches. During concurrent compilation, final-only dispatch took a median 1,163.9 ms and peaked at 3,204.3 ms. The model spent 2,708 ms generating 20 tokens in that outlier. After compilation ended, the same final-only check took 978.1 ms at the median and 993.4 ms at the maximum. The 800 ms partial batch measured 318.1 ms median after final text and 452.5 ms maximum. Keep heavy work away from the inference CPU. The production workload still needs validation on the target hardware.

## Reliability and model coverage

- A [60-turn voice session](continuous.md) kept one synthetic microphone stream open with local Whisper base.en, Qwen and Piper. It passed 36 direct arithmetic questions, twelve context-dependent questions and twelve interruptions. Twelve worker tasks completed in the same session. Median time from the final transcript to first audio at the socket was 240.47 ms, with 360.49 ms at p95. Turn eleven took 1,016.38 ms, including 808.06 ms waiting for the first model token while a worker ran. Median time from interrupting input to the server's clear-audio signal was 40.07 ms.
- In five fresh X11 sessions Whisper tiny.en heard “Open my favorite application.” A loopback planner started answering but withheld the Editor tool call. Spoken input asking for Calculator interrupted the first turn. The fixture attempted to finish the old call after the service cleared audio. Only Calculator opened. A typed positive control using the same planner opened Editor every time. The clear-audio delays were 40.8, 40.7, 40.6, 40.9 and 40.6 ms. An earlier phrase, “Use your tools to help me,” was misheard as “You're too old to help me” and never reached the tool route. The test verifies cancellation after a recognized request.

- A [single-process soak](soak.md) on the unpacked binary exercised 200,000 measured preview turns after 100 warm-up turns in 158.621 seconds. It completed 120,000 requests, stopped 60,000, abandoned 20,000 and processed 20,000 worker jobs. The [results with per-delivery Stop receipts](controller-soak-200k.txt) cover 40,000 authenticated connections to a loopback fixture. No abandoned approval or stale reply reached a later turn. Stop to clear-audio took 0.298 ms at p95. Peak sampled idle memory rose by 1,484 KiB. Open descriptors and thread counts stayed at 11 and 15. A [second host](controller-soak-10k.txt) passed 10,000 turns in 9.132 seconds. These accelerated transport tests exclude model inference, microphone capture and OS actions.
- The [second speculation experiments](continuous.md#does-waiting-for-more-speech-help-the-second-model-request) traded median latency against slow replies. One experimental solo run exceeded its memory budget. The same run passed on repeat. The original scheduler remains enabled.
- The [recovery test](workers.md) killed the service three times across five launches with two active workers. Request counts verified explicit retry, same-provider queued recovery, interruption after changing model or endpoint and durable deletion.
- A 53.38-second paced synthetic narrative with Whisper base.en produced 158 partials and one final at 52.65 seconds, retaining all ten check words from beginning to end. Run `python3 tests/long_turn.py --model /path/to/ggml-base.en.bin` on the test host. This checks continuity across the former 45-second limit. A forced internal chunk can still divide a word.
- In unpaced Whisper tiny.en replay of 20 seconds of repeated repository audio, total decoding work fell from 11.56 to 7.83 seconds. Calls dropped from 66 to 53. Short hypotheses and the 382-character final matched exactly. The savings include fewer long partials as well as incremental resampling. See [local speech](../crates/local-asr/README.md).
- On [36 clean synthetic questions](conversations-0.jsonl), the adaptive scheduler reused 27 exact final hypotheses versus three with the old timer. Total simulated model requests fell from 101 to 70. On the [18 dB version](conversations-18.jsonl), 34 turns needed a planner. Reuse rose from three to 20 and requests fell from 98 to 71. These are [offline timing replays](../crates/engine/README.md). They assume an in-flight planner and measure agreement with recognized words, including misrecognition.
- A live Prime Inference Qwen3 30B A3B Instruct 2507 exchange processed the Rust client's two requests for a synthetic Calculator action and a response to the simulated result. An authenticated relay passed the exact JSON requests and buffered provider event streams so no account credential was copied to the test machine. The two HTTP 200 replies verified model tool parsing and follow-up in preview. This test excludes direct provider authentication from Rust, streaming latency, speech and desktop changes. It exposed a duplicate empty finish event, which the client now accepts only with the same finish reason and no new payload. Use `tests/cloud_planner.py` for a direct test on a host with provider credentials.

## Recognition and control safety

The [multi-speaker evaluation](acoustic.md) is the broader action check. Three synthetic voices in clean and 18 dB conditions completed 55 of 60 commands, missed four and completed only the first step of one. All 54 distractors stayed quiet and all six stops were recognized. No additional action was requested. These are preview events. Human voices, microphones and unfamiliar noise still need evaluation.


- Both local models received the same 18 paced Piper recordings. Whisper base.en matched 18 expected action sequences. Tiny.en matched 17 and missed “What windows are open?” Neither produced an incorrect command or an action for the six distractors. The [replay log](voice-replay.jsonl) includes hypotheses and the PCM digest. This metric checks requested actions, including the app and layout. Dictation payload accuracy is outside this count. The original 12 examples informed the retry logic. Across different generated recordings, either model can miss a request.
- The separate [text evaluation](engine.md) matched 39 of 40 positive requests with zero activations on 40 distractors. The command model has narrow English vocabulary. No accuracy estimate for human speech, noise, speaker variation or real microphones follows from these measurements.
- The live X11 suite exercised window placement, AT-SPI text insertion, control discovery and one approved Mousepad menu. The hostile fixture planner tried to echo observations, reuse an old control and open Calculator after reading a menu. The app blocked those paths and checked the chosen label before dispatch.
- On the unpacked Linux binary, 250 native stop requests and 250 panel stops interrupted delayed tool calls and pending insertions. No stale model request or old approval executed. The p95 time to the WebSocket clear-audio signal was 0.248 ms from the native endpoint and 0.103 ms from the panel. Receiving both clear-audio and the native HTTP 204 after controller acknowledgement took 0.166 ms median and 0.277 ms p95. This excludes device buffers, browser rendering and any action already accepted by the OS.
- Separate loopback regressions cover disconnection before acknowledgement, stale and late receipts, delayed login and recovery. A new receipt is required for each Stop delivery, even if two controllers encounter the same interrupted turn. The worker tests block disk persistence and verify that cancellation can suppress a queued draft or prevent a second HTTP request for review.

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
# Use the distribution Python for GTK and AT-SPI. Debian 12 needs a newer
# websockets package for the synchronous vision client.
test_env=$(mktemp -d)
/usr/bin/python3 -m venv --system-site-packages "$test_env"
"$test_env/bin/python3" -m pip install --only-binary=:all: websockets==13.1
export PATH="$test_env/bin:$PATH"
LOCAL_MODEL=/path/to/ggml-tiny.en.bin sh tests/verify.sh

# Twelve fresh, paced, live X11 sessions using the release binary built above
RT_WHISPER_MODEL=/path/to/ggml-tiny.en.bin python3 tests/latency.py 12

# Spoken interruption with an intentionally delayed tool and positive control
RT_WHISPER_MODEL=/path/to/ggml-tiny.en.bin sh tests/desktop.sh target/release/realtime-desktop barge-in
```

The downloaded tiny.en model used here had SHA-256 `921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f`. A cargo-audit scan using RustSec snapshot `79da0be55` reported no advisories for the 206 locked dependencies. This is a point-in-time dependency check.

The Linux release run passed 89 Rust tests with all features, plus two separate live X11 host tests. The unpacked binary passed the 200,000-turn soak, 500 interruptions, crash recovery, real controls and insertion, the 12 paced window trials and the Chromium task and speech suites. The main verification script also runs a hostile planner fixture. All 19 audio tests passed, including the first-packet deadline after microphone access, stalls during active capture and late callbacks from a stopped device. The UI suite exercises preview actions, a narrow viewport, approval and denial, Escape and mic capture.

The loopback provider test streams synthetic recognition deltas, fragmented planner tool calls, host results, reply text and PCM back through the actual adapters. It checks that an early native action occurs before silence and generated tools wait until the final transcript. The hosted OpenAI credentials returned HTTP 401 on the model access check. No live OpenAI speech, tool or voice success is claimed. See the provider guide for the opt-in cloud check.

## Remaining Mac release gates

Apple Silicon Rust cross-checks and Clippy passed for the API build using Clang and Zig Darwin headers on Linux. Swift 6.2.4 parsed the launcher, credential and icon code on Linux. Foundation tests exercised session URLs, helper routing, rejection of unintended speech fallback, smoke isolation, private diagnostics and graceful and forced shutdown there. Ten synthetic acceptance and ten private launcher checks also ran on Linux. Chromium ran the launcher's silent AudioWorklet probe with the shipped capture module. That checks packet size, acknowledgements and the queue limit without requesting microphone access. The workflow passed actionlint.

The native Apple Silicon development build and WebKit smoke check passed. The installed app still needs live Accessibility actions on a test desktop, verification of the global shortcut, real microphone input, device switching and sleep/wake. Follow [the Mac release guide](../packaging/macos/README.md) for the app bundle, Keychain, signing, notarization and Accessibility. Until those checks pass, treat the Mac code as unverified for distribution.
