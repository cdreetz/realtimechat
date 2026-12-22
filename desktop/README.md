# Realtime Desktop

Talk through a request and watch windows move as each instruction becomes clear. The [native Mac app](packaging/macos/README.md) captures audio, plays replies and controls **the Mac where you launched it**. A private [Linux inference server](crates/gateway/README.md) runs the speech and planning models. The desktop remains usable for built-in keyboard commands without a server. This Rust workspace lives alongside [the original project](../README.md).

## Browser Voice Lab

Open `~/Applications/Open Voice Lab.app` on the development Mac while the private Prime lab is running. The waveform menu can reopen the browser on the same connection. In the [browser lab](lab/README.md), choose Qwen4 via vLLM or a configured OpenAI model for chat, screenshots and function calls. **Raw trace** shows the requests and results. **Show Click** draws a marker. **Click** can send real mouse input after you share an entire display and enable **Allow clicks**. The native app below has its own server configuration.

## Mac client and Linux inference

**Build 53 on the development Mac** opens from `~/Applications/Start Realtime Voice.app`. It starts one private Prime H200 for up to 45 minutes. No Terminal window is needed. Wait for the little bar at the top right.

![Start voice in preview](docs/voice53/hud-off.png)

1. Choose **Start voice → Listen & open apps** and allow the microphone. Say “Open Calculator.” This mode can launch an app without window access.
2. For placement, use **… → Window access…** and follow the guide for the exact installed copy. Then choose **Listen & control windows** with the mic off. Say “Open Calculator and move it to the top right.”
3. Use the red square to stop. **… → Quit Realtime Voice** also releases the GPU. **… → Show debug view** reveals the transcript, model details and individual tool calls.

[Setup and controls](packaging/macos/README.md#start-realtime-voice) · [What we verified on this build](docs/validation.md#build-53-on-macos)

<details>
<summary>Older development shortcuts that use the repository’s dist folder</summary>

These instructions refer to the older panel. The Finder launcher above keeps its own selected build. Changing the checkout’s selection does not affect that installation.

| I want to | What to do |
| --- | --- |
| Find the app macOS wants | Double-click [Show Selected Voice App.command](Show%20Selected%20Voice%20App.command). Finder highlights the exact **Realtime Desktop.app** used by the voice shortcut. |
| Launch Calculator | In **Session settings**, choose **Launch only**, then **Apply and restart**. Type “Open Calculator.” Window access is optional for this. |
| Move real windows with Build 43 | [Use Tested Build.command](Use%20Tested%20Build.command) selects Build 43 and opens the permission pane if needed. Drag the highlighted app into **Device Control and Data Access** (formerly **Accessibility**). Turn it on and press Return in Terminal. Look for **Window control passed**. |
| Talk to the agent | Save drafts in other copies. Double-click [Try Realtime Voice.command](Try%20Realtime%20Voice.command). It can start a billed Prime H200. In Build 43, keep **Remote inference** selected. For window placement after the check passes, clear **Launch only**, check **Enable live desktop control for this session**, then **Apply and restart → Start mic**. |

Screen Recording is only needed for image-based features. The [Mac setup guide](packaging/macos/README.md#choose-a-verified-development-build) explains which app has permission, how to change versions and how to reconnect. The optional [Build 51](docs/validation.md#build-51-on-macos) adds a draggable app icon and a window-access check.

</details>

<details>
<summary>Earlier Mac builds and the actions tested in each one</summary>

[Build 50](docs/validation.md#build-50-on-macos) placed two new Chrome windows side by side while a recorded question was still playing. The Mac test used a helper with window access and restored the original windows and focus. Timing depends on how the speech is recognized. This [optional development build](packaging/macos/README.md#choose-a-verified-development-build) requires its own permission check.

[Build 49](docs/validation.md#build-49-on-macos) is an [optional development build](packaging/macos/README.md#choose-a-verified-development-build). Choose **Set up Launch only… → Apply and restart** to try keyboard commands without a provider. The Finder app activated Chrome and focused Calculator. A separate test with its signed helper and recorded speech moved a real Calculator window left 1.835 seconds before transcription finished. A typed follow-up moved the same window to the top right. The test restored its position. Window movement from Finder requires permission for that exact copy.

**[Build 46](docs/validation.md#chrome-mail-and-weather-on-macos)** can bring Chrome forward as you ask it to find a sender and check the weather. Use [the optional Build 46 selection](packaging/macos/README.md#choose-a-verified-development-build) and **Launch only**. The forecast can finish while you decide whether to open the Gmail search. The app cannot pick out or read the newest message. **Use Tested Build** still selects the earlier Build 43 for window placement.

**[Build 43](docs/validation.md#build-43-on-macos)** moved the same Chrome window 434 ms after a recorded “Move it right” ended, 151 ms before final recognition. This was one guarded Mac test. [Select the tested build](packaging/macos/README.md#choose-a-verified-development-build) to use that version in the voice shortcut. Grant window access to the exact app it reveals.

**[Build 42 moved the same real Chrome window twice from recorded speech](docs/validation.md#two-spoken-requests-on-real-chrome).** The first request opened a new window on the left while the recording was still playing. “Move it right” reused that window and the same speech connection. This was a guarded test on an idle Mac with synthetic inputs. The test archives leave the selected voice app and its permissions alone.

[Use one installed Mac app for voice and setup](packaging/macos/README.md#keep-setup-and-voice-on-one-installed-app). This optional selection prevents a different checkout build from taking its place. The app must already be installed and trusted.

**[Build 41](docs/validation.md#build-41-on-macos) placed a new Chrome window while the speaker was still talking.** In three Mac tests, placement finished a median 1.20 seconds before the last audible frame of a fixed recording. The test used a private speech server and a separately launched helper. The Finder app needs its own window access.

**[Build 39](docs/validation.md#build-39-on-macos) can open a new Chrome window on the left and move that same window right.** Try “Open a new Chrome window on the left and explain gravity.” After the placement succeeds, say “Move it right.” This requires full Mac control. The voice shortcut continues to open its selected build. A development ZIP in `dist` does not change that selection.

The [Build 38 results](docs/validation.md#builds-37-and-38-on-macos) cover same-window follow-ups, startup animation, changed documents and separate preview and vision tests. If the app still says it needs access after you enabled it, use the [setup comparison](packaging/macos/README.md#try-voice-on-this-development-mac) to check the exact copies that are running and the one selected for voice.

The [Build 36 test record](docs/validation.md#build-36-decoder-progress) covers the audio behind each private speech update, early motion of an existing Calculator window, a spoken answer, a typed follow-up and Stop. Eight of nine recorded trials moved the window before the final transcript. The record includes a late move and recognition errors. These are development builds. The [setup shortcut](packaging/macos/README.md#try-voice-on-this-development-mac) checks the copy selected for voice. Several builds can share the name **Realtime Desktop** and have different permissions.

</details>

| Where | What runs there |
| --- | --- |
| Your Mac | Swift panel, microphone, audio playback, speech onset, short command matching, interruption, approvals and macOS Accessibility actions |
| Linux GPU sandbox | Streaming Whisper, agent and tool planning, background model calls, optional Qwen3-VL image analysis and Piper speech synthesis |
| Optional API provider | Speech and chat in the OpenAI session mode, or an API planner behind the Linux gateway |

The Mac sends speech frames and provisional text as you speak. The planner can begin before your last word. The Mac checks proposed actions against your request and permissions. Stop clears playback and interrupts the turn locally. The inference server has no desktop access. The desktop helper owns tasks by default. Select **Save and run background tasks on this server** to keep drafting and reviewing answers on Prime while the Mac sleeps. This [private queue](docs/workers.md) has no desktop tools.

[Watch the 14-second Linux demo](docs/realtime-desktop.mp4). A synthetic voice asks for Calculator and Notes. Watch Calculator appear before the request ends. A typed follow-up proposes a text insertion and the test clicks **Allow once**.

## How the agent finds windows

The Mac helper reads app names, window identity, bounds and focus from macOS. It can move an existing window without a screenshot. For a question about the pixels, say “What am I looking at?” on macOS 14 or later with a vision-capable planner. Review the main display image before deciding whether to share it.

With full live control and the private vision server, try [“Click the blue button on my screen.”](docs/ui.md#review-a-visible-button) The model proposes a location from one reviewed image. The Mac must match the location and label to a native button. You decide whether to press it.

Use **Session settings → Launch only** to try “Open Calculator” or “Open Chrome” without Accessibility. For movement, inspecting buttons or opening a file by its Finder icon, select **Enable live desktop control for this session** instead. Both modes require an unlocked Mac.

In **Live control**, ask “Can you see my desktop?” or “List my windows.” Choose a number in **Desktop actions**, then say “Move window two to the top right.” The number lasts 30 seconds. After a successful move, “Move it left” refers to that same window. These commands work with typed input and no API key. [Targeting rules and limits](docs/host.md#other-visible-windows)

If the app can’t verify a launch, check **List my windows** before opening anything again. If Calculator is there, say “Move Calculator to the top right.” An unverified launch cannot supply the target for “Move it.”

Choose **Inspect** beside a window for a local list of supported native buttons. **Review** shows the exact target and **Press once** requests activation. A separate, optional [planner suggestion](docs/host.md#numbered-buttons) asks for permission to share the labels first. Button support varies by app. Neither route captures screen pixels.

## Current release status

**The [voice shortcut](packaging/macos/README.md#try-voice-on-this-development-mac) uses the build selected in `dist/.voice-build`.** The shortcut prints the selected build. New servers use Whisper small.en for speech, separate Qwen3-1.7B services for conversation and background work, Piper for replies and Qwen3-VL-4B for reviewed images. The [Build 27 checks](docs/validation.md#build-27-private-vision) used a synthetic image and a real Chrome activation. Real main-display capture remains unverified. The shortcut opens in Preview. Choose Launch only to open apps and ask about the screen without full window control. Quit other copies before launching.

**Build 22 passed real Calculator movement and Chrome window creation and tiling in the Finder-launched app.** The test used typed requests in Live control. Build 23 adds grouped Finder icon selection, more speech variants, worker cancellation during stalled writes and permission recovery. Its helper passed the desktop file review and cancellation checks through a test launcher. Its Finder launch passed preview only. Both are development builds. See [the test record](docs/validation.md#build-23-on-apple-silicon).

The Apple Silicon development ZIP passed native preview, silent audio processing, Stop and simulated suspend and restart. On the private Prime H200 route, eight synthetic speech trials completed 24 preview actions in order. The first completed a median 2.21 seconds before the final transcript and about 1.45 seconds before the estimated end of speech in the recording. All 40 intentional spoken Stops cleared audio, with a median of 792 ms from the first input frame. A separate [hosted planner option](crates/gateway/README.md#optional-hosted-planning-with-private-speech-and-workers) passed a Mac preview with speech, a tool call and background work. The default remains private.

In a continuous Linux speech test, the recognizer mistook “Never move…” for “Never mind” and turned off capture. The panel now shows the Stop phrase and explains how to restart the mic. Follow-up accuracy and slow responses on some hosted requests remain open.

Physical sleep, the Mac microphone and speakers, direct OpenAI credentials and a notarized release still require validation. See the [measurements and remaining release checks](docs/validation.md).

The Mac app ends its session when the computer or displays sleep, or when your login session becomes inactive. After returning, choose **Restart preview**. Check the provider connection and explicitly re-enable the microphone or live control when ready. Accepted server tasks continue on the gateway while it remains running.

If only the private recognizer disconnects, **Speech paused** appears. The Mac cancels the current turn and discards audio until the connection recovers and you pause. Check any actions that already ran before speaking again. Use the toolbar **Stop** while speech is unavailable. [Recovery behavior and limits](docs/ui.md#if-private-speech-recognition-drops)

To start with a fresh Prime H200, [deploy the Linux archive from the Mac](crates/gateway/README.md#deploy-from-the-mac). After the server is ready, `python3 packaging/macos/connect.py "$SANDBOX_ID"` opens the development Mac app in preview through a private tunnel. Add `--server-tasks` to opt into saving and running tasks on Prime. The sandbox is billed independently of the Mac session. Its default disk can disappear on expiry.

For platform-specific setup, see [building and checking the Mac app](packaging/macos/README.md) or [Linux release packaging](packaging/linux/README.md). A Linux archive includes `USAGE.md`, a runtime manifest and third-party notices.

## Try the desktop helper directly

Use a recent stable Rust toolchain and a C compiler. Build on a host matching the target OS and architecture. On macOS use the Apple command line tools. On Linux use X11 with an EWMH window manager. See [host requirements and app mappings](docs/host.md).

From this directory, the following builds an API-capable release with embedded UI assets.

```sh
cargo build --locked --release -p realtime-desktop
```

Run the resulting executable on the desktop being tested. It binds a random loopback port, prints a private link, and permits one authenticated controlling tab. Open that link in a browser on the same machine. Reloading drops the active conversation. Stop the process with Ctrl+C.

| Command | Speech and planning | Window changes |
| --- | --- | --- |
| `./target/release/realtime-desktop` | Typed commands | Preview |
| `./target/release/realtime-desktop --api` | Microphone, model and AI voice | Preview |
| `./target/release/realtime-desktop --live` | Typed commands | Real |
| `./target/release/realtime-desktop --api --live` | Microphone, model and AI voice | Real |

These modes assume no model overrides. For `--api`, set `OPENAI_API_KEY` in the launch environment. API usage can incur charges. The server never sends this key to the browser.

1. Start in preview. Toggle **Stream while typing** and enter “Open the calculator” followed by “ and open the editor on the left”. Pause before pressing Enter. Watch the first action show **Early**.
2. With speech enabled, click **Start mic** and say the same sentence continuously. In live mode, Calculator should appear while you finish the second instruction. The editor then opens and moves left. “What’s open?” reports supported app names and current focus.
3. With one editable document in Notes, try “Type in notes, hello from the desktop”. Check the proposed app and text. **Allow once** authorizes just that insertion. **Decline** cancels it. Avoid changing documents or caret positions during review.
4. Try “Press the seven button in Calculator.” In preview, review the requested button without opening an app. In live mode, open one Calculator window first. Check the matched label before you choose **Allow once**. See [how control lookup works](docs/host.md#inspecting-and-activating-controls).
5. Talk over a reply to interrupt it. **Stop** or Escape in the panel stops capture, cancels the active turn and clears playback. The shortcut works while the panel has focus. An action already sent to the OS can complete. There is no rollback.

Streaming keyboard input starts disabled because an early app launch can take focus away from the text field. The [control guide](docs/ui.md) explains the timing readouts and microphone behavior.

## Run speech recognition locally

The optional `local-asr` feature links whisper.cpp through whisper-rs. It needs CMake, a C++ toolchain, Clang and libclang. Supply a trusted English GGML model in the [whisper.cpp format](https://huggingface.co/ggerganov/whisper.cpp/tree/main). The example uses tiny.en. For longer conversations, start with base.en on a CPU similar to the [test host](docs/continuous.md). It was faster than small.en in a [matched comparison](docs/acoustic.md). Weights are separate from this repo.

```sh
cargo build --locked --release -p realtime-desktop --features local-asr
export RT_WHISPER_MODEL=/path/to/ggml-tiny.en.bin
./target/release/realtime-desktop --live
```

This configuration uses local recognition, a local command grammar and visible replies. Leave `RT_CHAT_BASE_URL` unset for a fully offline session. Add `--api` to keep recognition local and use OpenAI for open-ended planning and spoken replies. Local recognition is English only. Noise, accents, pauses and incomplete words can change the transcript. Use headphones if the browser picks up its own playback.

## Plan, speak and work in parallel

For local planning, set both `RT_LLAMA_SERVER` and `RT_GGUF_MODEL` to trusted absolute paths. The app starts a planner and a separate worker service on private Unix sockets. The panel shows when each service is ready. Native commands remain available during warm-up. The [setup guide](docs/inference.md#let-the-app-run-the-local-models) lists the required llama.cpp options, speech settings and recovery behavior.

A Chat Completions endpoint enables open-ended requests and **Tasks**. Set `RT_CHAT_BASE_URL` to a trusted HTTPS or loopback URL including `/v1`. Supply `RT_CHAT_MODEL` and, when needed, `RT_CHAT_API_KEY`. Use a model that supports incremental function calls. [The local inference guide](docs/inference.md) covers the tested Qwen, Whisper and Piper setup.

- Say “Work in the background on drafting a short introduction” or submit an objective from **Tasks**. Workers draft and check their answers without desktop tools or foreground history. They persist across browser disconnects. Cancel a worker from its own task row. An interrupted task needs an explicit retry.
- Ask for an app control. The panel first asks before sharing supported labels with the planner. To activate a control it shows the host-resolved app, role and label for a separate decision. A stale control or changed label invalidates the proposed action. Review what a button will do, including side effects such as sending or saving.
- Use **Stop** to interrupt the current foreground turn, including pending approvals. The native Mac launcher also registers Control+Command+period when available. A stop cannot undo an action that already reached the OS.

## Which data leaves the device

- The default command grammar needs no network service. The control panel and server communicate over loopback. The app has no session recorder. It retains up to six completed turns in server memory and up to 100 UI entries of each kind.
- **Forecasts** use the [National Weather Service API](https://www.weather.gov/documentation/services-web-api) directly from the desktop, including in preview. A supported request sends fixed city-center coordinates and a forecast grid identifier. No device location, transcript or mailbox query goes to that service. Forecasts default on for API and remote speech sessions and off for local sessions. Set `RT_FORECASTS=0` to disable them, or `RT_FORECASTS=1` to opt in without a speech provider.
- **Open search once** sends the approved sender to Gmail through signed Chrome. Browser history may retain it. The panel still shows your transcript. A recognized sender request stays out of chat history. Spoken requests go to the selected speech recognizer and spoken answers go to the selected voice provider. Earlier speculative input may already have been processed before a command was recognizable.
- **Remote inference** sends microphone audio, provisional and final text, conversation context, background objectives, approved observations, action results and reply text to the configured gateway. A hosted planner behind that gateway receives planning requests. Use a trusted server. This mode never falls back to OpenAI or local model settings.
- With `--api` and no local model, [Realtime transcription](https://developers.openai.com/api/docs/guides/realtime-transcription) receives gated 24 kHz microphone audio including pre-roll. The default `RT_ASR_MODEL` is `gpt-live-transcribe`. An ASR override must support delta events and client commits.
- The [streamed tool planner](https://developers.openai.com/api/docs/guides/function-calling) defaults to `RT_CHAT_MODEL=gpt-5.4-mini` in API mode. It can receive provisional or final text, recent turns and action results including app names, dictation and failures. An incomplete sentence can cause a speculative request even if you later stop. Setting `RT_CHAT_BASE_URL` explicitly enables a Chat Completions planner **even without** `--api`. For example, use `http://127.0.0.1:8001/v1` and set `RT_CHAT_MODEL` to a served model with streamed tool support. Custom endpoints use only `RT_CHAT_API_KEY`, never the OpenAI key by default.
- The [Realtime audio output](https://developers.openai.com/api/docs/guides/realtime-conversations) connection uses `RT_VOICE_MODEL=gpt-realtime-2.1-mini`. It receives committed phrases, never speculative replies. This generative voice can deviate from the visible text. Disable **AI voice** for silent operation.
- Background objectives and model replies are stored as plain JSON in a private directory. The [worker guide](docs/workers.md) describes paths, retention and deletion. A custom worker endpoint receives only the submitted objective and that task's draft. Optional Piper runs on the host.
- When you approve an inspection, the planner can receive the app's visible button and menu labels, roles and short-lived handles. These observations are restricted to the current turn. Keep private content out of view before approving.
- **Capture once** requests one local screenshot. **Share once** sends the reviewed JPEG and question to the displayed model. On the private vision profile the dedicated image service receives this request. If voice is enabled, the answer may go to a separate speech provider. The panel shows the answer. The app does not save the image in task storage or pass the image or answer to later planner turns.
- Live control can expose private windows on screen and insert text into applications that autosave or sync. Desktop summaries exclude titles, URLs, screenshots and document contents. The connection checks the loopback Host, browser Origin and a per-launch random token. Keep the printed link private.

## How overlap works

In Build 29, say “Open Calculator and move it left and explain gravity.” The desktop helper waits for a verified launch before moving the window. It can answer the question while either action is running. See [measurements and test boundaries](docs/validation.md#build-29-concurrent-speech-and-window-actions) for the Mac preview, native test buttons and private GPU runs.

Say “Open Chrome and explain why the sky is blue during the day.” The Mac can bring Chrome forward during the sentence. The launch must come first and two consecutive speech transcripts must agree on that launch while the separate question grows. An incomplete topic or a forecast without a supported location cannot trigger it. The planner gets the question at the end. A revision cancels pending work, but macOS may already have brought the window forward.

With private speech and full Mac control, try “Open a new Chrome window on the left and explain how gravity works on planet Earth.” Two successive transcripts must agree on the action and side while the question grows. If the evidence arrives too late, the final transcript can still trigger the action. The answer starts after the final transcript. A correction can stop pending work. If macOS has already received the instruction, check Chrome before asking again. Standalone creation waits for the final request. In Build 50 the same overlap is available for “Open two new Chrome windows side by side and explain how gravity works on planet Earth.” See the [placement tests](docs/validation.md#build-41-on-macos) and [activation tests](docs/validation.md#build-25-voice-and-desktop-overlap).

With a planner connected, try “Open Calculator and explain gravity.” On the final transcript the app can launch the named app and send just the independent question to the planner. The reply can finish before the launch. A follow-up question can also overlap an already committed launch. **Stop** cancels both. The app serializes desktop changes and recognizes a limited set of independent question forms. It cannot switch Spaces or minimize an entire desktop.

Try “Find the latest email from Jeff and check the weather in Texas this weekend.” The Mac can offer a [Gmail sender search](docs/host.md#mac-launch-and-file-commands) while it checks Dallas, Austin and Houston in parallel. The forecast can finish before you decide. The app cannot identify the newest message, read the results or send a reply. A standalone launch such as “Open Chrome and check the weather in Dallas” can also overlap a forecast.

The previous [speech server](../server/main.py) started recognition at a pause and gated speculative responses until a turn decision. [RetroVoice OS](../demos/retro-os/README.md) registered browser-side tools. This implementation moves the action boundary into a typed Rust host and starts work on cumulative speech hypotheses.

| Component | Responsibility |
| --- | --- |
| [UI](ui/) | AudioWorklet, 20 ms binary frames, input levels, streaming text, approvals, ordered PCM playback |
| [Engine](crates/engine/) | Speech onset and endpoint, command grammar and trained intent classifier, hypothesis revisions, deduplication, scheduling, cancellation and phrase boundaries |
| [Local recognizer](crates/local-asr/) | Optional native CPU inference with reusable model state, resampling and coalesced snapshots |
| [Coordinator](crates/app/) | Loopback server, authentication, bounded channels, streaming model adapters, session history and turn lifetimes |
| [Protocol](crates/protocol/) and [host](crates/host/) | Fixed capabilities, OS-specific app identities, placement and guarded dictation |

Usually two different partial hypotheses must agree on an action and the newer one must include a clause boundary. Private voice sessions can also [move a verified app](docs/engine.md#a-stable-move-after-a-verified-launch) after three identical placement instructions while the speaker continues talking. A correction can replace a pending layout or request a compensating snap. Free-form model tool calls wait for a final transcript. Dictation always needs review. A new utterance drops old planning and playback work. The host serializes mutations while the mic, model and speech tasks continue. See [engine details](docs/engine.md) and [measured results](docs/validation.md).

For experiments, start the Rust helper with `--voice-quiet-gate` to reserve the second prediction for a pause of at least 100 ms or the end of speech. The first prediction can still start immediately when eligible. Reuse requires an exact final transcript match. The Mac launcher leaves this option off.

The host supports selected apps, layouts, guarded text insertion and supported accessibility controls. It has no general shell, arbitrary file browser, pixel-driven screen reader or unrestricted mouse and keyboard interface. A short supported action can run before you finish speaking. A later correction can still arrive after an app has opened. The Rust runtime coordinates streams and computes local intent scores. Whisper, Piper and the reasoning model retain their own inference backends.
