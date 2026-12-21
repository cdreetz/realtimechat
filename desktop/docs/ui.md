# Voice and keyboard controls

On macOS, [Start Realtime Voice](../packaging/macos/README.md#start-realtime-voice) opens a small bar and a menu bar icon. Choose **Start voice** to select a mode. The red square stops speech and actions. Choose **… → Show debug view** for the panel described below. Closing debug returns to the bar.

![An action waiting for review](voice53/hud-review.png)

## Browser and debug panel

Use the session link printed by the Rust app. The token is in the URL fragment and the panel removes the fragment on load. The panel keeps it in session storage so you can reload the tab while the same server is running. Treat the original link like a password. No API key goes into the page.

**Preview only** simulates desktop changes. Configured providers, background jobs and enabled weather requests still use real services. **Live control** allows changes to the host running the Rust app. The browser’s own desktop can be a different machine. Check the mode before speaking or turning on streaming input. The text above the controls names the mode even when the agent is busy.

## Ask about your screen on a Mac

“Can you see my desktop?” lists visible windows and focus. For an image, ask “What’s on my screen?” in the installed Mac app. **Preview only** never captures a display.

1. On macOS 14 or later, choose **Check setup**. This stops foreground work and checks Screen Recording permission without taking a screenshot. If access is missing, choose **Screen Recording… → Request Access**. The app offers this request once per launch. If access stays off, return to **Screen Recording… → Open Settings**. Enable this copy of **Realtime Desktop** under **Privacy & Security → Screen & System Audio Recording**. Quit and reopen the app after granting access. If you started it with the private connector, rerun that command.
2. In **Session settings → Remote inference**, use the private gateway’s `qwen` alias and choose **Check server**. **Ready · Private vision** identifies a matching configuration. Check again after changing the server, token, alias or task settings. Choose **Launch only** or **Live control**, then **Apply and restart**. Launch only supports screen questions without Accessibility permission. Full control also requires Accessibility. You can type with the microphone off.
3. Open **Details** beside the model name. Both `prime-vision-small-en-v1` and `prime-vision-base-en-v1` show **Vision** as Qwen3-VL-4B-Instruct Q4_K_M on the private Prime GPU. The planner and background tasks use Qwen3-1.7B Q8_0. The profiles differ in Whisper small.en versus base.en. Both use Piper LJSpeech medium for voice. These labels describe the configuration. They don’t test a capture or a model response.
4. Choose **Capture once** to preview a single still of the Mac’s main display. Check the image with **Expand preview**, read the question and verify the model and gateway host. A local SSH tunnel can show `127.0.0.1` even when inference runs remotely. Choose **Decline** if anything is sensitive or the destination is unclear. **Share once** sends that image and question through the same gateway. Turn off **AI voice** before sharing to keep the answer out of speech synthesis.

The two approvals expire separately after 45 seconds. **Stop** or a new request clears a pending review. Once submitted, a request can’t be recalled. The image stays out of conversation history. A spoken question still goes to the configured recognizer.

## Review a visible button

In Build 28, choose full **Live control**, allow Accessibility and Screen Recording, and verify **Ready · Private vision**. The **Details** panel shows a button example when this feature is configured. It needs the packaged Mac app and the private vision profile.

1. Put a labeled button on the main display. Say or type “Click the blue button on my screen.” For a specific label, try “Click the Start timer button on my screen.” Ask for one button at a time.
2. Choose **Capture once**. The panel steps out of the image, so a window underneath it may be visible. Use **Expand preview** to check the whole image, including the edges. Decline if it contains anything you don’t want to share.
3. **Share once** sends the image and request to the named private server. The Mac checks the suggested position and button label against the native window. An unsupported control, ambiguous match or changed window can stop the request.
4. Verify the app and the exact button label. Only choose **Press once** if the effect is clear. The model can mistake a color or choose the wrong button. If unsure, decline and try the exact label. **Stop** cancels outstanding reviews. It cannot undo an action already delivered to the app.

Each approval expires after at most 45 seconds. A press requests one native activation. Check what changed before retrying. An app can accept the press without completing the operation you expected.

## Try a question during a review

1. Check **Details** to see whether online forecasts are on. In **Launch only** or **Live control** on a Mac, say “Find the latest email from Jeff and check the weather in Texas this weekend.”
2. Leave the sender review open. The forecast can arrive while you decide. It reports a three-city sample. A missing or stale result is labeled unavailable. If you only ask “What's the weather tomorrow?”, answer the city prompt within 30 seconds with a supported city such as “San Antonio, Texas.”
3. Choose **Decline** to leave Gmail closed. **Open search once** asks signed Chrome to open matching Gmail results in account slot zero. Verify the account yourself. You still choose the message and write any reply. Approval expires after 45 seconds. A new request or **Stop** cancels it. Chrome may finish navigation already submitted.

## Try the overlap

In Build 29, try “Open Calculator and move it left and explain gravity.” Use **Live control** to move a real window or **Preview** to see the steps without changing your desktop. A question can finish while the launch is pending. Moving the window requires a successful launch in the same sequence. A failure or Stop prevents a pending move. An action already sent to macOS can still finish.

The independent question goes to the planner without prior chat, tool definitions, desktop commands or host results. The speech recognizer still receives the full utterance. A syntactically complete launch and movement can begin during speech when successive transcripts agree. A question cannot supply the app name or position. For a different app or a second movement, issue a separate request.

With a planner configured, “Open Calculator and explain gravity” runs an independent question while the host is busy. The action log can still show **Running** after the answer. The planner receives the question without action tools. The status of the launch appears in the action log. Stop cancels the launch and the answer together. Use **Launch only** on an unlocked Mac to test this without movement or typing.

Build 23 accepts an explicit second request in either order. Try “Explain gravity and also open Calculator” or “Open a new Chrome window and while you’re at it, check the weather in Austin tomorrow.” New windows require **Live control**. A bare “and” inside a question cannot authorize a launch. Both parts must match in full before the app runs them together.

1. In preview mode, turn on **Stream while typing**. This switch starts off. Selecting an example only fills the input.
2. Type “Open the editor on the left”. Then continue with “ and open Calculator”. Keep the input open. A step marked **Early** has been dispatched before the final transcript. Press Enter to finish.
3. Turn off streaming. Send “Type in editor Hello from Realtime”. Check the exact text and target in the review strip. Choose **Decline** or **Allow once**.
4. Send “What’s open?” to check which supported windows the host can see. The action log shows the result. The normal command path works without a microphone.
5. In **Live control**, send “List my windows.” Choose a window in **Desktop actions** and say “Move window one to the left” or type “Focus window 2” with the number you want. Use the latest list. Numbers expire after 30 seconds. These commands wait for a final transcript. In preview, the panel shows the proposed operation without a real list.
6. With the mic off, **List my windows** stays in the action header after a failure. Choose **Inspect** beside the desired app, then **Review** beside an available button. Say “Inspect window one” and “Click control two” for the equivalent voice commands. Check the app and label before pressing. Control numbers expire after 45 seconds.
7. With a planner configured, type “In window one, find the undo button.” **Share once** sends the displayed goal, labels, roles and numbers to the selected provider. Only **Press once** requests the proposed action. Each decision has its own review. Decline if a label is sensitive or unclear. **Stop** retires both lists and outstanding approvals.

**Start mic** asks the browser for permission. The panel identifies where your audio goes. With private remote inference, the Mac captures and plays audio and performs desktop actions in **Live control**. The private server receives speech audio, text and action results. With local speech recognition, the Rust host processes microphone audio on that machine. With API recognition, the Rust host forwards audio to the speech service. Local recognition applies to microphone audio only. If an API planner or AI voice is enabled, transcript or reply text may still go to that service.

The browser requests echo cancellation. Use headphones if replies trigger speech detection. In a **Live draft**, highlighting shows words that changed since the previous transcript. The proposed steps above the action list may also change. A recognized clause can act while you continue speaking. An action that already happened is not undone when the transcript changes. Incoming speech cuts playback when the server detects it. Turn off **AI voice** for silent replies. If voice input is unavailable, **Type** focuses the keyboard.

Use **Stop** or Escape in this tab to cut playback, stop microphone capture and request cancellation. This shortcut is local to the page. An OS action already dispatched may complete. Sending keyboard input pauses microphone capture to keep two input sources from competing for one turn. Streaming keyboard input on a live desktop can move focus to another application while you are typing. Leave streaming off for ordinary text entry.

A spoken cancellation can stop the mic on a partial transcript. The panel shows the recognized command and keeps the mic off. If it misheard you, check any completed actions, choose **Start mic** and repeat your request. The stopped recording is never resumed.

If the panel loses its connection to the desktop helper, the mic shuts down and the panel does not replay past input. **Reconnect** preserves an explicit voice mute on this page. A full page reload starts a fresh session with voice replies enabled if available. Check **AI voice** before asking a private question.

When a browser freezes the page or puts it in its history cache, the panel drops the connection and pending approvals. It reconnects on restoration with microphone, keyboard streaming and voice replies off. Switching apps or tabs alone does not trigger this behavior. The native Mac app separately retires the helper on workspace suspension and requires **Restart preview** after return.

In the Mac app, the toolbar **Stop** and Control+Command+period use the authenticated native stop endpoint. The server interrupts the foreground turn and sends a `native_stop` event with a fresh 128-bit receipt to the panel. The panel cancels microphone startup, active capture, scheduled keyboard submissions, pending reviews and queued playback before returning `ack_stop` with the same receipt. It sends no second Stop. The server ignores stale foreground commands until that acknowledgement. A late or replayed receipt cannot resume input. A permission prompt can outlive the request. If access is granted afterward, the panel releases that stream immediately and waits for a fresh **Start mic**.

## Starting private speech recognition

Clicking **Start mic** lets the helper begin the private server handshake while the panel requests microphone access. The server receives an authenticated WebSocket connection. It receives no recognition settings or audio until the microphone starts. If the prompt takes over four seconds, the unused connection expires and the helper opens a fresh one on approval. Denial, cancellation, Stop, typing or disconnection revoke the pending request. A delayed grant cannot start a different session.

The panel uses this path only when the private helper advertises `mic_prepare`. A request ID links `mic_prepare` to one `mic_start` or `mic_cancel` on that controller. Local recognition, direct API mode and older clients keep the existing start sequence.

## If private speech recognition drops

**Controller connected** means the panel can reach the desktop helper. Its connection to the private speech service can fail separately. **Speech paused** means voice commands, including a spoken Stop, cannot get through. Use the **Stop** button, Escape in the panel or the Mac stop shortcut to end capture.

1. **Reconnecting** keeps the existing microphone grant. The helper interrupts the foreground turn, closes approvals and stops queued speech. Unfinished messages are marked **Interrupted**. Background tasks keep their own status. Check the action list and desktop before repeating anything, since an earlier action may already have run.
2. **Pause speaking** means the speech connection has reopened. The helper needs 600 ms of consecutive quiet input. The panel keeps sending fresh microphone frames to the desktop helper throughout recovery. The helper discards them after any local pause check. It never forwards those frames to the replacement recognizer.
3. **Speech ready** means you can start a new request. No interrupted audio, command or approval is replayed. The message clears when you start speaking again. Another drop starts recovery again.

You can type throughout. Sending text, including the first streamed partial, ends mic capture and recovery. When you repeat a spoken request by typing it, the panel waits for the helper to acknowledge the mic shutdown before accepting an identical transcript as the keyboard echo. Select **Start mic** to return to voice.

The helper retries a broken speech connection up to four times within a 12-second recovery window, including the wait for quiet. Repeated drops can exhaust the retry budget. A rejected credential, invalid speech stream or exhausted recovery window shuts the mic down and shows an error. Check the connection or server settings and choose **Start mic** again. This recovery applies only to the private speech recognition link. A task, planner or reply audio problem can have a separate cause.

## Timing and transport

The browser sends a numbered heartbeat about once a second to the local helper when the helper advertises support. A matching reply renews the browser's four-second deadline. Audio frames can trigger the next heartbeat if timers are throttled. On timeout the panel releases capture, stops playback and requires a manual reconnect. A delayed close callback or a stale reply cannot restore an old session.

Once a client sends its first heartbeat, the helper ends that controller after six seconds without another one. A renewal buffered during a stall cannot revive an expired controller. Heartbeats carry no model data and cannot acknowledge Stop. Clients that never opt in still rely on connection closure. The browser and helper check liveness independently of the remote model server.

The previous browser client buffered about 128 ms of mono Float32 audio before encoding it as base64 JSON. This client uses an AudioWorklet and transfers 20 ms of mono signed little-endian 24 kHz PCM per binary frame (480 samples, 960 bytes). Fractional input sample positions carry between render quanta. These are packet sizes. End-to-end latency also includes capture, inference, network and host time. The browser stops capture if worklet messages or outgoing audio fall behind by about 250 ms.

The worklet allows up to 12 unacknowledged packets. If the page cannot keep up or the audio device pauses, the panel stops the active exchange and shows a notice. Start the mic again to continue. Input before the interruption is never automatically spliced into a new utterance.

Device monitoring starts after permission and audio graph setup. A new device gets three seconds to deliver its first unmuted packet. An active stream stops if the audio processor observes a gap of at least 240 ms in the input or a resumed packet reveals that gap. This prevents a partial packet from joining speech across a device switch. If callbacks stop entirely, a timer checks every 500 ms for a 1.5-second gap. Silence still produces valid packets. After switching inputs or waking a paused device, check the selected microphone and choose **Start mic** if capture stopped.

Replies use the same PCM format. The first packet gets a 12 ms scheduling lead. Subsequent packets use the same Web Audio clock. A playback underrun increases the scheduling lead for that turn up to 80 ms. After two consecutive loud mic packets the browser briefly lowers playback volume while the server detects speech. Cancellation disconnects the output, stops every scheduled source and discards incomplete samples. If queued playback exceeds 30 seconds or 2,048 sources, the panel cuts that reply’s audio and keeps showing the text.

The action list and conversation each retain 100 rows in memory. The timing panel shows server metrics for the current turn in milliseconds. It does not measure when the speaker produced sound or when an OS window became visible.

## Verification

From the desktop directory, run the tests on the build host.

```sh
node --test ui/tests/audio.test.cjs
node ui/tests/mic-restart.cjs
node tests/ui-inference.cjs
# Start the app in preview mode without API credentials.
# Set url to the tokenized session link the app printed.
node tests/ui.cjs "$url"
```

Use Node 22 with playwright-core and Chromium at /usr/bin/chromium (override with CHROMIUM_PATH). The audio tests advance a simulated device clock to cover initial mute, missing packets, quiet input, pending permission and cleanup across restarts. The restart check serves the UI on loopback, opens a simulated microphone, delays the server's acknowledgements and injects stale transcripts and PCM. It verifies that the new capture survives the previous Stop and that recognizer failure and disconnection end capture. It also exercises native Stop during a delayed permission grant, playback, approval and a queued keyboard submission. The preview suite checks early dispatch, deduplication, approval, decline, Escape, narrow layout and worklet output, and saves screenshots under /tmp/ui-*.png. These tests use no speech API or live desktop.

The inference check uses a synthetic image and an intercepted connection. It checks the six model and action roles at desktop and narrow widths, both approvals, the private destination disclosure and removal of the image on cancellation or disconnect. Native Screen Recording permission and the GPU require separate verification.

The restart check also simulates a private speech connection dropping during playback and review. It checks that the same capture track keeps sending 20 ms frames, the old playback source stops, stale approvals and partials lose authority, and an independent task can finish. It injects an old spoken transcript identical to the typed replacement before acknowledging Stop. Only the later keyboard echo may start the new turn. These are simulated server events. They do not test the remote recognizer or measure physical speaker latency.

For a native release check, open the installed app from Finder on an isolated Mac in preview with a private test server. Verify microphone permission denial and retry. Grant permission after a Stop if the prompt remains open and confirm the microphone indicator clears. While listening, switch between built-in and USB or Bluetooth audio, then disconnect the active device. Verify that the replacement supplies speech or the panel shuts capture down and allows a fresh start. Drop just the private speech connection during a test request. Pause until **Speech ready**, then give a different request. Verify that the app needs no new mic grant and never completes the interrupted request. Interrupt a spoken reply with global Stop, then sleep and wake the Mac. Check that old speech stays silent.

## Actions, editing and tasks

**Inspect** asks whether to share visible control names and roles in one app with the planner. Review private labels before approving. **Activate** is a separate decision. It shows which control the agent wants to press. **Edit** on a proposed insertion declines the old request, switches off keyboard streaming and copies the text into the composer. Use Shift+Enter for line breaks. Sending the revision creates a new review.

Reviews expire after 45 seconds. The countdown is an estimate. The server checks the deadline again when it receives your decision. Stopping the turn or starting a new request closes the prior review.

With a planner configured, open **Tasks** to send an objective to the worker model. You can also say “Work in the background on drafting a short introduction.” Workers have no desktop tools. The task list shows the saved objective, state and result. Expand an item to see **Cancel** while it runs, **Retry** for an unfinished task or **Forget** for a completed or stopped one. Confirm removal to delete the saved entry. A retry sends the objective again and can incur charges. The panel’s foreground **Stop** leaves worker tasks alone.

The **Tasks** panel shows which computer saves work. Selecting [server tasks](workers.md) lets the gateway continue after the Mac disconnects. A connection warning indicates that the list may be stale. Controls stay disabled until a fresh, validated view arrives.

By default the Rust host stores task state separately from the conversation. On macOS the default directory is `~/Library/Application Support/RealtimeDesktop/Tasks`. On Linux it is `~/.local/state/realtime-desktop`. A task running during a server exit can appear as interrupted at the next launch. Check the state before retrying. A worker provider may retain its own records even after you forget a local task.

Use **Reconnect** to attach to the same running host after a lost connection. The new session starts with microphone and keyboard streaming off. No input or approvals are replayed. Earlier messages in the tab remain visible for reference. The task list refreshes from the host. If the host restarted, use its new private link or **Restart preview** in the [Mac app](../packaging/macos/README.md).

Run `node tests/ui-work.cjs` from the desktop directory after building the release binary. This independent test uses a real Rust session, an isolated task directory, a loopback model fixture and Chromium. It exercises cancellation, retry, saved results, removal, inspection consent, dictation revisions, single-controller exclusion and reconnect.

The same command runs `tests/ui-speech.cjs`. This test injects late transcript and audio packets at the WebSocket boundary. A Web Audio analyser samples the signal immediately before Chromium’s output device to check that Stop, incoming speech, overflow and disconnection silence queued playback. It does not measure physical speaker latency.
