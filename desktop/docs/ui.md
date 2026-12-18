# Voice and keyboard controls

Use the session link printed by the Rust app. The token is in the URL fragment and the panel removes the fragment on load. The panel keeps it in session storage so you can reload the tab while the same server is running. Treat the original link like a password. No API key goes into the page.

**Preview only** means actions are simulated. **Live control** means they can change the host running the Rust app. The browser’s own desktop can be a different machine. Check the mode before speaking or turning on streaming input. The text above the controls names the mode even when the agent is busy.

## Try the overlap

1. In preview mode, turn on **Stream while typing**. This switch starts off. Selecting an example only fills the input.
2. Type “Open the editor on the left”. Then continue with “ and open Calculator”. Keep the input open. A step marked **Early** has been dispatched before the final transcript. Press Enter to finish.
3. Turn off streaming. Send “Type in editor Hello from Realtime”. Check the exact text and target in the review strip. Choose **Decline** or **Allow once**.
4. Send “What’s open?” to check which supported windows the host can see. The action log shows the result. The normal command path works without a microphone.

**Start mic** asks the browser for permission. The panel identifies where your audio goes. With local speech recognition, the Rust host processes microphone audio on that machine. With API recognition, the Rust host forwards audio to the speech service. Local recognition applies to microphone audio only. If an API planner or AI voice is enabled, transcript or reply text may still go to that service.

The browser requests echo cancellation. Use headphones if replies trigger speech detection. Speech can change the provisional transcript. A recognized clause can act while you continue speaking. An action that already happened is not undone when the transcript changes. Incoming speech cuts playback when the server detects it. Turn off **AI voice** for silent replies. If voice input is unavailable, **Type** focuses the keyboard.

Use **Stop** or Escape in this tab to cut playback, stop microphone capture and request cancellation. This shortcut is local to the page. An OS action already dispatched may complete. Sending keyboard input pauses microphone capture to keep two input sources from competing for one turn. Streaming keyboard input on a live desktop can move focus to another application while you are typing. Leave streaming off for ordinary text entry. On disconnection the mic shuts down and the panel does not replay past input. Reload to start a new session.

## Timing and transport

The previous browser client buffered about 128 ms of mono Float32 audio before encoding it as base64 JSON. This client uses an AudioWorklet and transfers 20 ms of mono signed little-endian 24 kHz PCM per binary frame (480 samples, 960 bytes). Fractional input sample positions carry between render quanta. These are packet sizes. End-to-end latency also includes capture, inference, network and host time. The browser stops capture if worklet messages or outgoing audio fall behind by about 250 ms.

Replies use the same PCM format. The first packet gets a 12 ms scheduling lead, with subsequent packets scheduled on the same Web Audio clock. After two consecutive loud mic packets the browser briefly lowers playback volume while the server detects speech. Cancellation stops every scheduled source and discards incomplete samples. Playback is bounded to 30 seconds ahead or 2,048 outstanding sources. The action list and conversation each retain 100 rows in memory. The timing panel shows the latest value for each server metric in milliseconds. It does not measure when the speaker produced sound or when an OS window became visible.

## Verification

From the desktop directory, run the tests on the build host.

```sh
node --test ui/tests/audio.test.cjs
# Start the app in preview mode without API credentials.
# Set url to the tokenized session link the app printed.
node tests/ui.cjs "$url"
```

The first suite needs Node 18 or newer. The browser suite uses playwright-core and Chromium at /usr/bin/chromium (override with CHROMIUM_PATH). It launches Chromium with a fake microphone in an isolated test environment. It checks early dispatch, deduplication, approval, decline, Escape, narrow layout and worklet output, and saves screenshots under /tmp/ui-*.png. It does not call a speech API or control a live desktop.

## Actions, editing and tasks

**Inspect** asks whether to share visible control names and roles in one app with the planner. Review private labels before approving. **Activate** is a separate decision. It shows which control the agent wants to press. **Edit** on a proposed insertion declines the old request, switches off keyboard streaming and copies the text into the composer. Use Shift+Enter for line breaks. Sending the revision creates a new review.

With a planner configured, open **Tasks** to send an objective to the worker model. You can also say “Work in the background on drafting a short introduction.” Workers have no desktop tools. The task list shows the saved objective, state and result. Expand an item to see **Cancel** while it runs, **Retry** for an unfinished task or **Forget** for a completed or stopped one. Confirm removal to delete the saved entry. A retry sends the objective again and can incur charges. The panel’s foreground **Stop** leaves worker tasks alone.

The Rust host stores task state separately from the conversation. On macOS the default directory is `~/Library/Application Support/RealtimeDesktop/Tasks`. On Linux it is `~/.local/state/realtime-desktop`. A task running during a server exit can appear as interrupted at the next launch. Check the state before retrying. A worker provider may retain its own records even after you forget a local task.

Use **Reconnect** to attach to the same running host after a lost connection. The new session starts with microphone and keyboard streaming off. No input or approvals are replayed. Earlier messages in the tab remain visible for reference. The task list refreshes from the host. If the host restarted, use its new private link or **Restart preview** in the [Mac app](../packaging/macos/README.md).

Run `node tests/ui-work.cjs` from the desktop directory after building the release binary. This independent test uses a real Rust session, an isolated task directory, a loopback model fixture and Chromium. It exercises cancellation, retry, saved results, removal, inspection consent, dictation revisions, single-controller exclusion and reconnect.
