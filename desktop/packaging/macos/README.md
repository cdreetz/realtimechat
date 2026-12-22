# Realtime Desktop for macOS

Use the Mac app with a private Linux inference server running on NVIDIA GPUs. The Mac captures speech, plays replies, handles built-in desktop commands and controls your apps. The server runs streaming speech recognition, planning, background model requests and voice synthesis. **The packaged client needs no local model files, CUDA setup or Python environment.**

## Start Realtime Voice

On the development Mac, open **Start Realtime Voice** in your home Applications folder. If another copy is running, save its drafts before choosing **Quit and Continue**. The launcher checks the app, local files and SDK before allocating a private Prime H200. A cold start took about 100 seconds in one test. Use **Cancel** to abandon setup.

![Compact voice control with microphone on](../../docs/voice53/hud-listen.png)

The 236 × 48 point bar sits at the top right, stays above other windows and leaves the keyboard with the front app. You can drag the bar, or use the menu bar icon. **Start voice** offers these modes.

| Mode | What happens |
| --- | --- |
| Listen & open apps | Say “Open Calculator.” macOS can activate an app without granting window control. You can ask which apps have visible windows. |
| Listen & control windows | Try “Open two new Chrome windows side by side.” This option requires window access. |
| Listen in preview only | Speech and configured online services run. Desktop actions are simulated. |

Allow the microphone if prompted. The microphone stays off until you choose to listen. The bar shows the current mode. Click the listening label to mute, or the red square to stop voice and actions. The global Stop shortcut is **⌃⌘.** when registered. Choose **… → Quit Realtime Voice** to close the connection and release the GPU. Muting and Stop leave the server allocated. The server has a 45-minute limit.

**Missing window control?** Choose **Start voice → Set up window control…** or **… → Window access…**. Click **Show App in Finder & Open Settings**. Drag the app icon from the guide into **Device Control and Data Access** (Accessibility on older systems), enable it, then click **Check access**. Grant permission to the exact copy of **Realtime Desktop** shown by the guide. After the check passes, turn off the mic and select **… → Listen & control windows**.

**Switch on but the app still reports denied?** Multiple local builds can have the same display name and bundle ID with different signatures. On this Mac a fresh Finder check passed for Build 22 and failed for Build 53 while Settings showed one enabled row.

1. Use **Check access** first. If the app passes but only its helper fails, keep the grant and check again after reopening the app.
2. If the app itself fails and you want to replace the old grant, select **Realtime Desktop** in the window-control list and click **−**. This removes the old permission. If **−** is disabled, quit Realtime Voice and reselect the row. [Apple’s reset guide](https://developer.apple.com/documentation/xcode/resetting-access-to-protected-resources-in-macos) also describes resetting one service for one app. This project does not change system permissions automatically.
3. Add the controller shown by the access guide and turn it on. With the app closed, use **+**, press **⇧⌘G** and paste the installed controller path below. For other installations, use the actual path shown by that build.

```text
~/Library/Application Support/Realtime Voice/Build 53/Mac Build 53/Realtime Desktop.app
```

**See what happened.** Choose **… → Show debug view** to see microphone, transcription, agent, tool and voice state, the transcript and individual tool receipts. Closing that window returns to the bar without starting a second session. Click a pending review on the bar to inspect it. “What am I looking at?” requires Screen Recording permission and a one-time screenshot review. Use **… → Check setup…** for screen and microphone access. The app does not watch the screen continuously.

### Rebuild the local Finder launcher

This is a locally signed installation for one Mac. It uses the Prime CLI installed via uv and its signed-in account. The commands below run from `desktop` and require the pinned ZIP, matching selected controller and verified GPU archive in `desktop/dist`.

```sh
bash packaging/macos/build_voice_starter.sh 53 --install
"$HOME/Applications/Start Realtime Voice.app/Contents/MacOS/StartRealtimeVoice" --preflight
```

The installer refuses to replace existing apps. It stages and verifies the numbered payload under `~/Library/Application Support/Realtime Voice/Build 53/`. The installed launcher uses this copy even when a development checkout selects another build. Its signed origin allows the duplicate-session dialog to identify a running development copy. Offline preflight requests no server. Omit `--install` to build a checkout-only launcher in `dist`.

## Start in preview

The following instructions cover the standalone controller and older development builds. In Build 53, open **… → Show debug view** for the keyboard panel and **… → Session settings…** to change providers.

1. Use a trusted build for your Mac’s architecture on macOS 13 or later. For distribution, use the Developer ID signed and notarized ZIP. Verify its SHA-256 checksum, extract **Realtime Desktop.app** and move it to `~/Applications`. Ad hoc builds are for development. See [build and install](#build-verify-and-install) for the source workflow.
2. Open **Realtime Desktop**. A fresh launch with no provider settings starts in **Preview only** with keyboard commands. Type “Open Calculator” and check that the action appears in the panel while your windows stay unchanged. This works without an inference server, provider token, microphone or Accessibility access.
3. Keep **Preview only** selected while testing speech. This mode simulates desktop actions. It still sends requests to a configured provider and can run real background jobs. API and remote speech sessions enable [public city forecasts](../../README.md#which-data-leaves-the-device) by default, including in preview. Launch with `RT_FORECASTS=0` to disable them.

Choose **Details** beside the planner name to see the configured transcription, planning, speech and background models. The Mac’s Rust engine handles supported commands directly. The planner can request additional tools. A gateway can report a bundled configuration during its authenticated check. A generic gateway alias alone cannot identify its models, so those entries can be unknown. This display does not test provider access.

### Try an app launch

On an unlocked Mac, open **Session settings**, select **Launch only** and choose **Apply and restart**. In Build 49 a connected preview without window access offers **Set up Launch only…**. It preselects the mode. Cancel keeps the preview active. Try typing “Open Calculator” and “Open Chrome” without a provider. A receipt distinguishes starting a new process, focusing a running app and finding it already in front. With a planner connected, try “Open Calculator and explain gravity.” The action receipt and answer arrive independently.

For movement, enable **Accessibility** for the installed app and choose full live control with **Launch only** off. After a successful “Open the calculator.” try “Move it to the top right.” Check the action receipt. If confirmation failed, identify the window explicitly. [Mac measurements](../../docs/validation.md#build-23-on-apple-silicon) include the retest in the Finder-launched app.

For a second test, ask “Find the latest email from Jeff and check the weather in Texas this weekend.” The forecast can finish while the search waits for your approval. Choose **Decline** to leave Gmail closed. See [the review walkthrough](../../docs/ui.md#try-a-question-during-a-review).

“Open Chrome” can reuse a window. “Open a new Chrome window” and “Open two new Chrome windows side by side” require full live control. A running Chrome must expose the English **File → New Window** command.

In [Build 39](../../docs/validation.md#build-39-on-macos) or later, try “Open a new Chrome window on the left and explain gravity.” After the placement receipt, try “Move it right.” Use the same Chrome window or return to the control panel between requests. Selecting another Chrome window invalidates the original reference. If the first placement fails, check Chrome before asking for another new window.

### Ask about the screen

“Can you see my desktop?” lists visible app names in either live mode. For screen contents, Build 27 can send a single reviewed screenshot to **Qwen3-VL-4B-Instruct Q4_K_M** on the private H200. The smaller Qwen3-1.7B Q8_0 model still handles conversation and background tasks. **Preview only** never captures the desktop.

1. Before starting a paid session, open the selected app directly on macOS 14 or later. In **Check setup**, check **Screen review**. Use **Screen Recording… → Request Access** when permission is missing, or **Open Settings**. This permission request takes no screenshot. Quit the app, then [start the voice shortcut](#try-voice-on-this-development-mac). The helper checks the permission at launch.
2. In **Session settings → Remote inference**, leave the alias as `qwen` and choose **Check server**. For private vision, look for **Ready · Private vision**. Select **Launch only**, leave full control off and choose **Apply and restart**. This mode needs no Accessibility permission. Confirm the **Vision** entry under **Details**.
3. Put a nonsensitive document on the main display. Type “What am I looking at?” or select **Start mic** and ask aloud. Choose **Capture once**, then **Expand preview**. The capture excludes Realtime Desktop, so windows behind it may appear. Check the whole image and the named destination.
4. Turn off **AI voice** before sharing if the answer could be sensitive. Choose **Decline** to discard the image or **Share once** to send it with the question. Spoken input already goes to the speech server for transcription.

A text-only private profile blocks capture. A [hosted planner](../../crates/gateway/README.md#optional-hosted-planning-with-private-speech-and-workers) can send the image to Prime Inference. A custom gateway can forward images even when its address is a local tunnel. If the destination is unexpected, decline.

### Match a button to the screen

Build 28 adds [reviewed button presses](../../docs/ui.md#review-a-visible-button) for macOS 14 and later. Follow the private vision setup above and select full **Live control** with Accessibility enabled. Check that **Details** shows the button example. “Click the blue button on my screen” asks for a local capture, then permission to share the image with Qwen3-VL. If the result matches a native control, verify the app and button name before choosing **Press once**. A plain drawing, unlabeled icon or website element may have no supported native button.

### Work with visible windows

**Check setup** identifies the build, mode and Accessibility status. To isolate desktop control from speech and planning, use typed commands with live control enabled. Try “List my windows” and pick a number, for example “Move window two to the left.” Numbers expire after 30 seconds. If the app cannot confirm focus, the receipt distinguishes a missing app window from an app that is still behind another window. [Window identification and limits](../../docs/host.md#other-visible-windows)

In preview and full live control the first example fills in “Open Calculator and move it to the top right.” Press Enter to submit. If macOS can’t confirm the launch, use **List my windows**. If Calculator appears, use its number or say “Move Calculator to the top right.” This makes a fresh request for an existing window. Unconfirmed launches do not authorize a move by pronoun.

With the mic off, **List my windows → Inspect** checks for supported buttons in that window. Inspecting a window by number stays local. Check the control before choosing **Review → Press once**. For optional planner assistance, see [numbered buttons](../../docs/host.md#numbered-buttons). The live macOS Accessibility checks still need a test account.

### Returning to the Mac

When the Mac or its displays go to sleep, or another login session takes over, the app retires the helper and removes the WebKit controller. This ends capture and playback and invalidates the conversation, approvals and pending foreground work. An action already submitted to macOS can still finish. Merely switching apps leaves the session available.

After wake, choose **Restart preview**. The button becomes available once the system, displays and your session are active again. The new helper has a fresh session link and starts with live control off. Check the provider connection and task list before starting the microphone or re-enabling live control. If the private launcher exited because SSH disconnected, rerun the launcher instead.

## Try voice on this development Mac

### Choose a verified development build

**Which app goes in Settings?** Double-click [Show Selected Voice App.command](../../Show%20Selected%20Voice%20App.command) to highlight the current **Realtime Desktop.app** in Finder. Drag that whole app into the permission pane. The shortcut leaves every app open and preserves your selection. Copies can have the same name and different signatures.

For the tested Chrome workflow, double-click **[Use Tested Build.command](../../Use%20Tested%20Build.command)**. It selects Build 43, checks window access and, if needed, reveals that exact app in Finder and opens the window permission pane. Drag the highlighted **Realtime Desktop.app** into **Device Control and Data Access** and switch it on. Earlier macOS versions call the pane **Accessibility**. Moving windows does not require Screen Recording.

After turning on the switch, return to the shortcut’s Terminal window and press **Return**. It checks the same signed app and its helper once. Look for **Window control passed**. If it still says access is needed, click **+** in the permission pane, press **Shift-Command-G** and paste the full path printed in Terminal. If an older copy has the grant, see [the steps for replacing an old entry](#start-realtime-voice).

The two shortcuts share a selection. A new ZIP alone does not change it. From the `desktop` folder, use these commands to select the tested Build 43 and see its exact location and permissions.

```sh
./"Set Up Realtime Desktop.command" --use-verified 43
./"Set Up Realtime Desktop.command" --compare-running
```

The first command requires the original `dist/RealtimeDesktop-43-macOS.zip`. It verifies a private copy against the digest in [verified_build.py](verified_build.py), checks its signature and build number, then stages it under `dist/Mac Build 43`. If the folder already exists, the signed app must match. No app is replaced. The selection applies to the next launch. An active voice session locks the selection. The supported numbers are 28, 42, 43, 46, 48, 49 and 50.

For help with the current selection, run `./"Set Up Realtime Desktop.command" --guide`. It checks window access for that exact copy and opens Finder and the permission pane if needed. Press **f** then **Return** to reveal the same app again. Press **Return** after switching it on to check once. This leaves the selected build unchanged.

After the window check passes, save your drafts in older copies and open **Try Realtime Voice.command**. If it offers **Quit and Continue**, review the listed copies. In Build 43, keep **Remote inference** selected, uncheck **Launch only**, check **Enable live desktop control for this session**, then choose **Apply and restart**. In Build 48 and newer choose **Live control** in the mode selector instead. Start the mic only when ready.

[Build 51](../../docs/validation.md#build-51-on-macos) adds a floating window-access guide. To try it with its original ZIP, run `./"Set Up Realtime Desktop.command" --use-verified 51`. When window access is missing, choose **Set up window access…** in the running app. Drag the guide's app icon into Settings or choose **Show in Finder**. Turn on the app, then use **Check access**. A successful check leaves the current mode unchanged.

To try paired Chrome placement during speech, select [Build 50](../../docs/validation.md#build-50-on-macos) with `./"Set Up Realtime Desktop.command" --use-verified 50` and its original ZIP. Use the guide to verify that copy before testing full control. **Use Tested Build.command** returns to Build 43.

To select [Build 49](../../docs/validation.md#build-49-on-macos) for voice, run `./"Set Up Realtime Desktop.command" --use-verified 49` with its original ZIP. Run `./"Set Up Realtime Desktop.command" --compare-running` to check whether the new selection has window access. A previous grant can remain attached to an older copy. The voice shortcut prints elapsed time every 30 seconds while waiting for a new private server in an interactive terminal. If startup fails, the shortcut reports the stage it could identify.

To try [Build 48](../../docs/validation.md#build-48-on-macos), use `./"Set Up Realtime Desktop.command" --use-verified 48` with its original ZIP. From a verified private preview without window access, **Set up Launch only…** opens Session settings. Choose **Launch only → Apply and restart**. This leaves the microphone off. Select **Start mic** when ready. The three modes are exclusive. Selecting a different build can require a separate window grant.

For the [combined Chrome, mail and forecast request](../../docs/validation.md#chrome-mail-and-weather-on-macos), use `./"Set Up Realtime Desktop.command" --use-verified 46` with the original Build 46 ZIP. **Launch only** can activate Chrome and offer the search without window control. The **Use Tested Build** shortcut selects Build 43 again.

In Build 46 the window control dialog shows the build and the full path to the running copy. When access is missing, choose **Show App in Finder & Open Settings**. Drag the highlighted app into the permission list and turn it on. When app access is allowed and only the helper fails, leave the grant in place and follow **Check setup**.

To restore Build 28, run `./"Set Up Realtime Desktop.command" --use-verified 28` with the original signed Build 28 app still in place. Build 42 can also be selected from its original ZIP. If your current selection is an installed app, first use the instructions below to switch back to its previous development selection.

For optional screen review, run **Set Up Realtime Desktop.command** to open the next permission pane. Check access for the copy you selected. A grant for Build 22 or 28 may only work for that copy. Save your work and quit other Realtime Desktop sessions before starting **Try Realtime Voice.command** so they release Global Stop.

### Keep setup and voice on one installed app

For Build 33 or later, install a trusted copy at `~/Applications/Realtime Desktop.app`. From the checkout’s `desktop` directory, run the first command once. The second command checks the selection without changing permissions.

```sh
./"Set Up Realtime Desktop.command" --use-installed
./"Set Up Realtime Desktop.command" --compare-running
```

**Try Realtime Voice**, **Set Up Realtime Desktop** and the direct private connector now select this exact installation. Double-click **Set Up Realtime Desktop.command** for help opening the appropriate settings pane. If another copy is already running, save your work and quit it before starting voice.

The selection records the build number and a digest of the launcher, helper, bridge and app metadata. A missing or changed installation stops the launch. After verifying an intentional update, run `--use-installed` again. A changed signature may require a new macOS grant. To return to the previous checkout selection, run `./"Set Up Realtime Desktop.command" --use-development`. This works even if the installed copy has been removed. The checkout installer also requires that step before it can replace an installed selection.

### Using a build from the checkout

For Build 28, look for **Build 28** in Terminal and in the app’s title bar. A local `dist/.voice-build` containing `28` selects `dist/Mac Build 28/Realtime Desktop.app`. The voice shortcut verifies that build number. Without the marker the voice shortcut opens `dist/Realtime Desktop.app`. Keep any older authorized copy installed. Quit it before launching another copy so it doesn’t hold Global Stop.

Starting with Build 32, private voice sessions use macOS Launch Services, the same launch method as the setup check. The signed bridge checks the selected app and waits for a new instance to finish launching. It rejects other running copies, a replaced binary or a missing bridge. Keep the Terminal window open during the session. Closing the connection asks only that new instance to quit. If the bridge disappears, the new app also monitors its exit. Earlier builds still use direct launches and may have different permissions in a voice session.

Build 33 hands off the private connection over a local socket. Both ends check the peer’s user and process ID. The bridge verifies the exact signed launcher before sending the configuration. Launch Services receives just the socket name and bridge PID. The shortcut waits for the remote preview panel to connect to its own helper before it confirms startup. This receipt says nothing about microphone, screen or control permissions.

For visual buttons, double-click **Set Up Realtime Desktop.command** in the checkout’s `desktop` folder. It verifies the selected app and checks permissions through Launch Services. It reveals the exact app in Finder and opens the missing pane in System Settings. On macOS 27, enable **Realtime Desktop** under **Device Control and Data Access**. Earlier versions call it **Accessibility**. Run the shortcut again for **Screen & System Audio Recording**. Quit and reopen after changing a grant. If the app isn't listed, drag the selected app into the pane or use the plus button to choose it. Only grant permissions to a copy you trust.

The setup shortcut requires a numbered build from 28 onward. It prints the selected voice build and its full path above the list of running copies. When the numbers differ, granting access to a running copy may leave the selected build without permission.

- Run `./"Set Up Realtime Desktop.command" --reveal` to select the verified app in Finder without launching a copy or opening Settings.
- Run `./"Set Up Realtime Desktop.command" --check-only` to check permissions through Launch Services without opening Finder or Settings. A nonzero result indicates missing access or a failed check.

- Run `./"Set Up Realtime Desktop.command" --compare-running` if you already enabled the app but setup still says access is needed. Compare **Selected for Try Realtime Voice** with **Running copy**. Two apps named Realtime Desktop can have different paths and grants, even with the same build number. Keep any working grant and use `--reveal` to locate the exact selected app.

If the comparison identifies a different app with access, leave it enabled. Use the **selected** app for the next step it prints. Window control comes first. Screen recording is only needed for visual features. When the app has access and its helper fails, use **Check setup** in that build and reopen the app.

The comparison checks fresh launches of the selected app and verified running copies from this checkout. It can check window access starting with Build 22 and screen access starting with Build 28. A successful comparison means the checks ran. Read each row for the actual grants. All three commands leave the voice selection and permissions unchanged. None takes a screenshot or starts a model.

If you see several entries named **Realtime Desktop**, choose the app selected in Finder. In the **+** chooser press **Shift-Command-G**, paste the entire path printed by the setup shortcut and press Return. Verify **Check setup** in the actual voice session too. A successful check in a development terminal can have different access from an app opened in Finder.

From the checkout’s `desktop` folder, run `./"Try Realtime Voice.command" --preflight` for a **free offline check**. It verifies the selected app and files, checks for other running builds and tests the bridge when present. Supported builds also report their Finder permissions. You can use Preview without screen and window access. No microphone opens and no screenshot is taken.

If another copy is running, save your drafts. An ordinary interactive launch can offer **Quit and Continue** when it verifies every running copy and no other voice session holds the lock. This needs the Swift command line tools. Review the build numbers and paths first. **Cancel** is the default. Continuing requests normal quits and may start a billed GPU. If a copy refuses to quit, the shortcut stops before requesting a server. If an alert expires, reopen the shortcut. The preflight and server check commands never ask an app to quit.

To quit manually, use Command-Q in each copy. For a windowless copy, find **RealtimeDesktop** in Activity Monitor, match the PID printed in Terminal and choose **Stop → Quit**.

With the Prime CLI installed via uv and signed in, double-click **Try Realtime Voice.command** and keep Terminal open.

- **Without `dist/.voice-preview`, both launch and this shortcut’s `--check-only` request one billed Prime H200 for up to 45 minutes.** A new server uses the Linux archive pinned in `try_voice.py` and downloads about 3.3 GB of extra vision weights. The shortcut requires a matching private vision profile before opening the app. Quitting requests release of this GPU. An interruption can leave it allocated until timeout.
- A valid `dist/.voice-preview` borrows an existing server with its current capabilities. It may be text-only. For an expired or invalid hint, press Return to stop or type `NEW` to request a billed GPU. A failed connection never triggers a paid replacement.

Wait for **Controller connected**, choose **Start mic** and grant microphone permission. Try “Open Calculator and open the editor on the left.” **Preview only** sends speech to the private server, plays replies and shows proposed desktop actions without reading or changing your windows. Background jobs and enabled forecasts make real requests. **Stop** ends capture. For actual window changes, [enable live control](#enable-live-control).

To test an actual launch, use **Session settings → Launch only → Apply and restart**. Keep the private server selected. Choose **Start mic** and say “Open Chrome and explain why the sky is blue during the day.” Chrome can come forward while you are still speaking. Window placement needs full live control. For a one-time screenshot, follow [Ask about the screen](#ask-about-the-screen).

## Connect to a private inference server

Starting with an empty H200 sandbox? [Deploy the Linux archive from your Mac](../../crates/gateway/README.md#deploy-from-the-mac). The installer uses an existing sandbox and starts the inference service there. To include the screenshot model, append `--private-vision` to the `provision.py` archive command. The installer checks the trusted archive digest and rejects older bootstraps without vision support before uploading. Manual provisioning defaults to the text-only planner. The app itself never allocates a GPU.

With a [prepared Prime sandbox](../../crates/gateway/README.md#start-from-the-h200-archive), run these commands from `desktop/` on the Mac with the Prime CLI signed in. Standalone `connect.py` and the voice shortcut both use the `dist/.voice-build` selection. This can point to the verified installed copy or a numbered build in `dist`. Without a selection, they open `dist/Realtime Desktop.app`.

```sh
python3 packaging/macos/connect.py "$SANDBOX_ID" --check-only
python3 packaging/macos/connect.py "$SANDBOX_ID"
```

To keep tasks running while the Mac sleeps, append `--server-tasks` to both commands. The launcher checks the private server’s task capability before starting. Tasks saved on the Mac remain on the Mac.

If your gateway uses [hosted planning](../../crates/gateway/README.md#optional-hosted-planning-with-private-speech-and-workers), add the matching `--model` to both commands. The gateway can forward text, including partial transcripts and tool results, to the hosted model. Only use a server whose routing you trust.

The first command checks readiness and closes the connection. The second holds a private SSH tunnel open while the native app runs in preview. It uses the service account's owner-only `~/rt/gateway.token` generated by the bundle and expects the alias `qwen`. A different alias requires `--model NAME`. The launcher passes the credential to the app in memory. Quit the app or press Control+C in the terminal when finished. The remote sandbox stays allocated until you terminate it or it expires.

On macOS both commands verify that the Prime CLI started a dedicated OpenSSH child and monitor its exit directly. The connection ignores ambient SSH settings and disables interactive prompts. If the launcher cannot identify the SSH process, it stops before sending the gateway credential. Check the installed Prime CLI or use a separately managed tunnel. When SSH exits during a session, the launcher closes the app. Reconnect to the same gateway to retrieve accepted server tasks.

### Configure the server manually

Get the gateway address, its access token and the exact chat model name from the server operator. The gateway must serve authenticated HTTP requests and WebSocket upgrades under `/v1`. Use the gateway token (`RT_GATEWAY_TOKEN` on the server) and planner alias (`RT_CHAT_MODEL` on the server). Keep upstream model credentials on Linux.

For a direct connection, use an HTTPS address such as `https://gpu.example.com/v1`. If the gateway runs on a Prime sandbox’s loopback interface at port 9041, you can instead forward a private port from your Mac. With `SANDBOX_ID` set to that sandbox, use a Mac terminal for the duration of the session.

```sh
prime --plain sandbox ssh "$SANDBOX_ID" -- -N -L 127.0.0.1:19041:127.0.0.1:9041 -o ExitOnForwardFailure=yes
```

Keep that terminal open while using the tunnel. Enter **`http://127.0.0.1:19041/v1`** in the app. If the Mac sleeps or the tunnel closes, re-establish it and check the server again. Control+C ends the forwarding session. Run the Linux service independently with a process manager, `tmux` or `nohup` so it survives a dropped SSH connection.

1. Open **Session settings** with Command+comma and choose **Remote inference**. Enter the server URL, access token and chat model. Leave credentials, queries and fragments out of the URL. A trailing slash after `/v1` is fine.
2. Choose **Check server**. The Mac sends an authenticated `GET /v1/health` with a five-second timeout and refuses redirects. This sends no audio, conversation or desktop data. **Ready · model matched** means the gateway returned HTTP 200, reported ready and named the selected model. **Ready · Private vision** also identifies a private vision profile for `qwen`. The check leaves the active settings unchanged.
3. To store work on the server, enable **Save and run background tasks on this server** and repeat **Check server**. Keep the **Remote inference** tab selected and choose **Apply and restart**. This replaces the local controller and clears the foreground conversation. **Controller connected** confirms that the panel connected to its Mac helper. **Private server configured** identifies the selected route. Use **Check server** to check current availability.
4. Select **Start mic** and approve microphone access. Ask “What color is snow?” Watch the transcript update and listen for a reply with **AI voice** enabled. Try a second question while the reply is playing to check interruption. This tests the speech path beyond the health check.
5. Try a desktop command in preview. Then use **Tasks** to request a short draft and keep talking while it runs. Check the [worker guide](../../docs/workers.md) for cancellation, storage and recovery.

| Check server result | What to try |
| --- | --- |
| Access denied | Check the private gateway token. A changed server URL requires a new token. |
| Check the model name | Use the exact planner alias, including capitalization. |
| Server tasks unavailable | Confirm that the gateway is configured with an isolated worker and writable private task directory. |
| Backend unavailable | The gateway returned HTTP 503. Check the planner and any separately configured worker backend on Linux. |
| No reply within 5 seconds or connection failure | Confirm the server address and tunnel, or check the HTTPS certificate and proxy. |
| Invalid server response | Check that the URL ends in `/v1` and reaches the gateway’s health endpoint directly. |

### What the server receives

The server receives speech detected by the Mac, including a short lead-in, and text needed for planning, task requests and voice replies. Planning can begin from partial speech. Tool results can include desktop context and control labels you approve sharing. Use a trusted gateway and check how its operator routes and retains requests. **Stop** interrupts the current turn. Content already sent may remain with the provider.

The launcher holds the remote token in memory and passes it to the Rust helper through the child environment. The app does not save it to Keychain. Leaving the token blank reuses the active token only for the same server address. The Mac sends one gateway credential for all remote services and ignores an ambient `OPENAI_API_KEY` on this route. Switching tabs and applying changes replaces the provider selection. A failed server request never automatically switches to another provider.

For a launch configured outside the UI, supply `RT_REMOTE_BASE_URL`, `RT_REMOTE_API_KEY` and `RT_REMOTE_MODEL` together in the app’s launch environment. Keep secrets out of shell history and source control. Finder does not inherit a terminal’s environment. The token must be 16–4096 visible ASCII characters without spaces. The model name accepts 1–128 ASCII letters, digits and `._/:-`. Remove all chat, worker, warm-up, GGUF, Whisper, Piper and other speech provider settings before launching with these variables. Missing or mixed settings stop startup. A new launch still starts in preview.

By default the Mac saves objectives and answers as plain text. Restarting the helper interrupts queued and running remote jobs in that local store. Check the destination before selecting **Retry**, especially when reusing a tunnel.

With **Save and run background tasks on this server** or `RT_REMOTE_TASKS=server`, the private gateway stores new tasks in plain text. Every holder of its bearer token can see the whole queue. Disconnecting the Mac leaves accepted tasks running. Reconnect to the same gateway to read the results. A server restart requires a fresh helper session. The default Prime sandbox disk can disappear on expiry. See [worker storage and recovery](../../docs/workers.md).

## Enable live control

1. Choose **Check setup → Window access…** and open Settings. Build 22 calls the button **Accessibility…**. Finder selects the actual app. Drag that app into **System Settings → Privacy & Security → Device Control and Data Access** (called **Accessibility** on older systems). Enable its switch. Return to the app and reopen if prompted. In **Check setup**, verify the app is allowed and the helper passed. In Build 48, choose **Session settings → Live control → Apply and restart**. Older builds use two checkboxes. Clear **Launch only** and select **Enable live desktop control for this session** before applying.
2. The launcher checks the bundled helper with `--check-host`. If the helper lacks access, the app falls back to preview. Confirm **Live control** in the panel before expecting real actions.
3. Say “Open Calculator”. In live control, actions can begin while you speak. Review control labels and destinations before approving inspection, activation or dictation.
4. Choose **Stop** in the toolbar or press Control+Command+period to stop the foreground turn, microphone, voice replies and pending approvals. If the toolbar reports a shortcut conflict, use the button. Close any older copy when safe. Build 23 retries the shortcut when you return or use **Check setup**. Escape works in the panel. Actions already handed to macOS may finish. Cancel independent background work from its own **Tasks** row.
5. **Restart preview** returns to simulated desktop actions while keeping the current provider settings. Close the window or quit to end the Mac helper. The app installs no login item or background service.

## Check setup privately

**Check setup** shows the local controller and permission state, last helper access check, configured provider types and last launch problem. It makes no provider request. Its selectable report uses fixed error descriptions and excludes keys, session links, addresses, paths, task text and transcripts.

If the microphone is denied, open **Check setup → Microphone** and allow the installed app. WebKit may still ask for access when you choose **Start mic**. Keyboard control remains available. If the panel disconnects, choose **Reconnect** or **Restart preview**, verify the mode and start the mic again. If the task store is busy, close the other session using that store. For more detail see [the panel guide](../../docs/ui.md).

## Build, verify and install

Use a macOS 13 or newer build host with Xcode command line tools, Python 3, a current Rust toolchain and a logged-in graphical session. Use the native toolchain for the host architecture. Run these commands from the desktop directory.

```sh
packaging/macos/build.sh
packaging/macos/smoke.sh
packaging/macos/install.sh
```

The default client uses `RT_LOCAL_ASR=0` and excludes local Whisper. Remote speech works in this build. For an optional build with on-device recognition, install CMake, Clang and libclang and use `RT_LOCAL_ASR=1 packaging/macos/build.sh`. Neither build bundles model weights.

The script produces `dist/Realtime Desktop.app` and `dist/RealtimeDesktop-macOS.zip`. It tests URL validation, model routing, server check responses, diagnostic redaction and child shutdown, generates the icon, compiles the Swift launcher, Launch Services bridge and Rust helper, then signs and verifies all three. Development builds are signed ad hoc by default. A successful development build replaces any previous release in `dist` and removes its obsolete checksum.

The smoke check launches the bundle in preview, verifies that WebKit recognizes the navigation and media permission delegates, requires the panel to authenticate, checks that the address fragment is gone and verifies the native emergency stop and clean helper exit. It checks for local commands, keyboard input, no managed model status, hidden tasks and disabled voice replies. It ignores provider settings, skips global shortcut registration and denies all media capture requests. A successful smoke test gives no assurance that an external model or server executable works.

Build 30 and newer also drive the visible preview controls from a WebKit test. A streamed draft must produce an early Calculator preview, a single left placement after submission and a local answer. Stop must cancel the next proposal. The restarted preview must have no conversation, actions or pending requests. The archive audit repeats the check through Launch Services. Use `--allow-legacy-smoke` only to inspect an older archive. Its report will identify the missing coverage.

The embedded WebKit page loads the bundled `/mic.js` AudioWorklet from its own loopback server. A zero-valued source feeds the processor with no connection to playback. The test checks consecutive 960-byte silent packets and acknowledges the first two. It then withholds acknowledgements and expects exactly twelve further packets before the processor reports an overrun. This exercises the queue limit and the return path for acknowledgements. Missing worklet support, incorrect packets or a five-second timeout fail the check. No microphone, camera or user input is involved.

The installer verifies the signature and copies the app into `~/Applications`. The commands above assume no numbered voice selection. If `dist/.voice-build` selects a numbered build, the installer stops and prints the command for the selected copy. For example, use `packaging/macos/install.sh --selected 28` when the voice shortcut selects Build 28. A mismatch or a changed source stops installation. Quit a previous installation and add `--replace` to update it.

Installation leaves the development shortcuts pointing at their original copy under `dist`. [Select the installed app](#keep-setup-and-voice-on-one-installed-app) to use that copy for setup and private voice. Check permissions in the copy you launch. Ad hoc updates may require a fresh privacy grant. For distribution to other Macs, use a Developer ID build and the notarization step below.

## Replay speech through the packaged Mac panel

Use an unlocked Mac, Python 3.11 or newer with websockets 15, and a private Prime server running the `prime-vision-small-en-v1` profile. The [fixture recipe](../../tests/placement_voice.py) specifies the exact PCM file. The preview checks the ZIP digest and recording digest before use.

```sh
python3 -IB tests/mac_voice_preview.py "$ZIP" --sha256 "$DIGEST" \
    --preview "$SANDBOX_ID" --clip "$CLIP"
```

The test feeds synthetic speech through WebKit's audio worklet. It checks the two early Calculator previews, a spoken answer, a typed follow-up that refers to the same window and Stop during a proposal. Device capture, audible playback, live controls and online forecasts stay off. A loopback relay limits model requests to the fixture and reports counts. [Results and limits](../../docs/validation.md#build-32-mac-voice-preview)

For Build 33 or later, append `--via-bridge` to include the signed Launch Services path and its panel receipt. This rejects a missing or unmarked bridge. To test abrupt bridge loss during a pending speech connection, run the following offline check on the same test Mac.

```sh
python3 -IB tests/mac_bridge_disconnect.py "$ZIP" --sha256 "$DIGEST" --clip "$CLIP"
```

The test accepts one loopback connection without reading its contents, signals only its own extracted bridge and watches for the exact three processes to exit. The preview remains isolated from other app installations.

## Check a real window through the conversation panel

Use an isolated, unlocked test Mac. The [Calculator test](../../tests/mac_calculator_panel.py) compiles a separate WebKit controller and an independent macOS observer from this checkout. The controller loads the panel from the verified ZIP's helper. It requires a single visible, standard Calculator window on the main display with room to move left. Keep it away from the top left initially. The foreground app must be stable. Use the same trusted archive, digest, synthetic recording and isolated private server as above.

```sh
python3 -IB tests/mac_calculator_panel.py "$ZIP" --sha256 "$DIGEST" --probe
python3 -IB tests/mac_calculator_panel.py "$ZIP" --sha256 "$DIGEST" \
    --clip "$CLIP" --move-calculator "$SANDBOX_ID"
```

The first command checks access and window identity without moving anything. The second brings Calculator forward, requests left placement during the recorded speech and checks a typed “Move it to the top right.” It verifies the resulting positions, presses Stop during an incomplete draft and attempts to restore the original position and focus. Leave the desktop alone during the run. If identity changes, the observer can refuse restoration. Check both restoration flags before another run.

Device capture and audible playback stay disabled. The controller can only feed the pinned clip. The relay forwards only literal command prefixes, drops known unstable fragments and rejects other mismatches. Adding `--silence-ms 60` inserts three silent audio frames before speech. Keep failures when comparing offsets. A late move fails the run even if the positions are correct. Timing starts at the first outgoing audio frame. Each evidence row records milliseconds since the relay saw audio, a fixed phrase category, delivery status, time spent checking it in milliseconds and whether the recognizer had received a commit.

An app launched from Finder can have different permissions from the directly tested helper. Verify Finder access separately using **Check setup**.

### Check private vision without screen access

For a synthetic visual check, build the Mac Rust tests with `cargo test --release --locked -p realtime-desktop --no-run`. Use the executable path printed for the app test in the command below. An authenticated private vision sandbox is required. The test uses compiled images, checks the reviewed answer, verifies the label and position of the requested button and checks two missing targets. It simulates the three review decisions and a press. It cannot test actual screen capture or native button activation.

```sh
python3 -IB tests/mac_visual_button.py "$SANDBOX_ID" --app-test "$APP_TEST" --synthetic-only --repeat 3
```

## Test the exact ZIP

Use an isolated, unlocked Mac test account and a trusted ZIP. The check runs code from that ZIP. An ad hoc signature alone cannot authenticate the publisher. Supply a SHA-256 digest obtained independently from the builder when accepting a transferred artifact. Run the following from the desktop directory with Python 3 and the Xcode command line tools.

```sh
python3 packaging/macos/acceptance.py dist/RealtimeDesktop-macOS.zip
```

The script extracts a private copy with `ditto`. It verifies the signatures, host architecture, icon, microphone description, dependency inventory and every listed notice. It checks that all bundled executables declare macOS 13.0 as their minimum OS and that this agrees with `Info.plist`, even on a newer test Mac. Add `--expect-local-asr` only when testing a build that must include local Whisper. Such a build must include the signed record of the build-time CPU flag audit. The check does not rerun CMake or load a speech model.

Build 32 adds a silent launch check before the previews. The signed bridge starts a windowless AppKit process, verifies its identity and requests shutdown. Build 33 also passes a synthetic loopback configuration through the private channel and requires the app to validate it. This check uses no real credentials and starts no desktop helper. The audit measures control permission separately.

Expect two preview launches in sequence. The first runs the extracted executable directly with an isolated environment. After it exits successfully, the `launch_services` check uses `/usr/bin/open -n -W` with the exact path to the extracted app. This exercises the macOS launch path without asking the system to find an installed copy by name or bundle identifier. Each launch gets 45 seconds. The second launch must write both success markers to its own fresh, private output file. Neither the first run's output nor Launch Services' exit status alone can pass the check.

On each launch, AppKit must authenticate to its own server, remove the token from the URL, pass the silent AudioWorklet check and acknowledge Stop. A private notification center then simulates overlapping system sleep, display sleep and login switching. The first helper must exit successfully. After all three return events, the test activates **Restart preview**, verifies a fresh authenticated session, invokes Stop again and requires a second clean exit. No system power event is sent.

The audit discards the temporary output files and excludes paths and raw diagnostics from its JSON report. If Launch Services fails or times out, cleanup looks for processes using the extracted executables and verifies the executable path before signaling a process. It skips other installations. A failed check still requires attention if the test account prevents the audit from identifying or stopping a remaining test process.

For Build 22 and newer the audit launches the extracted app through Launch Services with `--check-access`. It verifies the build number, the app's Accessibility decision and the bundled helper's preflight under that app. It also checks the helper separately with `--check-host` under the command-line launcher. During preview, `app_access` or `host` can be `unavailable`. Both `--require-host` and `--live-calculator` require both checks to pass. A missing or malformed access report always fails. Older archives require their matching audit script and a separate manual app permission check.

For a release check, use the final stapled ZIP and configure Accessibility on the isolated test host first. This next command **opens or focuses Calculator** and inspects supported buttons. It leaves Calculator open, presses no buttons and never sends labels to a model. It also requires Developer ID signatures, stapling and Gatekeeper acceptance. The system tools may contact Apple to validate trust. For an ad hoc live test, omit `--require-notarized`.

```sh
python3 packaging/macos/acceptance.py dist/RealtimeDesktop-macOS.zip \
  --sha256 "$EXPECTED_SHA256" --require-notarized --live-calculator
```

Standard output contains a single JSON report with fixed check names, artifact metadata and a recovery hint on failure. Exit zero with `preview_passed` covers the preview path. Only `calculator_passed` confirms the optional helper inspection. Exit one identifies the failed check. The report excludes file paths, raw child logs, account names, addresses, session links and control labels. No screenshot or microphone recording is taken. The script passes no provider settings and removes the extracted copy on exit.

Accessibility decisions can differ between a command-line test launcher and an app opened from Finder. Verify the installed app separately with **Check setup** and a microphone, then test an ordinary spoken request and global Stop. The offline tests in `python3 packaging/macos/test_acceptance.py` use simulated system tools and synthetic archives, so they can also run on a Linux build host.

The [installed helper check](LIVE_CHECK.md) exercises a real Calculator window on a disposable Mac. It measures when the window is visible relative to the final typed transcript, then verifies focus and movement independently. Run it only in the dedicated test environment described there.

## Optional local planning and other providers

The **Keyboard and other providers** tab is separate from **Remote inference**. On a clean launch, leave OpenAI disabled and any local model field blank for keyboard commands alone. Applying this tab clears the active remote selection. A custom planner configured in the launch environment can still process requests on this tab.

### Prime Inference text preview

Quit the app and use a clean launch environment. Supply `RT_CHAT_API_KEY` through a private environment or secret manager. For team billing, also supply `RT_PRIME_TEAM_ID` (1–128 ASCII letters, digits, hyphens or underscores). Never print keys, paste them into commands or commit them. Use a separate private `RT_STATE_DIR` for each team so saved tasks stay separate.

```sh
(
  export RT_CHAT_BASE_URL=https://api.pinference.ai/api/v1
  export RT_CHAT_MODEL=qwen/qwen3-30b-a3b-instruct-2507
  export RT_STATE_DIR="$HOME/Library/Application Support/RealtimeDesktop/Prime-team-a"
  "$HOME/Applications/Realtime Desktop.app/Contents/MacOS/RealtimeDesktop"
)
```

Keep **Preview only** and leave OpenAI disabled. The model above and `openai/gpt-oss-20b` both passed the Mac helper’s synthetic [hosted preview](../../tests/hosted_preview.py) for streamed text, a simulated Calculator action and a background draft and review. Hosted requests can incur charges.

The helper sends `X-Prime-Team-ID` only to the exact URL above, with an optional trailing slash. Shared workers inherit the planner key and team header. Setting `RT_WORKER_BASE_URL` creates an independent client with no team header, even for the same URL. Supply its own `RT_WORKER_API_KEY` if needed and use `RT_WORKER_MODEL` to override the model. Unset `RT_PRIME_TEAM_ID` before switching providers.

### Managed local planning

Use a trusted, compatible macOS build of `llama-server` and a GGUF model that supports tool calls. The server must support Unix socket paths in `--host`, `--jinja`, `--reasoning off`, `--no-ui`, `--no-slots` and `--load-mode none`. It runs with your account’s permissions. The app’s signature covers the bundled helper. Verify external software and weights separately.

Quit the app first. Set both absolute paths in the launch environment. A Finder launch does not inherit a terminal’s shell settings. To test the installed app, replace the example paths and run the executable directly from a terminal in an isolated, logged-in Mac test session.

```sh
(
  unset RT_CHAT_BASE_URL RT_CHAT_MODEL RT_CHAT_API_KEY RT_PRIME_TEAM_ID RT_WARM_PLANNER
  unset RT_WORKER_BASE_URL RT_WORKER_MODEL RT_WORKER_API_KEY
  unset RT_REMOTE_BASE_URL RT_REMOTE_API_KEY RT_REMOTE_MODEL RT_REMOTE_TASKS
  RT_LLAMA_SERVER="/absolute/path/to/llama-server" \
  RT_GGUF_MODEL="/absolute/path/to/model.gguf" \
  "$HOME/Applications/Realtime Desktop.app/Contents/MacOS/RealtimeDesktop"
)
```

The launcher rejects a missing or relative path and any of the conflicting settings unset above, even an empty value. The helper checks the files. A configuration error stops startup. **Check setup** gives a redacted hint. Relaunch with corrected settings. **Restart preview** keeps the same launch environment.

The helper starts the planner on a private Unix socket. Check for **Local GGUF**, **Planner ready** and **Workers on standby**. The separate worker server starts on demand when the first background job needs it. Allow memory for both. During startup, try “Open Calculator” in preview. Then ask a conversational question, start a draft in **Tasks** and check that **Workers ready** appears and the draft completes. If a server repeatedly fails, its indicator shows **failed**. Check the executable, model, supported flags and available memory before restarting. There is no automatic switch to a remote planner.

Managed planning and workers need no API key. In this mode **Use OpenAI for speech** enables only speech paths without a local override. Without local Whisper, the microphone sends audio to OpenAI. Without local Piper, enabled voice replies send text to OpenAI. Leave OpenAI off to keep unconfigured speech paths disabled. When both local speech paths are selected, the launcher withholds the OpenAI key and omits `--api` even if the checkbox is on. The helper clears inherited credentials before starting the model processes.

### Other provider settings

Outside managed GGUF mode, this tab passes through the chat, team, worker and warm-up variables from the example above. Both options on this tab support `RT_STATE_DIR`, `RT_ASR_MODEL`, `RT_VOICE_MODEL`, `RT_PIPER_PYTHON` and `RT_PIPER_MODEL`. A local Piper voice requires a trusted Python executable, the voice model and its adjacent JSON configuration.

In a build with Whisper, use **Choose local speech model** or `RT_WHISPER_MODEL` to supply a compatible GGML file. The default build refuses to start if that variable is set. Unset it and relaunch to use the remote server. The smoke test ignores all provider configuration.

When enabled, OpenAI can receive text, app context and task requests, plus audio and voice reply text on speech paths with no local override. API charges may apply. With the OpenAI checkbox enabled and no entered key the app tries the active key, Keychain and then `OPENAI_API_KEY`. Only a newly entered OpenAI key can be saved using the optional checkbox. The launcher uses the [default macOS keychain](https://developer.apple.com/documentation/technotes/tn3137-on-mac-keychains) and makes no device-only storage guarantee. **Remove saved OpenAI key** deletes the app’s Keychain item. Revoke credentials separately with the provider and clear any launch environment value.

### Optional OpenAI key test

Open **Session settings → Keyboard and other providers** and choose **Test OpenAI key**. You can leave OpenAI disabled. Entering a key tests that key. A blank field tries the active OpenAI key, then Keychain, then `OPENAI_API_KEY`. A Keychain read error stops the check. The app never substitutes a private server token or custom provider key.

Only clicking the button sends an authenticated `GET https://api.openai.com/v1/models`. The five-second request uses an ephemeral session without redirects, cookies, cached responses or stored credentials. It sends no audio, chat or desktop data. The app displays a fixed status and keeps the key and response body out of the result. Editing the key, closing the dialog or suspending the Mac cancels a pending test. Opening settings stops the foreground turn as usual. Testing leaves the helper and applied settings alone and never saves the key, even with the Keychain box checked.

| Result | Meaning |
| --- | --- |
| Models listed | OpenAI returned a model list. Chat, microphone transcription and voice access are still untested. |
| 401 | OpenAI rejected the credential. Check which key was selected. |
| 403 | The request was forbidden. Check the key’s permissions and project access. |
| 429 | A rate or quota limit was reached. Check usage before retrying. |
| Timed out | The check did not finish within five seconds. Verify connectivity and try again. |

## How the Mac controller shuts down

The launcher reads the session URL on a private stdout pipe. It accepts only an exact loopback origin with a per-launch token and confines navigation to that controller. This local token is distinct from the server access token. Provider credentials stay out of JavaScript, process arguments, preferences and the session link. WebKit uses a nonpersistent data store. The launcher checks the app’s selected provider and desktop mode on connection and reconnection, rejects camera and cross-origin capture, and permits a microphone prompt only in a voice-enabled session.

The launcher sends **Stop** directly to the authenticated Rust helper. The helper interrupts the foreground turn immediately. It ignores queued foreground commands until the panel acknowledges the latest Stop with its unique receipt. If the controller disconnects first or fails to acknowledge within 900 ms, the endpoint returns HTTP 503. On disconnect the helper rejects replacement controllers until the original deadline. A delayed login on a socket opened during that interval must discard queued input before acting. An acknowledgement from a different connection cannot complete the original request.

Before opening **Check setup**, **Session settings** or the saved-key removal flow, the launcher stops the current foreground turn. If a helper session exists, it waits for an authenticated Stop receipt first. It ignores repeated requests for those dialogs while waiting. Canceling a dialog leaves the mic off. Independent tasks can continue.

The launcher requires HTTP 204 from its own Stop endpoint and closes the helper and panel on failure. Restart and quit explicitly release WebKit capture and suspend playback. The launcher closes the helper’s input pipe and waits for exit off the UI thread before starting a replacement. It sends a termination signal after 1.5 seconds if necessary and forces exit after three seconds if the process is still running.

## Optional native Keychain check

Use a **disposable Mac test host and account** with an unlocked login keychain and the Xcode command line tools. Sign in as that account without root privileges. Do not use a personal account or supply an API key. The two opt-ins below attest that the account is disposable. The script cannot determine that automatically. Run from `desktop/`.

```sh
RT_DISPOSABLE_MAC=1 sh packaging/macos/test-keychain.sh --disposable-test-account
```

This separate, ad hoc signed executable uses the app’s Keychain operations with test-only service and account names generated for each run. Its compiled query cannot address the app’s saved credential. It atomically creates a fresh item, verifies the first random value, replaces it with a second random value, verifies it, deletes the item and checks for absence. An initial collision stops the check without changing the existing item. The script reports only a fixed outcome. A successful run exits zero.

After creation the check attempts cleanup on errors. A forced interruption or Keychain failure can leave a dummy item. Discard the test account afterward. This verifies the default Keychain operations in one process. Access across installed app upgrades and signing identities requires a separate release test. Normal builds, launch, smoke and ZIP acceptance never run this check.

## Signed distribution

Use a trusted Mac with a Developer ID Application certificate and a preconfigured notarytool Keychain profile. The build requires a dotted three-part release version and a monotonically increasing numeric build number. Set `RT_SIGN_IDENTITY`, `RT_NOTARY_PROFILE`, `RT_VERSION` and `RT_BUILD` in that environment, then run `packaging/macos/release.sh`. No secret belongs in the repository or command history.

This explicit release step builds in a private staging directory, checks the Developer ID requirement for the app and both helpers, submits the signed archive to Apple and waits for acceptance. After stapling the ticket it repacks the ZIP. The acceptance script extracts that final archive, checks its SHA-256, signatures, signed microphone entitlement, ticket and Gatekeeper assessment, then runs the preview checks. Use a logged-in graphical session. The previous output stays in place during these checks.

Starting in Build 31, the signed identifiers are `com.cdreetz.RealtimeDesktop` and `com.cdreetz.RealtimeDesktop.helper`. Build 32 adds `com.cdreetz.RealtimeDesktop.bridge`. The [signing check](signing.py) requires the same Developer ID team on all three executables before submission and during the final release audit. Ad hoc builds still require separate permission checks after every rebuild. A matching identifier alone does not establish that a grant carried over.

Only distribute the final ZIP and matching SHA-256 checksum after the command succeeds. Verify the pair with `shasum -a 256 -c RealtimeDesktop-macOS.zip.sha256` from the folder containing both files. The script does not upload to a public distribution channel. Run the live microphone, Calculator and global Stop checks on a second Mac before release. The smoke test covers neither microphone permissions nor Accessibility behavior.
