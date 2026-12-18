# Realtime Desktop for macOS

The application opens a private controller in an AppKit window. The embedded Rust process owns recognition, planning and desktop actions. The app starts in preview and asks before enabling live control. It does not start at login or register a background service.

## Build, verify and install

Use a macOS 13 or newer build host with Xcode command line tools, Python 3, a current Rust toolchain and a logged-in graphical session. Build for the host architecture. For local speech recognition also install CMake, Clang and libclang. Run these commands from the desktop directory.

```sh
packaging/macos/build.sh
packaging/macos/smoke.sh
packaging/macos/install.sh
```

The default build includes local recognition. Set `RT_LOCAL_ASR=0` for a smaller build without Whisper. Both builds support local GGUF planning. Model weights and the llama-server executable are separate. The script produces `dist/Realtime Desktop.app` and `dist/RealtimeDesktop-macOS.zip`. It tests URL validation, model routing, diagnostic redaction and child shutdown, generates the icon, compiles the Swift launcher and Rust helper, signs both and verifies the result. Development builds are signed ad hoc. A successful development build replaces any previous release in `dist` and removes its obsolete checksum.

The smoke check launches the bundle in preview, verifies that WebKit recognizes the navigation and media permission delegates, requires the panel to authenticate, checks that the address fragment is gone and verifies the native emergency stop and clean helper exit. It checks for local commands, keyboard input, no managed model status, hidden tasks and disabled voice replies. It ignores provider settings, skips global shortcut registration and denies all media capture requests. A successful smoke test gives no assurance that an external model or server executable works.

The embedded WebKit page loads the bundled `/mic.js` AudioWorklet from its own loopback server. A zero-valued source feeds the processor with no connection to playback. The test checks consecutive 960-byte silent packets and acknowledges the first two. It then withholds acknowledgements and expects exactly twelve further packets before the processor reports an overrun. This exercises the queue limit and the return path for acknowledgements. Missing worklet support, incorrect packets or a five-second timeout fail the check. No microphone, camera or user input is involved.

The installer verifies the signature and copies the app into `~/Applications`. Quit a previous installation and use `packaging/macos/install.sh --replace` to update it. Ad hoc updates may require a fresh privacy grant. For distribution to other Macs, use a Developer ID build and the notarization step below.

## Test the exact ZIP

Use an isolated, unlocked Mac test account and a trusted ZIP. The check runs code from that ZIP. An ad hoc signature alone cannot authenticate the publisher. Supply a SHA-256 digest obtained independently from the builder when accepting a transferred artifact. Run the following from the desktop directory with Python 3 and the Xcode command line tools.

```sh
python3 packaging/macos/acceptance.py dist/RealtimeDesktop-macOS.zip --expect-local-asr
```

The script extracts a private copy with `ditto`. It verifies both signatures, host architecture, icon, microphone description, dependency inventory and every listed notice. A local Whisper build must include the signed record of the build-time CPU flag audit. The check does not rerun CMake or load a speech model. Omit `--expect-local-asr` to accept a build without Whisper.

The extracted AppKit launcher must authenticate to its own server, remove the token from the URL, pass the silent AudioWorklet check, acknowledge Stop and exit cleanly. The script rejects older preview markers that omit the audio check. It then runs the extracted helper's non-prompting `--check-host`. A normal Accessibility denial is reported as `unavailable` during preview. Add `--require-host` to fail on denial. Other preflight errors always fail.

For a release check, use the final stapled ZIP and configure Accessibility on the isolated test host first. This next command **opens or focuses Calculator** and inspects supported buttons. It leaves Calculator open, presses no buttons and never sends labels to a model. It also requires Developer ID signatures, stapling and Gatekeeper acceptance. The system tools may contact Apple to validate trust. For an ad hoc live test, omit `--require-notarized`.

```sh
python3 packaging/macos/acceptance.py dist/RealtimeDesktop-macOS.zip \
  --sha256 "$EXPECTED_SHA256" --expect-local-asr --require-notarized --live-calculator
```

Standard output contains a single JSON report with fixed check names, artifact metadata and a recovery hint on failure. Exit zero with `preview_passed` covers the preview path. Only `calculator_passed` confirms the optional helper inspection. Exit one identifies the failed check. The report excludes file paths, raw child logs, account names, addresses, session links and control labels. No screenshot or microphone recording is taken. The script passes no provider settings and removes the extracted copy on exit.

Accessibility decisions can differ between a command-line test launcher and an app opened from Finder. Verify the installed app separately with **Check setup** and a microphone, then test an ordinary spoken request and global Stop. The offline tests in `python3 packaging/macos/test_acceptance.py` use simulated system tools and synthetic archives, so they can also run on a Linux build host.

## First session

1. Open **Realtime Desktop** and try a typed request in preview. **Restart preview** returns to simulated actions, retaining the current model settings. Applying session settings replaces the server and clears the active conversation.
2. Open **Session settings** with Command+comma to select speech and planning. In the recognition build, use **Choose local speech model** for microphone input without an ASR service. To enable OpenAI, enter a key or use a saved key. Keychain storage is optional. With no key and no local model, the app accepts keyboard commands.
3. Use **Start mic** to request microphone access. If denied, use **Realtime Desktop → Microphone settings**. If macOS lists more than one app, choose the installed copy you launched. A denied request leaves keyboard control available.
4. To change real windows, select **Enable live desktop control**. Grant the installed application access in **System Settings → Privacy & Security → Accessibility**. Add the app with the plus button if it is missing. Return to session settings and apply the change again. Reopen the app if macOS requires it. The launcher checks the actual bundled helper with `--check-host` before enabling actions. A failed check keeps the app in preview. Verify **Live control** in the panel.
5. Start with “Open Calculator”. Review control labels and destinations before approving inspection, activation or dictation. **Stop** in the toolbar or Control+Command+period stops the foreground turn, including the mic and pending approvals. The toolbar reports conflicts if another app owns this shortcut. Escape works in the panel. **Tasks** has individual cancellation controls for independent workers. Actions already handed to macOS may complete.
6. Close the window or quit to end the host process. Tasks have durable state. Read [the panel guide](../../docs/ui.md) for retention, cancellation and retry behavior.

## Run the planner and workers locally

Use a trusted, compatible macOS build of `llama-server` and a GGUF model that supports tool calls. The server must support Unix socket paths in `--host`, `--jinja`, `--reasoning off`, `--no-ui`, `--no-slots` and `--load-mode none`. It runs with your account’s permissions. The app’s signature covers the bundled helper. Verify external software and weights separately.

Quit the app first. Set both absolute paths in the launch environment. A Finder launch does not inherit a terminal’s shell settings. To test the installed app, replace the example paths and run the executable directly from a terminal in an isolated, logged-in Mac test session.

```sh
(
  unset RT_CHAT_BASE_URL RT_CHAT_MODEL RT_CHAT_API_KEY RT_WARM_PLANNER
  unset RT_WORKER_BASE_URL RT_WORKER_MODEL RT_WORKER_API_KEY
  RT_LLAMA_SERVER="/absolute/path/to/llama-server" \
  RT_GGUF_MODEL="/absolute/path/to/model.gguf" \
  "$HOME/Applications/Realtime Desktop.app/Contents/MacOS/RealtimeDesktop"
)
```

The launcher rejects a missing or relative path and any of the seven settings above, even an empty value. The helper checks the files. A configuration error stops startup. **Check setup** gives a redacted hint. Relaunch with corrected settings. **Restart preview** keeps the same launch environment.

The helper starts separate planner and worker servers on private Unix sockets. Allow memory for both. Check that the panel shows **Local GGUF**, **Planner ready** and **Workers ready**. While models load or restart, try “Open Calculator” in preview. The built-in command should appear as previewed. Then ask a conversational question, start a short draft in **Tasks**, and confirm the draft completes independently. If a server repeatedly fails, its indicator shows **failed**. Check the executable, model, supported flags and available memory before restarting. There is no automatic switch to a remote planner.

Managed planning and workers need no API key. In this mode **Use OpenAI for speech** enables only speech paths without a local override. Without local Whisper, the microphone sends audio to OpenAI. Without local Piper, enabled voice replies send text to OpenAI. Leave OpenAI off to keep unconfigured speech paths disabled. When both local speech paths are selected, the launcher withholds the OpenAI key and omits `--api` even if the checkbox is on. The helper clears inherited credentials before starting the model processes.

## Check setup privately

Open **Check setup** for the local permission state, the last helper access check, provider types and the last launch problem. No request goes to a provider during this check. The app translates the last part of the helper’s error stream into a fixed description and never displays the raw stream. The selectable summary excludes keys, file paths, addresses, task text and transcripts.

If the task store is busy, close another session using the same account before restarting preview. If the recognition model cannot load, select a compatible file or clear the path in **Session settings**. If helper access failed, verify the installed copy in Accessibility settings and reopen it. A microphone permission grant applies to the Mac app. The embedded controller may still prompt when you choose **Start mic**.

Restart and quit close the helper’s input pipe first. The launcher waits for exit off the UI thread before starting a replacement, sends a termination signal after 1.5 seconds if necessary and forces exit after three seconds if the process is still running.

## Secrets and routing

The launcher reads the session URL on a private stdout pipe. It only accepts an exact loopback origin with a per-launch token and confines navigation to the corresponding controller. It uses a nonpersistent WebKit data store and rejects camera and cross-origin capture.

The launcher sends Stop directly to the authenticated Rust endpoint. The helper interrupts the foreground turn immediately. It ignores queued foreground commands until the panel acknowledges the latest Stop with its unique receipt. If the controller disconnects first or fails to acknowledge within 900 ms, the endpoint returns HTTP 503. On disconnect the helper rejects replacement controllers until the original deadline. A delayed login on a socket opened during that interval must discard any queued input before it can act. An acknowledgement from a different connection cannot complete the original request.

The launcher requires HTTP 204 from its own endpoint and closes the helper and panel on failure. The helper also monitors its input pipe for launcher exit. Already submitted OS actions may still finish.

An API key stays in the native session and child environment unless you choose to save it. Saving requires a newly entered value. Leaving the field blank does not copy a key from the environment into Keychain. The launcher uses the [default macOS keychain](https://developer.apple.com/documentation/technotes/tn3137-on-mac-keychains) for all four operations. It makes no device-only storage guarantee. Verify creation, readback, replacement and deletion with a disposable test account before release.

The launcher never inserts the API key into JavaScript, process arguments, preferences or the session link. **Remove saved API key** deletes the app’s Keychain item and returns to preview. It does not revoke the service key. A key supplied separately in the launch environment is still available to that environment.

Outside managed GGUF mode, the seven chat, worker and warm-up variables in the example above pass through to the helper. A custom chat endpoint enables planning independently of the OpenAI checkbox. Both modes pass through `RT_STATE_DIR`, `RT_ASR_MODEL`, `RT_VOICE_MODEL`, `RT_PIPER_PYTHON` and `RT_PIPER_MODEL`. A local Piper voice requires a trusted Python executable, the voice model and its adjacent JSON configuration.

`RT_WHISPER_MODEL` supplies the initial path to a GGML Whisper model for local recognition builds. A build without Whisper refuses to start a session if this variable is set, even with OpenAI enabled. Install a recognition build or explicitly unset the variable and relaunch. Use trusted endpoints and executables only. With the OpenAI checkbox enabled and no entered key the app tries the active key, Keychain and then `OPENAI_API_KEY`. The smoke test ignores all provider configuration.

## Optional native Keychain check

Use a **disposable Mac test host and account** with an unlocked login keychain and the Xcode command line tools. Sign in as that account without root privileges. Do not use a personal account or supply an API key. The two opt-ins below attest that the account is disposable. The script cannot determine that automatically. Run from `desktop/`.

```sh
RT_DISPOSABLE_MAC=1 sh packaging/macos/test-keychain.sh --disposable-test-account
```

This separate, ad hoc signed executable uses the app’s Keychain operations with test-only service and account names generated for each run. Its compiled query cannot address the app’s saved credential. It atomically creates a fresh item, verifies the first random value, replaces it with a second random value, verifies it, deletes the item and checks for absence. An initial collision stops the check without changing the existing item. The script reports only a fixed outcome. A successful run exits zero.

After creation the check attempts cleanup on errors. A forced interruption or Keychain failure can leave a dummy item. Discard the test account afterward. This verifies the default Keychain operations in one process. Access across installed app upgrades and signing identities requires a separate release test. Normal builds, launch, smoke and ZIP acceptance never run this check.

## Signed distribution

Use a trusted Mac with a Developer ID Application certificate and a preconfigured notarytool Keychain profile. The build requires a dotted three-part release version and a monotonically increasing numeric build number. Set `RT_SIGN_IDENTITY`, `RT_NOTARY_PROFILE`, `RT_VERSION` and `RT_BUILD` in that environment, then run `packaging/macos/release.sh`. No secret belongs in the repository or command history.

This explicit release step builds in a private staging directory, checks the Developer ID requirement for the app and helper, submits the signed archive to Apple and waits for acceptance. After stapling the ticket it repacks the ZIP. The acceptance script extracts that final archive, checks its SHA-256, signatures, signed microphone entitlement, ticket and Gatekeeper assessment, then runs the preview checks. Use a logged-in graphical session. The previous output stays in place during these checks.

Only distribute the final ZIP and matching SHA-256 checksum after the command succeeds. Verify the pair with `shasum -a 256 -c RealtimeDesktop-macOS.zip.sha256` from the folder containing both files. The script does not upload to a public distribution channel. Run the live microphone, Calculator and global Stop checks on a second Mac before release. The smoke test covers neither microphone permissions nor Accessibility behavior.
