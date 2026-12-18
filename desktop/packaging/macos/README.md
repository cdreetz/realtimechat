# Realtime Desktop for macOS

The application opens a private controller in an AppKit window. The embedded Rust process owns recognition, planning and desktop actions. The app starts in preview and asks before enabling live control. It does not start at login or register a background service.

## Build, verify and install

Use a macOS 13 or newer build host with Xcode command line tools, a current Rust toolchain and a logged-in graphical session. Build for the host architecture. For local speech recognition also install CMake, Clang and libclang. Run these commands from the desktop directory.

```sh
packaging/macos/build.sh
packaging/macos/smoke.sh
packaging/macos/install.sh
```

Use `RT_LOCAL_ASR=1 packaging/macos/build.sh` for the local recognition build. The app accepts the absolute path of a trusted GGML Whisper model. Weights are separate. The script produces `dist/Realtime Desktop.app` and `dist/RealtimeDesktop-macOS.zip`. It checks URL validation, generates the icon, compiles the Swift launcher and Rust helper, signs both and verifies the result. Development builds are signed ad hoc. The smoke check launches the bundle in preview, requires the panel to authenticate, checks that the address fragment is gone and verifies the native emergency stop. It does not contact an external model, enable microphone capture or change windows.

The installer verifies the signature and copies the app into `~/Applications`. Quit a previous installation and use `packaging/macos/install.sh --replace` to update it. Ad hoc updates may require a fresh privacy grant. For distribution to other Macs, use a Developer ID build and the notarization step below.

## First session

1. Open **Realtime Desktop** and try a typed request in preview. **Restart preview** returns to simulated actions, retaining the current model settings. Applying session settings replaces the server and clears the active conversation.
2. Open **Session settings** with ⌘, to select speech and planning. In the recognition build, enter an absolute local model path for microphone input without an ASR service. To enable OpenAI, enter a key or use a saved key. Keychain storage is optional. With no key and no local model, the app accepts keyboard commands.
3. Use **Start mic** to request microphone access. If denied, use **Realtime Desktop → Microphone settings**. If macOS lists more than one app, choose the installed copy you launched. A denied request leaves keyboard control available.
4. To change real windows, select **Enable live desktop control**. Grant the installed application access in **System Settings → Privacy & Security → Accessibility**. Add the app with the plus button if it is missing. Return to session settings and apply the change again. Reopen the app if macOS requires it. Check for **Live control** in the panel.
5. Start with “Open Calculator”. Review control labels and destinations before approving inspection, activation or dictation. **Stop** in the toolbar or Control+Command+period stops the foreground turn, including the mic and pending approvals. The toolbar reports conflicts if another app owns this shortcut. Escape works in the panel. **Tasks** has individual cancellation controls for independent workers. Actions already handed to macOS may complete.
6. Close the window or quit to end the host process. Tasks have durable state. Read [the panel guide](../../docs/ui.md) for retention, cancellation and retry behavior.

## Secrets and routing

The launcher reads the session URL on a private stdout pipe. It only accepts an exact loopback origin with a per-launch token and confines navigation to the corresponding controller. It uses a nonpersistent WebKit data store and rejects camera and cross-origin capture. The stop endpoint uses an authenticated native request independent of WebKit. If that request fails, the launcher shuts down the helper. The helper also monitors its input pipe for launcher exit.

An API key stays in the native session and child environment unless you choose to save it. The launcher never inserts the API key into JavaScript, process arguments, preferences or the session link. **Remove saved API key** deletes the app’s Keychain item and returns to preview. It does not revoke the service key. A key supplied separately in the launch environment is still available to that environment.

Explicit environment overrides are intended for managed deployments. `RT_CHAT_BASE_URL`, `RT_CHAT_MODEL`, `RT_CHAT_API_KEY`, `RT_WORKER_BASE_URL`, `RT_WORKER_MODEL`, `RT_WORKER_API_KEY`, `RT_WARM_PLANNER`, `RT_ASR_MODEL`, `RT_VOICE_MODEL`, `RT_PIPER_PYTHON` and `RT_PIPER_MODEL` pass through to the helper. `RT_WHISPER_MODEL` supplies the initial path for local recognition builds. A custom chat endpoint enables planning independently of the OpenAI checkbox. Use trusted endpoints and Python executables only. With the OpenAI checkbox enabled and no entered key the app tries the active key, Keychain and then `OPENAI_API_KEY`. The smoke test ignores all provider configuration.

## Signed distribution

Use a trusted Mac with a Developer ID Application certificate and a preconfigured notarytool Keychain profile. The build requires a dotted three-part release version and a monotonically increasing numeric build number. Set `RT_SIGN_IDENTITY`, `RT_NOTARY_PROFILE`, `RT_VERSION` and `RT_BUILD` in that environment, then run `packaging/macos/release.sh`. No secret belongs in the repository or command history.

This explicit release step submits the signed archive to Apple, waits for acceptance and validates the stapled ticket and Gatekeeper assessment. Only distribute the final ZIP and matching SHA-256 checksum after the command succeeds. It does not upload to a public distribution channel. Run the live microphone, Calculator and stop checks on a second Mac before release. The smoke test covers neither microphone permissions nor Accessibility behavior.
