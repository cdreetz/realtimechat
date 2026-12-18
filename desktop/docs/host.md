# Native desktop control

`rt-host` runs on the computer whose windows it controls. The app defaults to a preview. Add `--live` only in a desktop session intended for automation. The `--api` flag independently enables the speech and planner services.

| Target | macOS | Linux X11 |
| --- | --- | --- |
| Editor | TextEdit | gedit, then xedit |
| Notes | Notes | Mousepad |
| Browser | Safari | Firefox, Chromium, then Google Chrome |
| Calculator | Calculator | GNOME Calculator, then xcalc |
| Files | Finder | Thunar, then Nautilus |
| Terminal | Terminal | xterm, then GNOME Terminal |

Opening an app reuses an existing recognized window when possible. Focus and snap require an existing target. Left and right split the display into halves, and maximize requests the full area. Multiple windows of an app resolve to the top matching client on X11 or the focused or main window of its application on macOS. There is no document-specific addressing.

**Live mode changes real windows.** The app may bring a personal browser profile or unsaved work into view. A terminal can be opened and positioned. The host has no command, key chord, file, URL, or arbitrary click action. Desktop summaries return supported app names and a foreground app hint. They omit document text, URLs, window titles and screenshots.

## macOS

Use a logged-in graphical session. Opening apps and listing windows use Launch Services and WindowServer. For positioning and dictation, grant the launching app or executable permission in **System Settings → Privacy & Security → Accessibility**. The host never invokes a permission dialog. The app uses direct Accessibility messages, with a 100 ms timeout per request. It does not run AppleScript or synthesize keyboard events.

The visible windows on the current Space are eligible. Snapping targets the main display in logical points. macOS and apps can constrain the final size, particularly for fixed-size windows, the Dock and menu bar. A successful snap reports request acceptance. Launch Services gets up to 350 ms after dispatch to bring the target window forward. A slow app can still appear after that check times out. A TextEdit document chooser requires manual dismissal or creation of a new document.

## Linux X11

Use an EWMH window manager with a local X11 display. Native Wayland sessions are unsupported. The backend matches exact WM_CLASS values and launches fixed binaries in `/usr/bin`. Distribution-specific names and sandboxed packages can require additional mappings. Window lists may include minimized clients and windows on other workspaces. The layout uses the window manager's current work area, which may span displays.

The backend batches WM_CLASS reads, sends EWMH messages and checks the resulting focus or geometry. It waits up to 350 ms for an active, viewable client after launch. A slow launch or a window manager policy preventing focus can report an unverified action even if the app opens later. Inspect the desktop before repeating the request.

## Dictation

1. Open one editable document in Editor or Notes. On X11 use gedit or Mousepad with the AT-SPI accessibility service and session D-Bus. xedit supports window actions only.
2. Place the caret in the document with no selection. Avoid switching documents while the approval is pending.
3. Ask for insertion, review the target app and text in the UI, then approve the exact proposal.

The session authorizes the proposal. The host independently restricts text to 1–4096 UTF-8 bytes, allows line breaks, and rejects other control characters. It checks the target at execution time. Approval identifies an app and text. The tab, caret and document version can change before insertion, so avoid concurrent edits.

On macOS, the host checks the system executable path and writes AXSelectedText on the named app's focused text area. On Linux it checks the client PID, executable and accessibility bus owner and requires one visible editable multiline document before using [AT-SPI InsertText](https://gnome.pages.gitlab.gnome.org/at-spi2-core/libatspi/method.EditableText.insert_text.html). Neither backend writes to the clipboard or types globally. The host rejects ambiguous targets. An inserted note can autosave or sync according to the app's settings.

## Verification

Run from `desktop/` in an isolated build environment. The ordinary test suite does not open windows. The opt-in smoke script creates a temporary home, private D-Bus session, Xvfb display and Openbox window manager. It exercises real app launch, foreground detection, placement and Unicode insertion with test-only readback in Mousepad.

```sh
cargo test -p rt-host
# Debian prerequisites for the X11 smoke test, in addition to a Rust toolchain and C compiler
apt-get install -y xvfb xauth x11-apps x11-utils xfonts-base openbox mousepad dbus-x11 at-spi2-core
sh crates/host/tests/xvfb.sh
```

A Linux builder can type-check the Mac implementation with `rustup target add aarch64-apple-darwin` and `cargo check --target aarch64-apple-darwin -p rt-host`. Runtime behavior and Accessibility permissions still require a Mac session. For manual verification, use an empty TextEdit document, request left and right placement in sequence, then confirm a short insertion. Select text and verify the next insertion is refused. Check that stopping prevents queued actions. Already submitted OS requests cannot be rolled back.
