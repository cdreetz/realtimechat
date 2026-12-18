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

### Mac launch and file commands

- **Launch only** (`--launch-only`) permits app launches, window lists, desktop summaries, reviewed screen questions and reviewed Gmail searches. The helper rejects movement, typing, inspection, button presses and desktop-file access before dispatch. A locked or inactive Mac rejects both live modes.
- “Find the latest email from Jeff” prepares a [Gmail sender search](https://support.google.com/mail/answer/7190?hl=en). Review the sender before choosing **Open search once**. The packaged helper passes a validated name or address through a private pipe to the native launcher. It uses only a quoted `from:` filter at `https://mail.google.com/mail/u/0/#search/…` in signed Google Chrome. Account slot zero can be the wrong account. The sender may appear in history. A successful receipt means Chrome accepted the request. The app cannot inspect the results, select a message, draft or send mail.
- “Open Chrome” uses signed Google Chrome in Applications and can reuse a running browser. “Open a new Chrome window” requires full live control and Accessibility. For a running browser, the helper verifies the English **File → New Window** command and its shortcut before pressing it once. A disabled, localized or ambiguous menu can prevent creation. A cold start uses Launch Services.
- A combined request can begin with “Open Chrome and go to my email and find the last email from Jeff.” With private speech, two consecutive fresh updates must agree on the launch and show progress on the mail request. Only the public words through “from” count. A tentative noun breaks the pair. A correction can prevent or cancel an early launch, though Chrome might already be in front. Mail review and any separate forecast wait for the final transcript. [See the Mac tests](validation.md#chrome-mail-and-weather-on-macos).
- Creation requires a new WindowServer ID and a new focused Accessibility window. The helper keeps the original offscreen identities and checks again after activating the browser, immediately before pressing the menu command. A restored window cannot qualify merely by becoming visible. A failed request can leave a window open. Check Chrome before repeating it.
- In full control, “Open Chrome on the left” can use the current window. “Open a new Chrome window on the left” places only a newly verified window. “Move Chrome left” requires an existing window and cannot launch Chrome. With private speech, a request for a new Chrome window on the left or right followed by a growing independent question [can start during speech](validation.md#build-41-on-macos). A standalone new window waits for the final request. A separate question can stream while the window moves.
- “Move it right” after a successful single-window request uses the same native Chrome window. Selecting another Chrome window, losing the original, losing focus to an unrelated app or stopping the turn can prevent a follow-up. A paired launch supplies no single target. When a follow-up fails, check Chrome and name the window you want to move.
- In [Build 43](validation.md#build-43-on-macos), the private speech route can start “Move it left” or “Move it right” at the normal end of speech while the final transcript is in flight. It requires three matching updates covering the last voiced frame and a fresh reference to the previous Chrome window. A correction may arrive after the window moves. The app cancels outstanding work, retires the target and reports the conflict. It never moves a second window to compensate.
- “Open two new Chrome windows side by side” requires full live control. It checks two new identities before changing their frames. If focus changes or a different window appears, it stops. An interrupted or failed placement can leave one or both windows open. The app cannot change Spaces or minimize all windows. It declines that combined instruction before launching Chrome.
- With private speech, [Build 50](validation.md#build-50-on-macos) can start the pair as the user continues with a separate question. Two consecutive transcripts must agree on the full command, including “new” and “side by side”, while the question grows. A revised count or layout defers creation to the final transcript. A pair supplies no target for “move it”.
- “Open the file on the top right of my desktop” resolves the nearest Finder icon on the main display using its position and file URL. Other corners also work in the parser. Review the exact name and choose **Open once**. The helper checks position and file identity again. Only supported, direct, non-executable Desktop files can open in TextEdit or Preview. Ties, missing URLs, aliases, links, folders and changed targets are refused. This path needs Accessibility and may need Desktop Folder access. The file contents stay out of the model request.

To check Finder on a logged-in Mac with a supported file at the upper right, run `python3 tests/finder_review.py --helper "/path/to/Realtime Desktop.app/Contents/Helpers/realtime-desktop" --live-review` from `desktop/` with Python websockets 15. The check requests the icon twice and cancels via Decline and Stop. It prints only timings and never approves a file. It uses the test launcher's permission.

Opening an app reuses an existing recognized window when possible. Focus and snap require an existing target. Left and right request halves, corners request quarters and maximize requests the full area. On macOS the target area is the primary display’s usable frame. Calculator and other fixed-size windows keep their dimensions and move to the requested edge. The host reads the resulting frame before reporting success.

### Keeping the same window

“Open Calculator and move it left” and “Move it to the top right” use the window associated with the last verified operation. A standalone request such as “Move Calculator left” can select a fresh target. In full control the helper keeps one private receipt per supported app for up to 30 seconds. A follow-up consumes that receipt and a successful placement supplies a new one. Stop clears the receipts. A successful launch without a unique window can still open the app, but a dependent move needs a verified window.

On macOS the helper compares the process, WindowServer number, selected Accessibility window and available document identity. If the app exposes a document URL, the helper keeps a keyed hash for comparison. For an unsaved document in a supported editor it checks the focused element instead. The app's own panel may have focus during a follow-up. Switching to a different document or another window can invalidate a move. These checks cannot detect content changes that leave all those identifiers unchanged.

During startup macOS can publish the final Accessibility bounds before finishing its window animation. With exactly one visible surface and one selected Accessibility window, the helper allows up to 120 ms for the original pair to agree. It checks the same identifiers and document again before use. Calculator uses its separate single-window startup check. No position write is retried.

On X11 a retained connection watches the original client window for changes. The helper rechecks window identity and ownership before applying a placement. A destroyed or replaced window invalidates a follow-up even if a new window has the same application name.

Try “Open the calculator.” followed by “Move it to the top right.” The second command waits for the final transcript. A successful command for a single app can supply that name for the next turn for up to 30 seconds. An unrelated turn, cancellation, failed action or ambiguous target prevents reuse. The app asks which window to move if it lacks a safe target. Multiple windows of one app resolve to the top matching client on X11 or the focused or main window of its application on macOS. The reference identifies an app. Dictation separately binds one native text field before approval.

**Live mode changes real windows.** The app may bring a personal browser profile or unsaved work into view. A terminal can be opened and positioned. The native action protocol has no shell commands, keyboard shortcuts, file paths, URLs or pixel clicks. Launchers discard provider credentials and pass only a small environment allowlist. Desktop summaries return supported app names and a foreground app hint. They omit document text, URLs, window titles and screenshots.

## Other visible windows

“Can you see my desktop?” and “List my windows” ask the local helper for a numbered list of eligible windows. “What’s open?” still gives the short summary of the six built-in app categories above. The list is a snapshot. A window can be partly or fully covered by another window.

| Request | Local behavior |
| --- | --- |
| “Focus Slack” | Require exactly one visible window matching the app name, ignoring case and extra spaces. Never launch an unknown app. |
| “Move window two to the top right” | Find the same window recorded beside number 2, even if focus or stacking order changed. |
| “Move it left” | Use the most recent successful window target from the preceding turn. An unsuccessful move never authorizes another action. |

Numbers are valid for 30 seconds, until the next list, Stop or a session change. Up to 16 windows fit in the response. Long names can reduce the count. Use numbers for duplicate names, names with punctuation or names that conflict with the built-in commands. A changed process, missing target or ambiguous native match stops the request. The app checks identity again before making changes. The operating system can still change between the check and a write.

These commands wait for the final transcript. Only the local controller can issue them. The helper excludes the recognized commands and results from planner history. The panel shows app names, numbers and any verified focus. Synthesized speech uses fixed status phrases. With remote recognition, audio still reaches that service. Other wording, misrecognitions and unrecognized partials can reach a configured planner.

On macOS, the helper considers regular applications on the current Space. It excludes its own panel. A move requires a unique match between a WindowServer entry and a standard Accessibility window of the same process. Overlapping windows with identical bounds can be listed but refused for control. On X11, the wider list uses visible clients on the current desktop, WM_CLASS and the X-Resource owner PID where available. X11 metadata can be supplied by clients. Listing a window grants no authority to type or activate a button.

## Buttons located from an image

The [three decisions](ui.md#review-a-visible-button) apply only to the packaged Mac helper in full live control. The strict English command takes a short label or one color. A typed partial or interim speech result cannot trigger a frame. A completion for a cancelled operation cannot authorize a new one.

The private model proposes one label and a point on a 0–1000 scale. The Mac maps the point to logical display coordinates, ignoring only the verified launcher’s windows. It checks which window covers that point, checks visibility of the whole button, scans for a matching native label and checks where the application’s Accessibility hit test lands. The original and current window must agree. Bounds, owner, document and control identity are checked again at activation. The operating system can still change during a call.

The only activation is one Accessibility press after approval. If matching fails, the helper cannot send a mouse event at the suggested coordinate. A correct label and matching location do not establish what the button will do. For a color request the client also checks the surrounding pixels of the reviewed JPEG locally. It can miss a muted color or reject a small button. It cannot prove there are no other buttons with the same color. Sensitive or destructive labels can escape the text filters. The final human review matters.

The Mac collects window references and keyed title and document fingerprints for up to eight eligible windows with a 300 ms collection budget. These stay local. A timeout can make a valid button unavailable. A content change that preserves all reported identifiers and window metadata may be invisible to this check.

## Numbered buttons

In live control, list windows and then say “Inspect window one.” The helper reads a bounded part of that window’s native accessibility tree. It can show up to 16 ordinary buttons, with a number, role and label for each. It excludes controls identified as toggles, duplicate button labels encountered during the scan and labels resembling links or email addresses. A partial scan can miss buttons or additional matches. A label can contain sensitive or misleading text even after filtering.

* **Choose locally.** Say “Click control two” or select **Review**. Confirm the app and button label before **Press once**. Inspection and selection stay out of chat history. Selecting a number consumes that list, even if the press is declined.
* **Ask for a suggestion.** Type “In window one, find the undo button.” Include the comma and give one short goal. With a planner configured, the app previews the goal, labels, roles and numbers. **Share once** submits those fields in an isolated request without conversation history, native IDs or tools. A complete reply containing one valid number opens a new approval. A missing match, incomplete stream or invalid answer ends the request. A suggestion cannot press a button.
* **Review the effect.** An activation can submit a form or change another app. The helper checks the retained target and context before dispatch. The 45-second lifetime starts at inspection and includes planner time and review. A receipt confirms that the accessibility action was accepted. A separate check may be necessary to confirm its effect. Stop cannot reverse an action the OS has already received.

The Mac adapter binds the selected window by process, WindowServer number and frame, verifies the retained path and skips web and document subtrees. The X11 adapter requires X-Resource 1.2 process identity, one unambiguous visible client and a matching AT-SPI frame. Both can reject apps that expose insufficient information. Remote recognition still receives audio. Recognized requests and results use local handling and fixed speech phrases. Other words and recognition errors can reach the planner.

## macOS

Use a logged-in graphical session. Opening apps and listing windows use Launch Services and WindowServer. For positioning, reading controls, activating buttons and dictation, grant the launching app or executable permission in **System Settings → Privacy & Security → Device Control and Data Access** (called **Accessibility** on older systems). Open **Check setup** in the installed app to verify its access. The host never invokes a permission dialog. It does not run AppleScript or synthesize keyboard events.

Accessibility reads have a 100 ms timeout. A reviewed control gets up to 250 ms to acknowledge its single press after the last identity, visibility and cancellation checks. A button can respond before its app acknowledges the request. If the acknowledgment times out, inspect the result before issuing a new command. The helper never automatically presses again.

Use the same executable and launcher that will run the session when checking permissions. `realtime-desktop --check-host` checks WindowServer and Accessibility without displaying a prompt, opening any app or sending data to a provider. `realtime-desktop --check-calculator` also opens or focuses Calculator, reads supported controls locally and discards them. It prints a count without pressing any buttons. Use a single ordinary Calculator window in basic mode. macOS can assign permissions differently to a terminal, a packaged app and a test binary.

The visible windows on the current Space are eligible. The Mac checks the native foreground process against visible window ownership. After a launch or focus request the host checks immediately and retries for up to 2.5 seconds within the three-second operation limit. A slow app can still appear after that deadline. The host verifies position and size against the window’s actual supported dimensions. A TextEdit document chooser requires manual dismissal or creation of a new document.

If Accessibility cannot supply a valid focused process, the host queries Process Manager. Calculator placement requires one visible window. The host pins its identity and allows up to 850 ms for Accessibility and WindowServer to agree on its position during a Space transition. Once they agree, the host verifies the target, moves it once and checks the same window again. A timeout on a focus or position write triggers a readback without repeating the write. If focus was never confirmed, give the app and position together, for example “Move Calculator to the top right.”

When the approval panel takes keyboard focus, macOS may stop reporting a focused window for the target app. The host uses that app's main window only when Accessibility reports that the focused window is absent or unsupported. A timeout, access denial or invalid window aborts the request. The window must belong to the expected process and be a standard, non-minimized window. A control or editable field must have the same owner, and both its `AXWindow` and `AXTopLevelUIElement` must match that window. This rejects a sheet or drawer even when macOS reports its parent as the containing window. Apps that omit the required ownership information cannot use these actions.

## Linux X11

Use an EWMH window manager with a local X11 display. Native Wayland sessions are unsupported. The backend matches exact WM_CLASS values and launches fixed binaries in `/usr/bin`. Distribution-specific names and sandboxed packages can require additional mappings. Window lists may include minimized clients and windows on other workspaces. The layout uses the window manager's current work area, which may span displays.

The backend batches WM_CLASS reads, sends EWMH messages and checks the resulting focus or geometry. A newly launched client has up to 1.5 seconds to become active and viewable. Changes to an existing window have 350 ms. Verification begins immediately in both cases. A slow launch or a window manager policy preventing focus can report an unverified action even if the app opens later. Inspect the desktop before repeating the request.

## Inspecting and activating controls

**If you know the label**, try “Press the seven button in Calculator.” On Linux with Mousepad, try “Click the File menu in Notes.” Wait for the final transcript. Preview displays the request without reading the desktop. In live mode, check the app, role and label in the **Allow once** prompt before approving.

Use “press” or “click”, a label of one to six ASCII words or numbers, an optional role and “in” followed by a supported app. The label must match exactly after trimming its ends and ignoring ASCII case. A specified role must also match. Only Calculator treats a digit and its spoken English name as equivalents.

**Named lookup can search past 24 controls.** The host scans locally in one pass, keeping only the first matching control. It can find a later key on a large keypad or reject a second match beyond the first 24. If no control matches, multiple controls match or the host cannot finish checking for duplicates, it refuses the press. For multiple matches, specify a role. For an incomplete search, let the app finish loading or narrow the view and try again.

A recognized command needs no planner call. The local scan stays on the computer and the helper omits the command from later planner history, even after a failed earlier action. Remote speech recognition still receives audio. Other phrasing and incorrect transcripts may reach a configured planner.

**If you need help finding a control**, try “Inspect the available controls in Calculator.” A planner that supports these tools can request two separate approvals.

1. **Inspect** shares up to 24 supported controls with the planner, in the order the host finds them. A scan that reaches a traversal limit can return a shorter list. Each entry includes a role, a label of at most 96 UTF-8 bytes and a random handle. Labels may include private or adversarial content. Decline if the app is sensitive. The host does not send screenshots or editable field values.
2. **Activate** shows the app, role and exact label from the host's cached inspection. Check the proposed control and the actual app before approving. A button may commit a change, submit a form or initiate an external action. Deny ambiguous or unexpected requests.

Both types of control scan visit up to 256 accessibility objects and queue up to 256 at a time. The host checks a 650 ms traversal budget between objects. If a limit cuts the search short or a failed accessibility read could hide a duplicate, named lookup rejects even a single match. Planner inspection can still return readable controls. Empty child lists, disabled controls and missing optional attributes are ordinary cases. An app can omit controls from its accessibility tree, so check the proposed target before approving.

The host looks for buttons, checkboxes and radio buttons. Linux also recognizes toggle buttons and menus. It requires a verifiable process ID and an AT-SPI tree with showing, enabled and sensitive controls. A widget without a label or supported action is ineligible. A timeout, vanished object or failure to read the required state or child list makes a named search incomplete. Legacy xedit and xcalc support window actions only.

On macOS, inspection also includes switches and in-window menu and pop-up buttons that support `AXPress`. A press may open a menu. Selecting menu entries and traversing the system menu bar are outside this action. The host uses the button title or description as its label and does not read the menu's `AXValue`. An absent title permits a description. If the title read fails, planner inspection may still show a description, but named lookup and activation require a successful check.

On macOS, tables and outlines prefer visible rows. Lists, scroll areas and browsers prefer visible children. When a visibility attribute is unsupported the scan falls back to the next supported attribute, ultimately to ordinary children. An empty viewport or failed read stops that branch. The host follows at most 64 children per collection and tracks up to 12 steps beneath a visible collection. If either limit cuts the search short, the host refuses a named press. It rechecks membership before pressing. If the row has scrolled out or the control has changed role, request the control again.

Starting either scan invalidates earlier handles, even if the new lookup fails. Handles expire after 45 seconds or when the turn ends or is interrupted. Attempting activation with a valid handle consumes the entire result, even if the press fails. The worker rechecks the exact native target, app, window, role, label and toggle state. It never searches again by name after approval. macOS retains the AX object and checks a keyed fingerprint of its role and optional Accessibility identifier, plus the visible path and available row identifiers or indices. Linux rechecks the accessibility bus owner, object path and supported action.

Some toolbars and menus survive a tab switch. The host compares document context before and after inspection and again before activation. A change requires another inspection. The comparison uses a fresh keyed fingerprint per inspection. On X11 it includes both window captions, capped at 4 KiB each. On macOS it includes the Accessibility title and document identifier when available, capped at 4,096 UTF-16 units each. Editor and Notes also require a unique visible editable document object on Linux or a focused element in the target window on macOS. The comparison stays local and does not read document text. Only approved control labels, roles and opaque handles go to the planner.

On macOS, validating a button requires several Accessibility calls. A retained toolbar can remain usable even if a tab changes during these calls. The host checks the process, window and document again after reading the button, then checks cancellation and expiry immediately before the press.

An app that reuses the same objects and metadata can hide a content change. The native action and those checks cannot be atomic. Do not switch content or interact with the app between inspection and approval. An accepted action can finish after a stop and there is no automatic undo.

Native requests check cancellation before side effects, with a three-second cooperative worker deadline. A blocked system call may outlast it. A cancelled task retains the session's host execution permit until the underlying worker actually exits.

Launcher pipe closure and Ctrl+C permanently revoke the helper's desktop authority. On Mac the helper also compares elapsed continuous time with awake time at startup, every 250 ms and at native operation guards. A difference of at least 50 ms or a failed clock sample revokes the process even if AppKit has yet to handle wake. Severe preemption across a clock sample can trigger the same conservative shutdown. Start a fresh preview to recover. Already issued OS operations cannot be recalled.

## Dictation

1. Open one editable document in Editor or Notes. On X11 use gedit or Mousepad with the AT-SPI accessibility service and session D-Bus. xedit supports window actions only.
2. Place the caret in the document with no selection. Avoid switching documents while the approval is pending.
3. Ask for insertion, review the target app and text in the UI, then approve the exact proposal.

Before showing the approval, the live host verifies one writable destination. It reads the existing field and window metadata locally to compute a private fingerprint with a fresh random key. Documents larger than 65,536 native text units are refused. Linux uses Unicode code points and macOS uses UTF-16 units. The reservation stores the native object identity, caret and fingerprint. The existing document contents, caption and fingerprint stay out of the planner, UI and logs. The proposed new text is shown for review.

On macOS the primary text range and the selection list must agree on the same insertion point. If the list is empty or unavailable, the host reads the primary range again. Even a single entry can represent a selection that appeared after the first read. A moved caret, nonempty selection or unreadable range cancels the insertion.

Approval lasts at most 45 seconds. The host consumes the reservation on the first attempt. It rechecks the executable, window, field, content, empty selection and caret before writing. A mismatch requires another request. The host allows keyboard focus to move to the approval panel. It targets the original editor field directly, so an intervening focus change cannot redirect keyboard events. There is a small race between the final check and the operating system write. Avoid editing or switching documents during that interval. The proposed insertion must be 1–4096 UTF-8 bytes. Line breaks are allowed and other control characters are rejected.

On macOS, the host checks the system executable path and writes AXSelectedText on the named app's focused text area. On Linux it checks the client PID, executable and accessibility bus owner and requires one visible editable multiline document before using [AT-SPI InsertText](https://gnome.pages.gitlab.gnome.org/at-spi2-core/libatspi/method.EditableText.insert_text.html). Neither backend writes to the clipboard or types globally. The host rejects ambiguous targets. An inserted note can autosave or sync according to the app's settings.

## Verification

Run from `desktop/` in an isolated build environment. The ordinary test suite does not open windows. The opt-in smoke script creates a temporary home, private D-Bus session, Xvfb display and Openbox window manager. It exercises real app launch, foreground detection, placement and Unicode insertion with independent readback in Mousepad. It verifies rejection after expiry, a caret move and a same-length text replacement. It inspects real controls, invalidates stale references, activates a menu and rejects duplicate use.

```sh
cargo test -p rt-host
# Debian prerequisites for the X11 smoke test, in addition to a Rust toolchain and C compiler
apt-get install -y xvfb xauth x11-apps x11-utils xfonts-base openbox mousepad dbus-x11 at-spi2-core
sh crates/host/tests/xvfb.sh
```

The end-to-end tests use the release executable with a private loopback planner fixture or local commands. The controls test changes tabs while the same Mousepad window retains its menu bar, verifies rejection and checks that the file name and contents stay out of client events and planner requests. The dictation test independently reads both tabs and the caret through AT-SPI.

```sh
apt-get install -y xdotool python3-websockets python3-pyatspi
cargo build --locked --release -p realtime-desktop
sh tests/controls.sh
sh tests/insert.sh
```

### Optional Linux keypad test

This test runs the release helper in live mode on a private Xvfb display and D-Bus session. It installs a Python GTK 3 plugin in a temporary Gedit profile, uses a private settings store and contacts only a loopback planner. The window belongs to the real `/usr/bin/gedit` process, so the normal executable and AT-SPI identity checks apply. Run the wrapper from `desktop/` in an isolated Linux environment. These packages cover the fixture on Debian 12 with Gedit 44.2. Building the helper also requires Rust and a C compiler.

```sh
apt-get install -y xvfb xauth x11-utils xfonts-base openbox xdotool dbus-x11 at-spi2-core \
    gedit python3-gi python3-websockets gir1.2-gtk-3.0 gir1.2-peas-1.0 libpeas-1.0-0 \
    libglib2.0-bin gsettings-desktop-schemas
cargo build --locked --release -p realtime-desktop
sh tests/controls-keypad.sh target/release/realtime-desktop
```

The test checks that the planner sees 24 controls including **Amber** and excluding **Cobalt**. Local lookup then finds **Cobalt** beyond that list. Its GTK click handler records the press and renames the key **Amber**. The next named request must reject the duplicate without offering approval. A fresh request must work, and replaying earlier approvals must cause no extra clicks.

### Mac diagnostics

To run the diagnostics from a Mac source checkout instead of the installed binary, use the example below. The second command explicitly opens or focuses Calculator.

```sh
cargo run -p rt-host --example check_host
cargo run -p rt-host --example check_host -- --calculator
```

A Linux builder can run `cargo test -p rt-host ax_policy` to exercise the window fallback and ownership rules with synthetic identities. Use `rustup target add aarch64-apple-darwin` and `cargo check --target aarch64-apple-darwin -p rt-host` to type-check the Mac implementation. Runtime behavior and Accessibility permissions still require a Mac session.

For manual verification on an isolated Mac, use an empty TextEdit document. Request left and right placement in sequence, then confirm a short insertion from the approval panel. Select text and verify the next insertion is refused. Clear the selection, request another insertion and open TextEdit's Save sheet before approving. The pending request should fail with both the document and file name unchanged. Cancel the sheet and verify a fresh request succeeds. Check that stopping prevents queued actions. Already submitted OS requests cannot be rolled back.

### Isolated Mac Accessibility regression

Use a disposable, logged-in macOS desktop with the Xcode Command Line Tools and Rust. Run from `desktop/`. The test checks Accessibility access without prompting. Grant access to the test runner or its terminal in that account first. The ordinary test suite skips this test.

```sh
RT_TEST_AX=1 cargo test --locked -p rt-host --lib -- --ignored --exact platform::ax_fixture::document_and_caret
```

This opens one temporary AppKit window. Leave that window undisturbed. Only the child with the exact test executable path and PID is eligible as Editor. The fixture protocol uses private pipes. Its two text views and button report their actual state independently of AX. The test checks a Unicode insertion and a single button press, then verifies stale approvals fail on changes to the caret, selection, equal-length text, active field and document. The document switch keeps the same window, title, text and button. Only the fixture's Accessibility document identifier changes.

To test switching focus between apps, use a **disposable macOS VM or dedicated test desktop**. Never run this check in a personal session. Keep the session unlocked and leave both temporary windows undisturbed. The extra environment variable confirms that this desktop may be used for focus changes.

```sh
RT_TEST_AX=1 RT_DISPOSABLE_MAC=1 cargo test --locked -p rt-host --lib -- --ignored --exact platform::ax_fixture::focus_selected_process
```

The second test opens two private app bundles with the same executable name and window title. The second app takes focus first. Only the original child is eligible as Editor. The test checks that the host distinguishes the two, brings Editor forward, recognizes a repeated request and leaves both documents unchanged. Each app reports its own AppKit activation, key window and NSWorkspace foreground status over its private pipe. The test also checks the controller hint against real WindowServer ordering by passing the second child's PID to the summary function. The test runner is outside the signed launcher, so this step does not exercise parent discovery in the installed app.

On the same disposable desktop, check the 65th row of a virtualized list. The test rejects a control after its row disappears or its role changes. It verifies that an approved press reaches the visible button just once and checks that the private value and offscreen labels stay out of the inspection.

```sh
RT_TEST_AX=1 RT_DISPOSABLE_MAC=1 cargo test --locked -p rt-host --lib -- --ignored --exact platform::ax_fixture::nested_visible_controls
```

The keypad test uses the disposable Editor fixture. It checks that the planner's 24 entries exclude a nested key, then resolves that key by name and verifies exactly one press through AppKit. Renaming the key to match an earlier toolbar button must cause the next lookup to reject the duplicate and invalidate the previous handle.

```sh
RT_TEST_AX=1 RT_DISPOSABLE_MAC=1 cargo test --locked -p rt-host --lib -- --ignored --exact platform::ax_fixture::named_control_beyond_inspection_page
```

The tests compile their fixtures on the test Mac and remove private temporary directories on normal return or test panic. Launch Services fallback is disabled during fixture control, including if Accessibility access is revoked. No real Editor, Notes or Calculator window is needed. These checks verify the AX host in a test binary. They do not grant or verify permissions for the signed launcher, exercise the WebView approval flow or prove how third-party editors report Accessibility metadata.
