# Live Calculator check for the installed helper

**Use an unlocked disposable Mac VM or dedicated test account only.** This check
opens, focuses, moves and normally quits the system Calculator. It can change
Calculator's saved window position. Do not use a personal desktop. The two
opt-ins attest that the account is disposable. The script cannot verify that.
Build, ZIP acceptance, installation and ordinary launches never invoke it.

## Before the live check

1. Use macOS 13 or newer, a single display at least 1,024 logical points wide,
   one Space and a normal visible Terminal window in front. Quit Calculator
   and Realtime Desktop. Use basic Calculator mode without additional windows.
   Leave the account undisturbed until the command exits.
2. Check the trusted ZIP and install its intact app at
   `~/Applications/Realtime Desktop.app`. On the trusted build side, obtain the
   SHA-256 of **the helper inside the exact final app**. From `desktop/`, use
   `shasum -a 256 "dist/Realtime Desktop.app/Contents/Helpers/realtime-desktop"`.
   Supply the 64 lowercase hex digits independently as `EXPECTED_HELPER_SHA256`.
3. Use a non-root virtual environment with Python 3.10+, `websockets>=15`,
   `pyobjc-framework-Cocoa` and `pyobjc-framework-Quartz`. Configure Accessibility
   for the test runner and helper on that test Mac first. No microphone,
   network provider, API credentials or existing application state is needed.

Run from `desktop/` on the disposable Mac.

```sh
RT_DISPOSABLE_MAC=1 python3 packaging/macos/live_calculator.py \
  --live-calculator --helper-sha256 "$EXPECTED_HELPER_SHA256"
```

The check verifies the bundle, code signatures, helper bytes and Accessibility
preflight. It starts only the installed Rust helper with a temporary home and
an empty provider configuration. It authenticates over loopback, sends two
typed partials and withholds the final until the real Calculator window is in
front. The next turn asks “Move it to the top right.” and verifies the same
window against the usable top and right edges. It brings Terminal back, requires
a successful Accessibility focus action, then checks both left and right
placement using WindowServer coordinates. Each edge has a three-point tolerance.
Calculator keeps its native size. A denied position request fails the action.

Exit zero and `status=passed` require every check, graceful helper shutdown,
focus restoration and Calculator exit. Each `observed_ms` value runs from the
first typed packet of that command through independent native readback. The
script never prints the session link, window metadata or helper output. If
Calculator was running, the test refuses to send a command. It only requests
normal termination of the newly observed Calculator after confirming identity.
After a failed open, a fixed reason code distinguishes the helper’s diagnosis
from a separate AppKit and WindowServer check at the time of failure. For
example, `open_unverified_observed_visible_focused` means the helper could
not confirm focus but the subsequent check saw a focused Calculator window.
This cannot establish whether activation happened before the helper deadline.
An ambiguous identity, focus change, timeout or forced interruption can leave
an app running. Inspect or discard the test account before retrying.

This exercises the exact installed helper, independently of the Swift launcher.
It does not establish that Finder grants the same Accessibility permissions,
that a physical mic works, or that the ZIP is notarized. See the
[Mac release checks](README.md#test-the-exact-zip) and the separate
[AppKit approval fixtures](../../docs/host.md#isolated-mac-accessibility-regression).

Run the guard and protocol tests on a Linux builder with
`python3 packaging/macos/test_live_calculator.py`. They use controlled fakes
and require neither the desktop frameworks nor a live helper.
