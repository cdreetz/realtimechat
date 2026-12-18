"""Guide the user to the exact voice app. No provider, capture or permission edits."""
import os
import platform
import re
import subprocess
import sys
import tempfile

import try_voice as voice

FAIL = voice.provision.Failure
BASE = "x-apple.systempreferences:com.apple.preference.security?Privacy_"
UNKNOWN = "Cannot verify this copy. Use Check setup in the selected app."
CHANGED = "The selected build changed. Run setup again."


def identify():
    selected = voice.selected_build()
    if selected is None or int(selected) < 28:
        raise FAIL("Select a numbered voice build with permission checks (Build 28 or later).")
    bundle = voice.DIST / f"Mac Build {selected}" / "Realtime Desktop.app"
    voice.connect.APP = bundle / "Contents/MacOS/RealtimeDesktop"
    identity = voice.app_identity()
    if identity[0] != selected:
        raise FAIL(CHANGED)
    return bundle, identity


def probe(bundle, flag):
    # System Settings attributes access to the app. Launch the exact bundle
    # through Launch Services instead of inheriting a terminal's grants.
    with tempfile.TemporaryDirectory() as work, tempfile.NamedTemporaryFile(dir=work) as out:
        result = voice.local_tool(["/usr/bin/open", "-g", "-n", "-W", "--stdout", out.name,
                                   str(bundle), "--args", flag])
        if result.returncode or not os.path.samefile(out.fileno(), out.name):
            raise FAIL(UNKNOWN)
        out.seek(0)
        return out.read(200)


def status(bundle, build, *, screen_supported=True):
    if not build.isdecimal() or int(build) < 28:
        # Older launchers do not recognize the screen probe and can open a
        # regular session instead of immediately returning a status line.
        raise FAIL(UNKNOWN)
    prefix = b"Build " + build.encode("ascii") + rb" \| "
    app = re.fullmatch(prefix + rb"Accessibility (allowed|needed) \| Helper (passed|unavailable)\n",
                       probe(bundle, "--check-access"))
    if not app:
        raise FAIL(UNKNOWN)
    if not screen_supported:
        return app[1] == b"allowed", app[2] == b"passed", None
    screen = re.fullmatch(prefix + rb"Screen Recording (allowed|needed)\n",
                          probe(bundle, "--check-screen-access"))
    if not screen:
        raise FAIL(UNKNOWN)
    return app[1] == b"allowed", app[2] == b"passed", screen[1] == b"allowed"


def voice_summary(bundle, build, via_bridge):
    """Read Finder permissions once without switching focus or requesting access."""
    if not build.isdecimal() or int(build) < 28:
        return [f"Build {build} · Check permissions in the app using Check setup."]
    try:
        major = int(platform.mac_ver()[0].split(".")[0])
        app, helper, screen = status(bundle, build, screen_supported=major >= 14)
    except (FAIL, OSError, ValueError, subprocess.SubprocessError):
        return [f"Build {build} · Finder permissions unknown. Use Check setup in the app."]
    states = ["Window control " + ("ready" if app and helper else "unavailable")]
    if screen is None:
        states.append("Visual controls require macOS 14 or newer")
    else:
        states.append("Screen Recording " + ("allowed" if screen else "needed"))
    lines = [f"Build {build} · Finder · " + " · ".join(states)]
    missing = []
    if not app:
        missing.append("Device Control and Data Access" if major >= 27 else "Accessibility")
    elif not helper:
        lines.append("The desktop helper failed its check. Reopen the app and use Check setup.")
    if screen is False:
        missing.append("Screen & System Audio Recording")
    if missing:
        lines.append("Preview works without these grants. For full control, add this app in "
                     "Privacy & Security under " + " and ".join(f"“{item}”" for item in missing) + ".")
        lines.append(str(bundle))
        if major >= 14 and bundle.parent.name == f"Mac Build {build}":
            lines.append("Set Up Realtime Desktop.command selects this copy in Finder.")
    if not via_bridge:
        lines.append("This older build starts directly from Terminal. Verify access again in Check setup.")
    return lines


def guide(check_only):
    if sys.platform != "darwin":
        raise FAIL("Run this shortcut on the Mac.")
    major = int(platform.mac_ver()[0].split(".")[0])
    if major < 14:
        raise FAIL("Visual buttons require macOS 14 or later.")
    pane = "Device Control and Data Access" if major >= 27 else "Accessibility"
    bundle, identity = identify()
    build = identity[0]
    print(f"Realtime Desktop · Build {build} · Finder launch\n{bundle}", flush=True)
    app, helper, screen = status(bundle, build)
    if identify() != (bundle, identity):
        raise FAIL(CHANGED)
    print(f"{pane} · {'Allowed' if app else 'Needed'}")
    print(f"Desktop helper · {'Passed' if helper else 'Unavailable'}")
    print(f"Screen Recording · {'Allowed' if screen else 'Needed'}")
    if app and helper and screen:
        print("Finder access passed for this copy. Quit older copies, then open Try Realtime Voice.command.")
        if int(build) < 32:
            print("This build starts directly from Terminal, which can have different permissions.")
        print("In that session, click Check setup to confirm the app, helper and screen access.")
        return 0
    if check_only:
        return 1
    if not app:
        target = "Accessibility"
    elif not helper:
        print("Quit and reopen this build. Check setup must show that the helper passed.")
        return 1
    elif not screen:
        target, pane = "ScreenCapture", "Screen & System Audio Recording"
    print(f"\nDrag Realtime Desktop.app from the selected Mac Build {build} folder")
    print(f"into Privacy & Security → {pane}, then turn on its switch.")
    print("If you use +, press Shift-Command-G and paste the full app path printed above.")
    print("Other builds have the same name. Use the selected copy even if another is already enabled.")
    print("Quit that app after granting access. Run this shortcut again to check the next step.",
          flush=True)
    if voice.local_tool(["/usr/bin/open", "-R", str(bundle)]).returncode:
        raise FAIL("Open the folder printed above in Finder and select Realtime Desktop.app.")
    if voice.local_tool(["/usr/bin/open", BASE + target]).returncode:
        raise FAIL(f"Open System Settings → Privacy & Security → {pane}.")
    return 0


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--check-only"]):
        sys.exit("Use Set Up Realtime Desktop.command with the optional --check-only flag.")
    try:
        sys.exit(guide("--check-only" in sys.argv))
    except FAIL as error:
        sys.exit(str(error))
    except (OSError, ValueError, subprocess.SubprocessError):
        sys.exit(UNKNOWN)
