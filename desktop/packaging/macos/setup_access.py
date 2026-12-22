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
REVEAL = './"Set Up Realtime Desktop.command" --reveal'
SHOW = f"Double-click Show Selected Voice App.command or run {REVEAL}"
CHECK = './"Set Up Realtime Desktop.command" --check-only'
DEVELOPMENT = './"Set Up Realtime Desktop.command" --use-development'
INSTALLED = "~/Applications/Realtime Desktop.app"
SCREEN_PANE = "Screen & System Audio Recording"
TESTED_BUILD = "43"
VOICE_MODES = ("Preview works without window access. To open real apps without it, "
               "choose Launch only in Session settings. Neither mode can move windows or type into apps.")
STALE_WINDOW_GRANT = ("If the switch is already on, it may belong to another build. "
                      "To replace its access, select Realtime Desktop, click −, then add "
                      "the selected copy and enable it.")


def control_pane(major):
    return "Device Control and Data Access" if major >= 27 else "Accessibility"


def next_permission(major, app, helper, screen):
    """One actionable grant at a time. A failed helper needs no new grant."""
    if not app:
        return "Accessibility", control_pane(major), "move windows"
    if helper and screen is False:
        return "ScreenCapture", SCREEN_PANE, "review screenshots"
    return None


def instruction(build, step):
    target, pane, purpose = step
    return (f"To {purpose}, open System Settings → Privacy & Security → {pane}.\n"
            f"Add Realtime Desktop.app from Build {build} and turn on its switch."
            + ("\n" + STALE_WINDOW_GRANT if target == "Accessibility" else ""))


def helper_step(build):
    return (f"Selected Build {build} already has app access. The desktop helper failed its check. "
            "Keep the switch on. Use Check setup in this build. If needed, quit and reopen it.")


def window_step(build):
    mode = ("clear Launch only and check “Enable live desktop control for this session”"
            if int(build) < 48 else "select Live control")
    return (f"For window placement in Build {build}, open Session settings, {mode}, "
            "then choose Apply and restart. No screen capture permission is needed to move windows.")


def location(bundle, build):
    """Return only known, nonpersonal locations for process comparisons."""
    if bundle == voice.installed_bundle():
        return INSTALLED
    if bundle == voice.DIST / "Realtime Desktop.app":
        return "dist/Realtime Desktop.app"
    if bundle == voice.DIST / f"Mac Build {build}/Realtime Desktop.app":
        return f"dist/Mac Build {build}/Realtime Desktop.app"
    raise FAIL(UNKNOWN)


def choose_copy(installed):
    """Switch between the installed and development copies without launching an app."""
    if sys.platform != "darwin":
        raise FAIL("Run this shortcut on the Mac.")
    if installed:
        try:
            bundle, identity = voice.bind_installed()
        except (FAIL, OSError, ValueError, subprocess.SubprocessError):
            raise FAIL(f"Cannot verify Build 33 or later at {INSTALLED}. "
                       "Check the installed app and its Launch Services bridge. "
                       f"To select the development copy explicitly, run {DEVELOPMENT}") from None
        if bundle != voice.installed_bundle() or int(identity[0]) < 33:
            raise FAIL(CHANGED)
        selected = identity[0]
        print(f"Selected for Try Realtime Voice · Build {selected}\n{bundle}")
        print(f"After replacing this app, select it again. To switch back, run {DEVELOPMENT}")
    else:
        voice.unbind_installed()
        selected = voice.selected_build()
        bundle = voice.selected_bundle(selected)
        expected = voice.DIST if selected is None else voice.DIST / f"Mac Build {selected}"
        if bundle != expected / "Realtime Desktop.app":
            raise FAIL(CHANGED)
        label = f"Build {selected}" if selected else "root dist app"
        print(f"Development selection · {label}\n{bundle}")
    print("No app was launched. Permissions are unchanged.")
    if selected and int(selected) >= 28:
        print(f"To check this copy, run {CHECK}")
    return 0


def identify():
    selected = voice.selected_build()
    if selected is None:
        raise FAIL("No numbered build is selected. Try Realtime Voice uses dist/Realtime Desktop.app. "
                   "This setup needs a numbered build with permission checks (Build 28 or later).")
    if int(selected) < 28:
        raise FAIL(f"Try Realtime Voice selects Build {selected}. This setup needs Build 28 or later. "
                   "No copy was opened.")
    bundle = voice.selected_bundle(selected)
    if bundle != voice.DIST / f"Mac Build {selected}/Realtime Desktop.app" and (
            bundle != voice.installed_bundle() or int(selected) < 33):
        raise FAIL(CHANGED)
    app = bundle / "Contents/MacOS/RealtimeDesktop"
    identity = voice.app_identity(app)
    if identity[0] != selected:
        raise FAIL(CHANGED)
    voice.connect.APP = app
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


def window_status(bundle, build):
    if not re.fullmatch(r"[1-9][0-9]{0,11}", build) or int(build) < 22:
        raise FAIL(UNKNOWN)
    prefix = b"Build " + build.encode("ascii") + rb" \| "
    app = re.fullmatch(prefix + rb"Accessibility (allowed|needed) \| Helper (passed|unavailable)\n",
                       probe(bundle, "--check-access"))
    if not app:
        raise FAIL(UNKNOWN)
    return app[1] == b"allowed", app[2] == b"passed"


def screen_status(bundle, build):
    # Unrecognized flags on older builds can start a regular app session.
    if not re.fullmatch(r"[1-9][0-9]{0,11}", build) or int(build) < 28:
        raise FAIL(UNKNOWN)
    prefix = b"Build " + build.encode("ascii") + rb" \| "
    screen = re.fullmatch(prefix + rb"Screen Recording (allowed|needed)\n",
                          probe(bundle, "--check-screen-access"))
    if not screen:
        raise FAIL(UNKNOWN)
    return screen[1] == b"allowed"


def status(bundle, build, *, screen_supported=True):
    if not build.isdecimal() or int(build) < 28:
        raise FAIL(UNKNOWN)
    app, helper = window_status(bundle, build)
    return app, helper, screen_status(bundle, build) if screen_supported else None


def compare_running():
    """Check only the selected bundle and distinct, verified running copies."""
    if sys.platform != "darwin":
        raise FAIL("Run this shortcut on the Mac.")
    major = int(platform.mac_ver()[0].split(".")[0])
    bundle, identity = identify()
    build = identity[0]
    pids = voice.running_pids()
    if pids is None:
        raise FAIL("Cannot verify running copies. Check Activity Monitor for RealtimeDesktop.")
    copies = [(pid, voice.running_build(pid)) for pid in pids]

    def selected():
        if identify() != (bundle, identity):
            raise FAIL(CHANGED)

    def describe(path, number, permissions):
        app, helper, screen = permissions
        screen_text = "not checked" if screen is None else "allowed" if screen else "needed"
        return (f"Build {number} · {location(path, number)}\n"
                f"  Accessibility {'allowed' if app else 'needed'} · "
                f"Helper {'passed' if helper else 'unavailable'} · Screen Recording {screen_text}")

    print("Checking fresh Finder launches. Current sessions can have different access.", flush=True)
    if major >= 27:
        print("In Privacy & Security, macOS lists Accessibility under Device Control and Data Access.")
    selected()
    app, helper = window_status(bundle, build)
    selected()
    screen = screen_status(bundle, build) if major >= 14 else None
    selected()
    lines = ["Selected for Try Realtime Voice · " + describe(bundle, build, (app, helper, screen))]
    checked = {bundle}
    step = next_permission(major, app, helper, screen)
    other_grant = None
    failed = False
    for pid, copy in copies:
        try:
            if copy is None or voice.running_build(pid) != copy:
                raise FAIL(UNKNOWN)
            path = copy.app.parents[2]
            where = location(path, copy.build)
            if path in checked:
                reason = "selected copy" if path == bundle else "same copy already checked"
                lines.append(f"PID {pid} · Build {copy.build} · {reason}")
                continue
            if int(copy.build) < 22:
                lines.append(f"PID {pid} · Build {copy.build} · too old for an access check")
                continue
            before = voice.running_identity(copy)
            allowed, passed = window_status(path, copy.build)
            if voice.running_identity(copy) != before:
                raise FAIL(UNKNOWN)
            capture = None
            if int(copy.build) >= 28 and major >= 14:
                capture = screen_status(path, copy.build)
                if voice.running_identity(copy) != before:
                    raise FAIL(UNKNOWN)
            checked.add(path)
            lines.append(f"Running copy · PID {pid} · " +
                         describe(path, copy.build, (allowed, passed, capture)))
            if step and other_grant is None:
                granted = allowed if step[0] == "Accessibility" else capture is True
                if granted:
                    other_grant = f"Build {copy.build} at {where}"
        except (FAIL, OSError, ValueError, subprocess.SubprocessError):
            failed = True
            lines.append(f"PID {pid} · Unable to verify this running copy or its access.")
    selected()
    if not copies:
        lines.append("No running Realtime Desktop copies found.")
    if app and helper:
        lines.append(window_step(build))
    if step:
        if other_grant:
            lines.append(f"{other_grant} already has access under {step[1]}."
                         + (" Keep its grant." if step[0] == "ScreenCapture" else ""))
        lines.append(instruction(build, step))
        lines.append(SHOW)
        lines.append(f"Drag this exact copy from Finder · {location(bundle, build)}")
    elif app and not helper:
        lines.append(helper_step(build))
    if int(build) < 32:
        lines.append("This voice build launches from Terminal. Confirm access in Check setup.")
    lines.append("Voice selection and permissions are unchanged.")
    print("\n".join(lines))
    return int(failed)


def voice_summary(bundle, build, via_bridge):
    """Read Finder permissions once without switching focus or requesting access."""
    if not build.isdecimal() or int(build) < 28:
        return [f"Build {build} · Check permissions in the app using Check setup."]
    try:
        major = int(platform.mac_ver()[0].split(".")[0])
        app, helper, screen = status(bundle, build, screen_supported=major >= 14)
    except (FAIL, OSError, ValueError, subprocess.SubprocessError):
        return [f"Build {build} · Finder permissions unknown. Use Check setup in the app.", VOICE_MODES]
    states = ["Window control " + ("ready" if app and helper else "unavailable")]
    if screen is None:
        states.append("Visual controls require macOS 14 or newer")
    else:
        states.append("Screen Recording " + ("allowed" if screen else "needed for screenshots"))
        if not app and not screen:
            states[-1] += f" ({SCREEN_PANE})"
    installed = bundle == voice.installed_bundle()
    numbered = bundle.parent.name == f"Mac Build {build}"
    source = f" · {INSTALLED}" if installed else (f" · dist/Mac Build {build}" if numbered else "")
    lines = [f"Selected Build {build}{source} · Finder · " + " · ".join(states)]
    if app and helper and via_bridge:
        lines.append(window_step(build))
    elif not (app and helper):
        lines.append(VOICE_MODES)
    step = next_permission(major, app, helper, screen)
    if step:
        optional = "Optional for vision. " if step[0] == "ScreenCapture" else ""
        lines.append(optional + instruction(build, step))
        if not app and (installed or numbered):
            lines.append(f"Use the app in {bundle.parent.name}. A switch for another copy may not apply.")
        lines.append("Click +, press Shift-Command-G and paste this exact app path.")
        lines.append(str(bundle))
        if installed or numbered:
            lines.append(SHOW)
    elif app and not helper:
        lines.append(helper_step(build))
    if not via_bridge:
        lines.append("This older build starts directly from Terminal. Verify access again in Check setup.")
    return lines


def reveal(bundle, identity):
    if identify() != (bundle, identity):
        raise FAIL(CHANGED)
    if voice.local_tool(["/usr/bin/open", "-R", str(bundle)]).returncode:
        raise FAIL("Open the folder printed above in Finder and select Realtime Desktop.app.")
    if identify() != (bundle, identity):
        raise FAIL(CHANGED)


def recheck_window_access(bundle, identity, pane):
    """One user-triggered check of the same app, without reopening Settings."""
    if not (sys.stdin and sys.stdin.isatty() and sys.stdout and sys.stdout.isatty()):
        return 0
    build = identity[0]
    try:
        prompt = f"After enabling Build {build}, press Return to check access once or type q to finish. "
        choice = input("Type f to show this app in Finder again. " + prompt)
        if choice.strip().lower() == "f":
            reveal(bundle, identity)
            choice = input(prompt)
    except (EOFError, KeyboardInterrupt):
        return 0
    if choice.strip():
        return 0
    if identify() != (bundle, identity):
        raise FAIL(CHANGED)
    app, helper = window_status(bundle, build)
    if identify() != (bundle, identity):
        raise FAIL(CHANGED)
    if not app:
        print(f"Build {build} still needs access. {STALE_WINDOW_GRANT}")
        print(f"In {pane}, click +, press Shift-Command-G and paste this path.")
        print(str(bundle))
        return 1
    if not helper:
        print(helper_step(build))
        return 1
    print(f"Window control passed for Build {build}. The app and its desktop helper both have access.")
    print("Save any drafts in older copies. Open Try Realtime Voice.command.")
    print(window_step(build))
    return 0


def guide(check_only, *, reveal_only=False, window_build=None, window_only=False):
    if sys.platform != "darwin":
        raise FAIL("Run this shortcut on the Mac.")
    if check_only and reveal_only:
        raise FAIL("Choose either --check-only or --reveal.")
    major = int(platform.mac_ver()[0].split(".")[0])
    window_only = window_only or window_build is not None
    if major < 13:
        raise FAIL("Run this shortcut on macOS 13 or later.")
    if major < 14 and not (window_only or reveal_only):
        raise FAIL("Visual buttons require macOS 14 or later.")
    pane = control_pane(major)
    bundle, identity = identify()
    build = identity[0]
    if window_build is not None and (
            build != window_build or bundle != voice.DIST / f"Mac Build {window_build}/Realtime Desktop.app"):
        raise FAIL(CHANGED)
    print(f"Selected for Try Realtime Voice · Build {build}\n{bundle}", flush=True)
    if reveal_only:
        reveal(bundle, identity)
        print(f"Revealed Build {build} in Finder. Voice selection and permissions are unchanged.")
        print(f"If {pane} asks for an app, drag the highlighted Realtime Desktop.app from "
              f"{bundle.parent.name}. Leave the helper inside the app.")
        return 0
    try:
        running = voice.running_copies(build)
    except FAIL:
        running = "Running copies unknown. Check Activity Monitor for RealtimeDesktop."
    print(running or "Running now · No Realtime Desktop copies found")
    if running:
        print("Before starting voice, quit running copies so they release Global Stop.")
        print(voice.QUIT_HELP)
    print(f"Checking Finder access for Build {build} only. A grant for another build or copy may not apply.",
          flush=True)
    app, helper, screen = status(bundle, build, screen_supported=not window_only)
    if identify() != (bundle, identity):
        raise FAIL(CHANGED)
    print(f"{pane} · {'Allowed' if app else 'Needed'}")
    print(f"Desktop helper · {'Passed' if helper else 'Unavailable'}")
    if app and helper:
        print(window_step(build))
    if window_only and app and helper:
        print("Window control passed. Quit other copies before opening Try Realtime Voice.command.")
        return 0
    if screen is not None:
        print(f"Screen Recording · {'Allowed' if screen else 'Needed'}")
    if app and helper and screen:
        print(f"Finder access passed for Build {build}. Open Try Realtime Voice.command when ready.")
        if int(build) < 32:
            print("This build starts directly from Terminal, which can have different permissions.")
        print("In that session, click Check setup to confirm the app, helper and screen access.")
        return 0
    print("Preview works without these grants. Setup stays on this Mac.")
    step = next_permission(major, app, helper, screen)
    if step is None:
        print(helper_step(build))
        return 1
    if check_only:
        print(instruction(build, step))
        print("Click +, press Shift-Command-G and paste the full app path above.")
        if not app:
            print('For guided window access, run ./"Set Up Realtime Desktop.command" --guide')
        else:
            print("Run Set Up Realtime Desktop.command without flags for help with access.")
        print(SHOW)
        return 1
    target, pane, _ = step
    reveal(bundle, identity)
    if voice.local_tool(["/usr/bin/open", BASE + target]).returncode:
        raise FAIL(f"Open System Settings → Privacy & Security → {pane}.")
    print(f"\n1. Move System Settings beside Finder so you can see the selected app in {bundle.parent.name}.")
    print(f"2. Drag the highlighted Realtime Desktop.app icon from Finder into the app list in "
          f"System Settings → Privacy & Security → {pane}.")
    print(f"3. Turn on the switch for that copy (Build {build}). Confirm if macOS asks.")
    if target == "Accessibility":
        print(STALE_WINDOW_GRANT)
    print("If you cannot drag, click +, press Shift-Command-G and paste this exact path.")
    print(str(bundle), flush=True)
    if target == "Accessibility":
        return recheck_window_access(bundle, identity, pane)
    print("Quit and reopen after granting access. Run setup again to check screen access.")
    return 0


def main(args):
    if args == ["--setup-tested"]:
        if sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0]) < 13:
            raise FAIL("Run this shortcut on macOS 13 or later.")
        import verified_build
        print(verified_build.select(TESTED_BUILD), flush=True)
        return guide(False, window_build=TESTED_BUILD)
    if len(args) == 2 and args[0] == "--use-verified":
        if sys.platform != "darwin":
            raise FAIL("Run this shortcut on the Mac.")
        if not re.fullmatch("[1-9][0-9]{0,11}", args[1]):
            raise FAIL("Specify a numbered Mac build.")
        import verified_build
        print(verified_build.select(args[1]))
        print("The selection applies to future voice sessions. Running apps and permissions are unchanged.")
        print(f"To check this copy, run {CHECK}")
        return 0
    if args in (["--use-installed"], ["--use-development"]):
        return choose_copy(args == ["--use-installed"])
    if args == ["--compare-running"]:
        return compare_running()
    if args == ["--guide"]:
        return guide(False, window_only=True)
    if args not in ([], ["--check-only"], ["--reveal"]):
        raise FAIL("Use Set Up Realtime Desktop.command with --guide, --check-only, --reveal, "
                   "--compare-running, --setup-tested, --use-verified NUMBER, --use-installed, "
                   "--use-development or no flags.")
    return guide("--check-only" in args, reveal_only="--reveal" in args)


if __name__ == "__main__":
    try:
        sys.exit(main(sys.argv[1:]))
    except FAIL as error:
        sys.exit(str(error))
    except (OSError, ValueError, subprocess.SubprocessError):
        sys.exit(UNKNOWN)
