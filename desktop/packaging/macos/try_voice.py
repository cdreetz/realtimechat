"""User-initiated voice preview. --preflight stays offline. --check-only uses a real server."""
from __future__ import annotations

from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import select
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tempfile
import time
from typing import NamedTuple
import uuid

import connect
import provision

DIST = Path(__file__).resolve().parents[2] / "dist"
DEVELOPMENT_DIST = None  # Only the sealed Finder installer may name a previous copy for review.
BUNDLE = DIST / "realtime-inference-linux-sm90.tar.gz"
# This development launcher uses the tested non-instrumented release archive.
EXPECTED = "e02088a836459d623534207ab00b084863d9d5c3c473c152d0fa014f9bfb172f"
LIFETIME = 45
INVALID_APP = "Rebuild the signed Realtime Desktop app and its helper together in desktop/dist."
DUPLICATE = "Realtime Desktop is already running. Quit the other copy before reconnecting."
QUIT_HELP = ("Save work and press Command-Q in each copy. If there’s no window, match "
             "RealtimeDesktop and its PID in Activity Monitor and choose Stop → Quit.")
BAD_HINT = "The saved preview server hint is invalid or unsafe."
NO_BILLING = "No new GPU requested."
SANDBOX = re.compile(r"[a-z0-9]{24}")

# The actual server is detached by provision.py. Only the readiness check
# waits here, inside Prime. No credential leaves the sandbox in this command.
READY = r"""
set -eu
route=$1
pending=gateway
marked() {
    # Consult fixed installer messages only on a failed, newly owned host.
    # No log contents, command output or paths leave the sandbox.
    local log=/root/rt-start.log
    [[ -f $log && ! -L $log ]] && LC_ALL=C tail -c 65536 "$log" 2>/dev/null | LC_ALL=C grep -Eq -- "$1"
}
failed() {
    [[ $route == cold ]] || exit 1
    local stage role
    if [[ ! -f /root/.rt-provision/bootstrap ]]; then
        stage=packages
    elif marked '^(SHA-256 mismatch for |Staged model changed |Refusing to replace unverified file )'; then
        stage=integrity
    elif marked '^Failed to prepare models '; then
        stage=weights
    elif marked '^(Failed to prepare voice-CUDA |No usable NVIDIA device|This bundle requires a compute capability|Unresolved dependencies for )'; then
        stage=cuda
    elif marked '^Failed to prepare voice '; then
        stage=voice
    elif marked '^Launching inference\.'; then
        stage=$pending
        for role in gateway chat worker vision; do
            if marked "^($role (exited with status|startup timed out|failed consecutive)|Failed to launch $role\.)"; then
                stage=$role
                break
            fi
        done
    elif marked '^Ready: voice-CUDA after ' && ! marked '^Ready: models after '; then
        stage=weights
    elif marked '^Ready: models after ' && ! marked '^Ready: voice-CUDA after '; then
        stage=voice
    else
        stage=setup
    fi
    # Success here means the diagnostic ran. Only RT_READY_TO_AUTH may
    # proceed to the separate authenticated health check on the Mac.
    printf 'RT_VOICE_FAILED=%s\n' "$stage"
    exit 0
}
pid=$(cat /root/rt-start.pid 2>/dev/null) || failed
[[ "$pid" =~ ^[1-9][0-9]{0,9}$ ]] || failed
probe() {
    command -v curl >/dev/null || return 1
    [[ $(curl -q --silent --noproxy '*' --max-time 2 -o /dev/null -w '%{http_code}' \
        "http://127.0.0.1:$1/$2") == "$3" ]]
}
while kill -0 "$pid" 2>/dev/null; do
    # A crashed bootstrap can remain as a zombie until the init process reaps it.
    grep -q '^State:.*Z' "/proc/$pid/status" 2>/dev/null && break
    # Only the pinned cold launch guarantees these three local backends.
    # Match supervisor.py, without sending any credentials or following redirects.
    if ! probe 9041 v1/health 401; then
        pending=gateway
    elif [[ $route == cold ]] && ! probe 8087 health 200; then
        pending=chat
    elif [[ $route == cold ]] && ! probe 8088 health 200; then
        pending=worker
    elif [[ $route == cold ]] && ! probe 8089 health 200; then
        pending=vision
    else
        echo RT_READY_TO_AUTH
        exit 0
    fi
    # Leave room for the fixed diagnostic before the outer timeout.
    if [[ $route == cold && $SECONDS -ge 410 ]]; then break; fi
    sleep 1
done
failed
"""

STARTUP_FAILURES = {
    b"packages": "Prime couldn't finish installing Linux packages. Retry when Ubuntu mirrors are reachable.",
    b"integrity": "A model failed verification. Check the pinned model release before retrying.",
    b"weights": "Model setup didn't finish. Check Hugging Face availability and free space on Prime.",
    b"voice": "The voice runtime didn't finish installing. Check Python package access on Prime.",
    b"cuda": "GPU initialization failed. Check the H200 driver and CUDA 12 runtime on Prime.",
    b"setup": "The private server setup stopped. Check the Linux archive and available disk space.",
    b"gateway": "The voice gateway didn't become ready. Check the speech runtime and GPU capacity.",
    b"chat": "The chat model didn't become ready. Check available GPU memory on Prime.",
    b"worker": "The background model didn't become ready. Check available GPU memory on Prime.",
    b"vision": "The screenshot model didn't become ready. Check available GPU memory on Prime.",
}


def local_tool(args, *, timeout=10):
    """Run a system tool with no provider environment or raw diagnostics."""
    return subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin"},
                          timeout=timeout)


class Selection(NamedTuple):
    build: str | None
    digest: str | None = None
    previous: str | None = None


def installed_bundle():
    return Path.home() / "Applications/Realtime Desktop.app"


def selection():
    """One atomic marker. Never take a filesystem path from its contents."""
    try:
        fd = os.open(DIST / ".voice-build", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return Selection(None)
    except OSError:
        raise provision.Failure("Cannot verify the selected voice build. " + NO_BILLING) from None
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_mode & 0o022 or info.st_nlink != 1):
            raise provision.Failure("Unsafe voice build selection. " + NO_BILLING)
        value = os.read(fd, 110)
    finally:
        os.close(fd)
    if re.fullmatch(rb"[1-9][0-9]{0,11}\n?", value):
        return Selection(value.strip().decode("ascii"))
    match = re.fullmatch(rb"installed-v1 ([1-9][0-9]{0,11}) ([0-9a-f]{64}) (-|[1-9][0-9]{0,11})\n", value)
    if match and int(match[1]) >= 33:
        return Selection(match[1].decode(), match[2].decode(),
                         None if match[3] == b"-" else match[3].decode())
    raise provision.Failure("Unexpected selection in dist/.voice-build. " + NO_BILLING)


def selected_build():
    return selection().build


def installed_digest():
    """Pin the signed launcher plus its metadata and both nested executables."""
    bundle = installed_bundle()
    contents = bundle / "Contents"
    failure = ("Could not verify ~/Applications/Realtime Desktop.app. "
               "Install a trusted copy of Build 33 or later. " + NO_BILLING)
    try:
        if bundle.resolve(strict=True) != bundle:
            raise provision.Failure(failure)
        for folder in (bundle.parent.parent, bundle.parent, bundle, contents,
                       contents / "MacOS", contents / "Helpers"):
            info = folder.lstat()
            if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
                raise provision.Failure(failure)
        digest = hashlib.sha256()
        for path in (contents / "Info.plist", contents / "MacOS/RealtimeDesktop",
                     contents / "Helpers/realtime-desktop", contents / "Helpers/LaunchBridge"):
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, "rb") as stream:
                info = os.fstat(stream.fileno())
                if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                        or info.st_mode & 0o022 or info.st_nlink != 1
                        or not 0 < info.st_size <= 256 << 20):
                    raise provision.Failure(failure)
                digest.update(struct.pack(">Q", info.st_size))
                for block in iter(lambda: stream.read(262144), b""):
                    digest.update(block)
                current = path.lstat()
                if (not os.path.samestat(info, current) or info.st_ctime_ns != current.st_ctime_ns
                        or stream.tell() != info.st_size):
                    raise provision.Failure(failure)
        return digest.hexdigest()
    except (OSError, RuntimeError):
        raise provision.Failure(failure) from None


def selected_bundle(selected):
    choice = selection()
    if choice.build != selected:
        raise provision.Failure("Selected Mac build changed. " + NO_BILLING)
    if choice.digest is None:
        folder = DIST if selected is None else DIST / f"Mac Build {selected}"
        return folder / "Realtime Desktop.app"
    if installed_digest() != choice.digest:
        raise provision.Failure("The installed app changed. Verify it before running setup "
                                "with --use-installed again. " + NO_BILLING)
    return installed_bundle()


@contextmanager
def voice_lock(*, diagnose=False):
    fd = os.open(DIST / ".voice-lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_mode & 0o022 or info.st_nlink != 1):
            raise provision.Failure("Voice preview lock is unsafe. " + NO_BILLING)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if diagnose:
                check_duplicate(selected_build())
            raise provision.Failure("Quit the active voice session before changing the selection.") from None
        yield


def save_selection(previous, data):
    target = DIST / ".voice-build"
    if previous != selection():
        raise provision.Failure("Selection changed. Run setup again.")
    if data is None:
        target.unlink()
        return
    with tempfile.NamedTemporaryFile(dir=DIST, delete=False) as output:
        temp = Path(output.name)
        try:
            output.write(data.encode("ascii"))
            output.flush()
            os.fsync(output.fileno())
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)


def change_selection(*, installed):
    try:
        info = DIST.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise provision.Failure("Use a private desktop/dist folder for setup.")
        with voice_lock():
            before = selection()
            previous = before.previous if before.digest else before.build
            if not installed:
                if before.digest:
                    save_selection(before, previous + "\n" if previous else None)
                return None
            bundle = installed_bundle()
            digest = installed_digest()
            identity = app_identity(bundle / "Contents/MacOS/RealtimeDesktop")
            number = identity[0]
            if not re.fullmatch("[1-9][0-9]{0,11}", number) or int(number) < 33:
                raise provision.Failure("Installed voice requires Build 33 or later.")
            if digest != installed_digest():
                raise provision.Failure("The installed app changed. Verify it before selecting it again.")
            save_selection(before, f"installed-v1 {number} {digest} {previous or '-'}\n")
            return bundle, identity
    except OSError:
        raise provision.Failure("Cannot save the voice selection. Check access to desktop/dist.") from None


def bind_installed():
    return change_selection(installed=True)


def unbind_installed():
    change_selection(installed=False)


def app_identity(app=None):
    """Check one exact bundle without changing the voice launch target."""
    if app is None:
        app = connect.APP
    contents = app.parents[1]
    bundle = contents.parent
    helper = contents / "Helpers/realtime-desktop"
    info = contents / "Info.plist"
    try:
        paths = (bundle.parent, bundle, contents, app.parent, helper.parent, info, app, helper)
        if any(path.is_symlink() for path in paths) or not info.is_file() or info.stat().st_size > 65536:
            raise provision.Failure(INVALID_APP)
        if not all(path.is_file() and os.access(path, os.X_OK) for path in (app, helper)):
            raise provision.Failure(INVALID_APP)
        metadata = plistlib.loads(info.read_bytes())
        build = metadata.get("CFBundleVersion")
        if not (metadata.get("CFBundleIdentifier") == "com.cdreetz.RealtimeDesktop"
                and metadata.get("CFBundleExecutable") == app.name
                and metadata.get("CFBundlePackageType") == "APPL"
                and metadata.get("NSMicrophoneUsageDescription", "").strip()
                and re.fullmatch("[0-9]{1,12}", build)):
            raise provision.Failure(INVALID_APP)
        verify = ["/usr/bin/codesign", "--verify", "--strict"]
        for args in ([*verify, helper], [*verify, "--deep", bundle]):
            if local_tool(args).returncode:
                raise provision.Failure(INVALID_APP)
        rights = local_tool(["/usr/bin/codesign", "--display", "--entitlements", "-", "--xml", app])
        if rights.returncode or plistlib.loads(rights.stdout).get("com.apple.security.device.audio-input") is not True:
            raise provision.Failure("The signed launcher lacks microphone access. Rebuild the Mac app.")
        # A new build may have replaced the bundle during a long model install.
        bridge = connect.bridge_for(app)
        files = [info, app, helper] + ([bridge] if bridge is not None else [])
        return build, tuple((s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) for s in
                            (file.stat() for file in files))
    except provision.Failure:
        raise
    except Exception:
        raise provision.Failure(INVALID_APP) from None


def process_record(pid):
    """Read only a same-user executable path and launch time, never argv or environment."""
    if sys.platform != "darwin" or not 1 < pid < 2**31:
        return None
    import ctypes
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    # Darwin sys/proc_info.h, PROC_PIDTBSDINFO (3). Reject an unexpected
    # layout. Check PID and effective UID before requesting the executable.
    layout = struct.Struct("=12I48s6I2Q")
    info = ctypes.create_string_buffer(layout.size)
    lib.proc_pidinfo.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                                 ctypes.c_void_p, ctypes.c_int]
    if lib.proc_pidinfo(pid, 3, 0, info, layout.size) != layout.size:
        return None
    fields = layout.unpack(info.raw)
    if fields[3] != pid or fields[5] != os.geteuid():
        return None
    path = ctypes.create_string_buffer(4096)
    lib.proc_pidpath.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    if not 0 < lib.proc_pidpath(pid, path, len(path)) < len(path):
        return None
    return path.value, (fields[-2] * 1_000_000 + fields[-1]) * 1000


class RunningCopy(NamedTuple):
    pid: int
    app: Path
    build: str
    started: int


def running_build(pid):
    """Best-effort labels for a duplicate. Uncertain identities remain blocked."""
    try:
        record = process_record(pid)
        if not record:
            return None
        path, started = record
        for root in (DIST, DEVELOPMENT_DIST):
            if root is None:
                continue
            match = re.fullmatch(re.escape(os.fsencode(root)) +
                                 rb"/(?:Mac Build ([1-9][0-9]{0,11})/)?Realtime Desktop\.app/Contents/MacOS/RealtimeDesktop",
                                 path)
            if match:
                break
        # Compare the process path before Path can collapse duplicate
        # separators or ".". No other copy in Applications is eligible.
        if not match and path != os.fsencode(installed_bundle() / "Contents/MacOS/RealtimeDesktop"):
            return None
        app = Path(os.fsdecode(path))
        info = app.parents[1] / "Info.plist"
        if app.resolve(strict=True) != app or not os.access(app, os.X_OK):
            return None
        with os.fdopen(os.open(info, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            for item in (app.stat(), os.fstat(stream.fileno())):
                if (not stat.S_ISREG(item.st_mode) or item.st_uid != os.geteuid()
                        or item.st_mode & 0o022 or item.st_ctime_ns > started):
                    return None
            raw = stream.read(65537)
        if not raw or len(raw) > 65536:
            return None
        meta = plistlib.loads(raw)
        number = meta.get("CFBundleVersion")
        if (meta.get("CFBundleIdentifier") != "com.cdreetz.RealtimeDesktop"
                or meta.get("CFBundleExecutable") != app.name or meta.get("CFBundlePackageType") != "APPL"
                or not re.fullmatch("[1-9][0-9]{0,11}", number)
                or (match and match[1] and match[1] != number.encode("ascii"))
                or process_record(pid) != record):
            return None
        return RunningCopy(pid, app, number, started)
    except Exception:
        # A process may exit or be replaced. Never expose system diagnostics.
        return None


def running_identity(copy):
    """Verify the launcher and nested code of a still-running local copy."""
    if running_build(copy.pid) != copy:
        raise provision.Failure(INVALID_APP)
    contents = copy.app.parents[1]
    helper = contents / "Helpers/realtime-desktop"
    paths = [copy.app, contents / "Info.plist", helper]
    bridge = helper.with_name("LaunchBridge")
    if int(copy.build) >= 32 or bridge.exists():
        paths.append(bridge)
    # Validate the actual installation tree. An installed process need not
    # have a development dist directory beside the setup script.
    installed = installed_bundle()
    root = installed.parent.parent if contents.parent == installed else DIST
    if DEVELOPMENT_DIST is not None and DEVELOPMENT_DIST in contents.parents:
        root = DEVELOPMENT_DIST
    for directory in (root, contents.parent.parent, contents.parent, contents,
                      copy.app.parent, helper.parent):
        info = directory.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o022:
            raise provision.Failure(INVALID_APP)
    for path in paths:
        info = path.lstat()
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_mode & 0o022 or info.st_ctime_ns > copy.started):
            raise provision.Failure(INVALID_APP)
    identity = app_identity(copy.app)
    if identity[0] != copy.build or running_build(copy.pid) != copy:
        raise provision.Failure(INVALID_APP)
    return identity


def running_pids():
    """An empty tuple means no matches. None means unusable process output."""
    try:
        result = local_tool(["/usr/bin/pgrep", "-x", "-u", str(os.geteuid()), connect.APP.name])
    except (OSError, subprocess.SubprocessError):
        result = None
    if result and result.returncode == 1:
        return ()
    if not result or result.returncode != 0:
        raise provision.Failure("Cannot check for other Realtime Desktop copies. Check macOS process access.")
    raw = result.stdout or b""
    if re.fullmatch(rb"[1-9][0-9]{0,9}(?:\n[1-9][0-9]{0,9}){0,7}\n?", raw):
        pids = tuple(int(pid) for pid in raw.splitlines())
        if all(1 < pid < 2**31 for pid in pids):
            return pids
    return None


def running_copies(build):
    """Describe same-user launchers without opening a copy or exposing process arguments."""
    pids = running_pids()
    if pids == ():
        return
    if pids:
        known, unknown = [], []
        for pid in pids:
            copy = running_build(pid)
            if copy:
                number, selected = copy.build, copy.app == connect.APP
                label = ", selected copy" if selected else ", other copy" if number == build else ""
                known.append(f"Build {number} (PID {pid}{label})")
            else:
                unknown.append(str(pid))
        if unknown:
            known.append("unverified build (PID " + ", ".join(unknown) + ")")
        if known:
            return "Running now · " + ", ".join(known)
    # pgrep did find a match. Malformed or excessive output cannot clear
    # the duplicate guard or be printed in the terminal.
    return "Running now · Realtime Desktop (build unknown)"


def check_duplicate(build):
    running = running_copies(build)
    if running is None:
        return
    lines = [DUPLICATE]
    if build:
        lines.append(f"This shortcut opens Build {build}.")
    lines.append(running)
    lines.append("After saving your drafts, double-click Try Realtime Voice.command. "
                 "If it can verify these copies, it can offer Quit and Continue.")
    lines.append(QUIT_HELP)
    lines.append("Reopen this shortcut. Verify app and helper in Check setup. "
                 "Different builds can have different permissions.")
    raise provision.Failure("\n".join(lines))


def review_copies(build, pids, *, check_only=True, finder=False):
    """Request a normal Quit only through the user's native confirmation.

    Reject the entire set if even one launcher cannot be identified. Send
    neither process arguments nor environment to the UI. The Swift side
    pins and rechecks the exact running apps before and after the alert.
    """
    if not pids or len(pids) > 8 or len(set(pids)) != len(pids):
        raise provision.Failure(DUPLICATE + " " + QUIT_HELP)
    copies = []
    for pid in pids:
        copy = running_build(pid)
        if copy is None or running_identity(copy)[0] != copy.build:
            raise provision.Failure("Can't verify every running copy. " + QUIT_HELP)
        copies.append(dict(pid=pid, executable=str(copy.app), build=copy.build, started_ns=copy.started))
    script = Path(__file__).resolve().with_name("RecoverVoice.swift")
    if running_pids() != pids:
        raise provision.Failure("The running copies changed. Reopen this shortcut. " + NO_BILLING)
    with tempfile.TemporaryDirectory() as work:
        request = Path(work).resolve() / "copies.json"
        with os.fdopen(os.open(request, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as out:
            json.dump(dict(selected=build, copies=copies), out)
        args = ["/usr/bin/xcrun", "swift", "-swift-version", "5", str(script)]
        if finder:
            # The sealed Finder starter ships a compiled version of this same
            # review, so it never needs to start a compiler or use Terminal.
            args = [str(Path(__file__).resolve().parents[1] / "Helpers/RecoverVoice")]
        if check_only:
            args.append("--check")
        result = local_tool([*args, str(request)], timeout=30 if check_only else 180)
    if result.returncode == 3 and not check_only:
        raise provision.Failure("Voice startup cancelled. " + NO_BILLING)
    if result.returncode or result.stdout != (b"VERIFIED\n" if check_only else b"QUIT\n"):
        raise provision.Failure("Couldn't confirm the running copies. " + QUIT_HELP)


def wait_for_quit(pids):
    """Wait for kernel exit notifications, with a single shared deadline.

    A request to quit can be declined. Never escalate to a signal, and
    let preflight rediscover all copies before provisioning a server.
    """
    deadline = time.monotonic() + 5
    with closing(select.kqueue()) as events:
        for pid in pids:
            watch = select.kevent(pid, filter=select.KQ_FILTER_PROC, fflags=select.KQ_NOTE_EXIT,
                                  flags=select.KQ_EV_ADD | select.KQ_EV_ONESHOT)
            try:
                if not events.control([watch], 1, max(0, deadline - time.monotonic())):
                    break
            except ProcessLookupError:
                continue  # This process already exited.


def interactive_preflight(*, finder=False):
    """Return the verified app and server together. Never reselect after Quit."""
    if not finder and (not sys.stdin or not sys.stdin.isatty() or not sys.stdout.isatty()):
        return preflight(diagnose=True), choose_server()
    pids = running_pids()
    if not pids:
        return preflight(diagnose=True), choose_server()
    # Verify the destination and available launch route before offering
    # to close any current session. No server request or permission probe.
    before = preflight(check_only=True)
    route = server_route()
    saved = choose_server(route)
    if not saved and not verified_archive():
        raise provision.Failure("Missing or changed GPU archive. " + NO_BILLING)
    if route != server_route():
        raise provision.Failure("Voice setup changed. Reopen this shortcut. " + NO_BILLING)
    try:
        review_copies(before[0], pids, check_only=False, finder=finder)
        wait_for_quit(pids)
    except (OSError, subprocess.SubprocessError):
        raise provision.Failure("Unable to review the running copies. " + QUIT_HELP) from None
    if preflight(diagnose=True) != before or route != server_route():
        raise provision.Failure("Voice setup changed. Reopen this shortcut. " + NO_BILLING)
    return before, saved


def preflight(check_only=False, *, diagnose=False):
    if not shutil.which("prime") or not shutil.which("ssh") or not hasattr(connect.select, "kqueue"):
        raise provision.Failure("Check the Prime CLI, OpenSSH and macOS Python installation.")
    selected = selected_build()
    bundle = selected_bundle(selected)
    identity = app_identity()
    if (connect.APP != bundle / "Contents/MacOS/RealtimeDesktop"
            or (selected is not None and identity[0] != selected)):
        raise provision.Failure("Selected Mac build changed or does not match. " + NO_BILLING)
    if not check_only:
        # Even a permission probe would start another launcher process.
        check_duplicate(identity[0])
    if diagnose and not check_only:
        # These nonactivating probes run only on a signed, version-checked
        # copy. A missing grant should never prevent a preview session.
        import setup_access
        bridge = connect.bridge_for(connect.APP)
        if bridge is not None:
            # Fail before allocating a GPU if Launch Services cannot start
            # this exact app. The probe has no token, UI or controller.
            try:
                passed = local_tool([str(bridge), "--probe", str(bundle)], timeout=15).returncode == 0
            except (OSError, subprocess.SubprocessError):
                passed = False
            if not passed:
                raise provision.Failure("Mac launch check failed. Quit other copies and verify this "
                                        "app in Finder. " + NO_BILLING)
        for line in setup_access.voice_summary(bundle, identity[0], bridge is not None):
            print(line, flush=True)
        if selected_bundle(selected) != bundle or app_identity() != identity:
            raise provision.Failure("The Mac app changed during the permission check. " + NO_BILLING)
    return identity


def select_launcher():
    selected = selected_build()
    connect.APP = selected_bundle(selected) / "Contents/MacOS/RealtimeDesktop"
    return selected


def recheck_target(path, identity):
    """Repeat after the SSH handshake, before starting the credentialed child."""
    try:
        if path != connect.APP or preflight() != identity:
            raise provision.Failure("The selected application changed. Reopen the voice shortcut.")
    except provision.Failure as error:
        raise connect.Failure(str(error)) from None


def preview_steps(build):
    """Describe the shipped Mac controls. The bridge always starts in preview."""
    if int(build) >= 53:
        return ("Use the Realtime Desktop menu bar icon to start listening or stop. "
                "Check the control mode before you speak. Preview makes no desktop changes.")
    if int(build) < 28:
        return "Wait for Controller connected. Check Session settings before starting the mic."
    if int(build) < 48:
        choose = ("In Session settings, check Launch only and leave "
                  "“Enable live desktop control for this session” unchecked.")
    else:
        choose = "Choose “Set up Launch only…” if shown, or open Session settings. Select Launch only."
    return ("Wait for Controller connected. The mic starts off.\n"
            "Preview only · Choose Start mic to talk without opening apps.\n"
            f"Open real apps · {choose}\n"
            "Keep Remote inference selected → Apply and restart → Start mic. "
            "Launch only lets commands open apps immediately, without moving windows or typing into apps.")


def create(client):
    from prime_sandboxes import CreateSandboxRequest
    request = CreateSandboxRequest(
        name="rt-voice-" + uuid.uuid4().hex[:10],
        docker_image="nvidia/cuda:12.8.1-devel-ubuntu22.04", arch="amd64",
        cpu_cores=4, memory_gb=12, disk_size_gb=38,
        gpu_count=1, gpu_type="H200_141GB", labels=["realtimechat"],
        timeout_minutes=LIFETIME)
    return client.create(request).id


def verified_archive():
    try:
        if BUNDLE.is_symlink() or not BUNDLE.is_file():
            return False
        digest = hashlib.sha256()
        with BUNDLE.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest() == EXPECTED
    except OSError:
        return False


@contextmanager
def startup_feedback(cold):
    # Prime buffers the output of sandbox run. Elapsed time is local,
    # never a guess about which remote step finished. Keep one blocking
    # RPC, and don't interfere with a caller's existing alarm.
    if not cold or not sys.stdout.isatty():
        yield
        return
    print("Waiting for the private server. Recent cold starts took about two minutes in total.",
          flush=True)
    if (signal.getsignal(signal.SIGALRM) != signal.SIG_DFL
            or signal.getitimer(signal.ITIMER_REAL) != (0, 0)):
        yield
        return
    started = time.monotonic()

    def reminder(*_):
        seconds = round(time.monotonic() - started)
        print(f"Still waiting for Prime to confirm the private services · {seconds}s elapsed.", flush=True)

    previous = signal.signal(signal.SIGALRM, reminder)
    try:
        signal.setitimer(signal.ITIMER_REAL, 30, 30)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def ready(sandbox, *, cold=False):
    # Include the additional ~3.3 GB of pinned vision weights on a fresh GPU.
    limit = 420 if cold else 20
    message = ("Could not confirm private server readiness. Check the Prime connection and CLI sign-in." if cold else
               "The saved preview server is unavailable. Check Prime or remove dist/.voice-preview "
               "before a billed run. No replacement GPU requested.")
    try:
        with startup_feedback(cold):
            data = provision.prime(["run", "--timeout", str(limit + 10), sandbox, "--", "timeout",
                                    str(limit), "bash", "-c", READY, "ready", "cold" if cold else "borrowed"],
                                   message, timeout=limit + 25)
    except (OSError, subprocess.SubprocessError, provision.Failure):
        raise provision.Failure(message) from None
    markers = [line for line in data.splitlines()
               if line.startswith((b"RT_READY_TO_AUTH", b"RT_VOICE_FAILED"))]
    if markers == [b"RT_READY_TO_AUTH"]:
        return
    if cold and len(markers) == 1 and markers[0].startswith(b"RT_VOICE_FAILED="):
        message = STARTUP_FAILURES.get(markers[0].partition(b"=")[2], message)
    raise provision.Failure(message)


@contextmanager
def finish_request():
    # A closed Terminal must not interrupt create between the remote
    # allocation and storing its ID, or cancel our own release request.
    stopped = False

    def defer(*_):
        nonlocal stopped
        stopped = True

    previous = {sig: signal.signal(sig, defer) for sig in (signal.SIGINT, signal.SIGHUP, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
    if stopped:
        raise KeyboardInterrupt


def run(client, existing=None, check_only=False, *, identity=None, progress=None):
    # The Terminal prompt can stay open while a different build starts.
    before = preflight(check_only)
    if identity is not None and identity != before:
        raise provision.Failure("The Mac build changed. Reopen this shortcut. " + NO_BILLING)
    report = progress or (lambda _phase: None)
    owned = None
    try:
        if existing is not None:
            if not SANDBOX.fullmatch(existing):
                raise provision.Failure("Invalid preview server.")
            sandbox = existing
            print("Connecting to the temporary Prime preview…", flush=True)
        else:
            if not verified_archive():
                raise provision.Failure("Missing or changed GPU archive. No sandbox requested.")
            print("Starting one billed Prime H200 for up to 45 minutes…", flush=True)
            report("creating")
            try:
                with finish_request():
                    sandbox = create(client)
                    if not isinstance(sandbox, str) or not SANDBOX.fullmatch(sandbox):
                        raise ValueError
                    owned = sandbox
            except Exception:
                raise provision.Failure("Could not confirm GPU creation. Check Prime for a pending "
                                        "rt-voice sandbox before trying again.") from None
            print("Waiting for Prime to assign the GPU…", flush=True)
            report("assigning")
            try:
                client.wait_for_creation(sandbox, max_attempts=90)
            except Exception:
                raise provision.Failure("Prime could not make the H200 available. Check GPU capacity.") from None
            print("Preparing speech, chat and private screenshot models on Prime…", flush=True)
            report("preparing")
            if provision.main([sandbox, "--archive", str(BUNDLE), "--sha256", EXPECTED, "--private-vision"]):
                return 1
        report("loading")
        if owned:
            ready(sandbox, cold=True)
        else:
            ready(sandbox)
        if preflight(check_only) != before:
            raise provision.Failure("The Mac build changed during setup. Reopen this shortcut.")
        if existing is not None and warm_server() != existing:
            raise provision.Failure("The saved preview server changed during setup. No new GPU requested.")
        args = [sandbox] + (["--check-only"] if check_only else [])
        options = {}
        if owned:
            options["provisioned_profile"] = "prime-vision-small-en-v1"
        if not check_only:
            def verify_target(path):
                recheck_target(path, before)
                report("opening")
                print(f"Opening Realtime Desktop · Build {before[0]} with private voice. "
                      "Keep this window open. Quit the app to disconnect.", flush=True)
                print(preview_steps(before[0]), flush=True)

            options["verify_target"] = verify_target
            if progress is not None:
                options["on_connected"] = lambda: report("connected")
        report("connecting")
        return connect.main(args, **options)
    finally:
        if owned:
            try:
                with finish_request():
                    client.delete(owned)
            except Exception:
                report("release_failed")
                raise provision.Failure("Could not confirm shutdown. Check Prime sandbox " + owned +
                                        ". The 45-minute limit still applies.") from None
            print("Temporary Prime server released.", flush=True)


class HintError(provision.Failure):
    pass


def warm_server():
    # Only a missing hint opts into the ordinary cold path. Don't treat an
    # invalid file, including a dangling symlink, as consent to a paid fallback.
    try:
        fd = os.open(DIST / ".voice-preview", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError:
        raise HintError(BAD_HINT) from None
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_mode & 0o022 or info.st_nlink != 1):
            raise HintError(BAD_HINT)
        raw = os.read(fd, 129)
    except OSError:
        raise HintError(BAD_HINT) from None
    finally:
        os.close(fd)
    match = re.fullmatch(rb"\s*([a-z0-9]{24})\s+([0-9]{1,11})\s*", raw)
    if len(raw) > 128 or not match:
        raise HintError(BAD_HINT)
    if time.time() >= int(match[2]):
        raise HintError("The saved preview server has expired.")
    return match[1].decode("ascii")


def server_route():
    """Preserve the difference between an absent hint and a failed check."""
    try:
        return warm_server(), None
    except HintError as error:
        return None, str(error)


def choose_server(route=None):
    server, error = server_route() if route is None else route
    if error is None:
        return server
    print(error, file=sys.stderr)
    if sys.stdin is not None and sys.stdin.isatty():
        try:
            if input("Type NEW for one billed Prime H200 (up to 45 minutes), or press Return to stop: ") == "NEW":
                return None
        except EOFError:
            pass
    raise provision.Failure(NO_BILLING)


def offline():
    identity = preflight(diagnose=True)
    try:
        saved = warm_server()
    except HintError as error:
        print(error, "A new billed GPU would need explicit confirmation.")
        saved = None
    if not saved and not verified_archive():
        raise provision.Failure("Missing or changed GPU archive. " + NO_BILLING)
    route = "Saved preview hint valid locally." if saved else "Cold launch archive verified."
    print(f"Offline checks passed · Build {identity[0]}. {route} No Prime requests. "
          "Account, server and microphone permissions were not tested.")
    return 0


def main():
    def interrupt(*_):
        raise KeyboardInterrupt

    if sys.platform != "darwin" or not DIST.is_dir() or DIST.is_symlink():
        print("Keep this shortcut beside the desktop source and its built Mac app.")
        return 1
    if sys.argv[1:] not in ([], ["--check-only"], ["--preflight"]):
        print("Use --preflight for free offline checks. --check-only contacts a real server and may bill a GPU.")
        return 2
    signal.signal(signal.SIGHUP, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        select_launcher()
        if "--preflight" in sys.argv:
            return offline()
        check_only = "--check-only" in sys.argv
        with voice_lock(diagnose=not check_only):
            if check_only:
                identity, existing = preflight(check_only=True), choose_server()
            else:
                identity, existing = interactive_preflight()
            print(f"Checked Realtime Desktop · Build {identity[0]}.", flush=True)
            from prime_sandboxes import APIClient, SandboxClient
            return run(SandboxClient(APIClient()), existing, check_only, identity=identity)
    except KeyboardInterrupt:
        return 130
    except provision.Failure as error:
        print(error, file=sys.stderr)
    except Exception:
        print("Could not start Prime voice. Check the Prime CLI sign-in and GPU availability.",
              file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
