"""User-initiated voice preview. --preflight stays offline. --check-only uses a real server."""
from contextlib import contextmanager
import fcntl
import hashlib
import os
from pathlib import Path
import plistlib
import re
import shutil
import signal
import stat
import subprocess
import sys
import time
import uuid

import connect
import provision

DIST = Path(__file__).resolve().parents[2] / "dist"
BUNDLE = DIST / "realtime-inference-linux-sm90.tar.gz"
# This development launcher uses the tested non-instrumented release archive.
EXPECTED = "a828ce8508653d0caf03e08323632d7287311f2003d9dca0deb694bfa977c7f5"
LIFETIME = 45
INVALID_APP = "Rebuild the signed Realtime Desktop app and its helper together in desktop/dist."
DUPLICATE = ("Realtime Desktop is already running. Quit the other copy so voice and Global Stop "
             "work in the same window.")
BAD_HINT = "The saved preview server hint is invalid or unsafe."
NO_BILLING = "No new GPU requested."
SANDBOX = re.compile(r"[a-z0-9]{24}")

# The actual server is detached by provision.py. Only the readiness check
# waits here, inside Prime. No credential leaves the sandbox in this command.
READY = r"""
set -eu
pid=$(cat /root/rt-start.pid)
[[ "$pid" =~ ^[1-9][0-9]{0,9}$ ]] || exit 1
probe() {
    command -v curl >/dev/null || return 1
    [[ $(curl -q --silent --noproxy '*' --max-time 2 -o /dev/null -w '%{http_code}' \
        "http://127.0.0.1:$1/$2") == "$3" ]]
}
while kill -0 "$pid" 2>/dev/null; do
    # A crashed bootstrap can remain as a zombie until the init process reaps it.
    grep -q '^State:.*Z' "/proc/$pid/status" && exit 1
    # Only the pinned cold launch guarantees these three local backends.
    # Match supervisor.py, without sending any credentials or following redirects.
    if probe 9041 v1/health 401 && {
        [[ "$1" == borrowed ]] || { probe 8087 health 200 && probe 8088 health 200 && probe 8089 health 200; }
    }; then
        echo RT_READY_TO_AUTH
        exit 0
    fi
    sleep 1
done
exit 1
"""


def local_tool(args):
    """Run a system tool with no provider environment or raw diagnostics."""
    return subprocess.run(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env={"PATH": "/usr/bin:/bin"},
                          timeout=10)


def selected_build():
    """An optional local build number keeps the approved full-control bundle intact."""
    try:
        fd = os.open(DIST / ".voice-build", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError:
        raise provision.Failure("Cannot verify the selected voice build. " + NO_BILLING) from None
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                or info.st_mode & 0o022 or info.st_nlink != 1):
            raise provision.Failure("Unsafe voice build selection. " + NO_BILLING)
        value = os.read(fd, 14)
    finally:
        os.close(fd)
    if not re.fullmatch(rb"[1-9][0-9]{0,11}\n?", value):
        raise provision.Failure("Expected a build number in dist/.voice-build. " + NO_BILLING)
    return value.strip().decode("ascii")


def app_identity():
    """Check the exact bundle connect.launch will use. No launch or user prompts."""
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


def preflight(check_only=False):
    if not shutil.which("prime") or not shutil.which("ssh") or not hasattr(connect.select, "kqueue"):
        raise provision.Failure("Check the Prime CLI, OpenSSH and macOS Python installation.")
    identity = app_identity()
    selected = selected_build()
    if selected is not None and (
            identity[0] != selected or connect.APP.parents[3] != DIST / f"Mac Build {selected}"):
        raise provision.Failure("Selected Mac build changed or does not match. " + NO_BILLING)
    if not check_only:
        # Match by executable name for this user only. Never inspect argv or
        # send a signal. pgrep exit 1 means no match, any other error is unsafe.
        try:
            result = local_tool(["/usr/bin/pgrep", "-x", "-u", str(os.geteuid()), connect.APP.name])
        except (OSError, subprocess.SubprocessError):
            result = None
        if result and result.returncode == 0:
            # Process names are identical across development builds. Show
            # only validated numeric IDs to help find a windowless copy.
            raw = result.stdout or b""
            ids = ""
            if re.fullmatch(rb"[1-9][0-9]{0,9}(?:\n[1-9][0-9]{0,9}){0,7}\n?", raw):
                ids = " (PID " + ", ".join(raw.decode("ascii").splitlines()) + ")"
            raise provision.Failure(
                f"{DUPLICATE} This shortcut opens Build {identity[0]}.\n"
                "Save your work and press Command-Q in each open copy. If a copy has no window, "
                f"open Activity Monitor, search for RealtimeDesktop{ids}, select that process "
                "and choose Stop → Quit. Then reopen this shortcut.")
        if not result or result.returncode != 1:
            raise provision.Failure("Cannot check for other Realtime Desktop copies. Check macOS process access.")
    return identity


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


def ready(sandbox, *, cold=False):
    # Include the additional ~3.3 GB of pinned vision weights on a fresh GPU.
    limit = 420 if cold else 20
    message = ("Voice startup failed. Check GPU placement and model downloads." if cold else
               "The saved preview server is unavailable. Check Prime or remove dist/.voice-preview "
               "before a billed run. No replacement GPU requested.")
    try:
        data = provision.prime(["run", "--timeout", str(limit + 10), sandbox, "--", "timeout",
                                str(limit), "bash", "-c", READY, "ready", "cold" if cold else "borrowed"],
                               message, timeout=limit + 25)
    except (OSError, subprocess.SubprocessError):
        raise provision.Failure(message) from None
    if len(re.findall(rb"(?m)^RT_READY_TO_AUTH\r?$", data)) != 1:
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


def run(client, existing=None, check_only=False, *, identity=None):
    # The Terminal prompt can stay open while a different build starts.
    before = preflight(check_only)
    if identity is not None and identity != before:
        raise provision.Failure("The Mac build changed. Reopen this shortcut. " + NO_BILLING)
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
            try:
                client.wait_for_creation(sandbox, max_attempts=90)
            except Exception:
                raise provision.Failure("Prime could not make the H200 available. Check GPU capacity.") from None
            print("Preparing speech, chat and private screenshot models on Prime…", flush=True)
            if provision.main([sandbox, "--archive", str(BUNDLE), "--sha256", EXPECTED, "--private-vision"]):
                return 1
        if owned:
            ready(sandbox, cold=True)
        else:
            ready(sandbox)
        if preflight(check_only) != before:
            raise provision.Failure("The Mac build changed during setup. Reopen this shortcut.")
        if existing is not None and warm_server() != existing:
            raise provision.Failure("The saved preview server changed during setup. No new GPU requested.")
        if not check_only:
            print(f"Opening Realtime Desktop · Build {before[0]} after the private server check. "
                  "Keep this window open. In the app, wait for Controller connected, then choose Start mic. "
                  "Quit the app to disconnect.", flush=True)
        args = [sandbox] + (["--check-only"] if check_only else [])
        if owned:
            # Require the new archive's authenticated profile before launch.
            return connect.main(args, provisioned_profile="prime-vision-small-en-v1")
        return connect.main(args)
    finally:
        if owned:
            try:
                with finish_request():
                    client.delete(owned)
            except Exception:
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


def choose_server():
    try:
        return warm_server()
    except HintError as error:
        print(error, file=sys.stderr)
    if sys.stdin is not None and sys.stdin.isatty():
        try:
            if input("Type NEW for one billed Prime H200 (up to 45 minutes), or press Return to stop: ") == "NEW":
                return None
        except EOFError:
            pass
    raise provision.Failure(NO_BILLING)


def offline():
    identity = preflight()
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
        selected = selected_build()
        if selected is not None:
            connect.APP = DIST / f"Mac Build {selected}" / "Realtime Desktop.app/Contents/MacOS/RealtimeDesktop"
        if "--preflight" in sys.argv:
            return offline()
        check_only = "--check-only" in sys.argv
        fd = os.open(DIST / ".voice-lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        with os.fdopen(fd, "r+b") as lock:
            info = os.fstat(fd)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
                    or info.st_mode & 0o022 or info.st_nlink != 1):
                raise provision.Failure("Voice preview lock is unsafe. " + NO_BILLING)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("A voice preview is already running. Check the other Terminal window.")
                return 1
            identity = preflight(check_only)
            print(f"Checked Realtime Desktop · Build {identity[0]}.", flush=True)
            existing = choose_server()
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
