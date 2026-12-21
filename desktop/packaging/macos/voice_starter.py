"""Finder-only private voice entry point. The owner sends no input. EOF cancels."""
import hashlib
import io
import os
from pathlib import Path
import plistlib
import signal
import stat
import sys
import threading
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # Isolated Python omits the script directory.
import try_voice as voice
import verified_build as release


# The UI receives single-byte phases, never CLI text, credentials, user
# paths or raw exceptions. Exit codes are decoded in VoiceStarter.swift.
PHASES = {
    "creating": b"C", "assigning": b"A", "preparing": b"P", "loading": b"L",
    "connecting": b"T", "opening": b"O", "connected": b"R", "release_failed": b"F",
}
WRONG_COPY, APP, ARCHIVE, ROUTE, ACTIVE, SETUP, SDK, START, RELEASE, CANCEL = range(10, 20)


def verify_copy(build):
    """Bind the actual on-disk app to the independently pinned Mac ZIP, read-only."""
    if build not in release.ARCHIVES or int(build) < 53 or voice.selection() != voice.Selection(build):
        raise voice.provision.Failure("Unexpected voice selection.")
    release._directory(voice.DIST)
    folder = voice.DIST / f"Mac Build {build}"
    archive = voice.DIST / f"RealtimeDesktop-{build}-macOS.zip"
    data = io.BytesIO()
    release._read(archive, copy=data)
    if hashlib.sha256(data.getbuffer()).hexdigest() != release.ARCHIVES[build]:
        raise voice.provision.Failure("Wrong Mac ZIP.")
    prefix = "Realtime Desktop.app/"
    with zipfile.ZipFile(data) as bundle:
        expected = {item.filename[len(prefix):]: hashlib.sha256(bundle.read(item)).hexdigest()
                    for item in bundle.infolist() if item.filename.startswith(prefix) and not item.is_dir()}
    actual = release._verify(folder, build)
    if not expected or {name: value for name, value in actual.items() if value is not None} != expected:
        raise voice.provision.Failure("Wrong Mac app.")


def start(build, offline, report):
    failure = ACTIVE
    try:
        with voice.voice_lock():
            failure = WRONG_COPY
            if voice.select_launcher() != build:
                return WRONG_COPY
            failure = APP
            target = voice.preflight(check_only=True)
            verify_copy(build)
            if voice.preflight(check_only=True) != target or voice.connect.bridge_for(voice.connect.APP) is None:
                return APP
            failure = ARCHIVE
            if not voice.verified_archive():
                return ARCHIVE
            failure = ROUTE
            route = voice.server_route()
            if route[1] is not None:
                return ROUTE
            failure = SDK
            from prime_sandboxes import APIClient, SandboxClient
            if offline:
                return 0
            client = SandboxClient(APIClient())
            failure = SETUP
            identity, existing = voice.interactive_preflight(finder=True)
            if target != identity or existing != route[0] or route != voice.server_route():
                return SETUP
            failure = START

            def progress(phase):
                nonlocal failure
                if phase == "release_failed":
                    failure = RELEASE
                report(phase)

            result = voice.run(client, existing, identity=identity, progress=progress)
            if result in (130, 143):
                return CANCEL
            return failure if result else 0
    except KeyboardInterrupt:
        return CANCEL
    except voice.provision.Failure as exc:
        if str(exc).startswith("Voice startup cancelled."):
            return CANCEL
    except Exception:
        pass  # The starter reports only the failed stage.
    return failure


def support_path(build):
    if build not in release.ARCHIVES or int(build) < 53:
        raise voice.provision.Failure("Unknown Mac release.")
    return Path.home() / "Library/Application Support/Realtime Voice" / f"Build {build}"


def configure(info):
    # The installed launcher never loads code or archives from Documents.
    # Its signed origin is used only to recognize an older running process.
    origin = info.get("RTDevelopmentDist")
    if origin is None:
        voice.DIST = HERE.parents[2]
        voice.DEVELOPMENT_DIST = None
    else:
        if HERE.parents[1] != Path.home() / "Applications/Start Realtime Voice.app":
            raise voice.provision.Failure("Unexpected starter location.")
        folder = support_path(info["RTVoiceBuild"])
        if folder.resolve(strict=True) != folder:
            raise voice.provision.Failure("Unexpected voice install location.")
        for path in (folder.parent, folder):
            release._directory(path)
        voice.DIST = folder
        voice.DEVELOPMENT_DIST = Path(origin)
    voice.BUNDLE = voice.DIST / voice.BUNDLE.name


def main():
    if sys.platform != "darwin" or sys.argv[1:] not in ([], ["--preflight"]):
        return APP
    offline = bool(sys.argv[1:])
    if not offline and not stat.S_ISFIFO(os.fstat(0).st_mode):
        return SETUP
    info = plistlib.loads((HERE.parent / "Info.plist").read_bytes())
    try:
        configure(info)
    except Exception:
        return APP
    # Keep the parent's pipe private even if a dependency writes to fd 1.
    output = os.dup(1)
    with open(os.devnull, "wb") as sink:
        os.dup2(sink.fileno(), 1)
        os.dup2(sink.fileno(), 2)

    def report(phase):
        try:
            os.write(output, PHASES[phase])
        except BrokenPipeError:
            pass  # The owner pipe below drives normal cancellation and cleanup.

    def interrupt(*_):
        raise KeyboardInterrupt

    def watch_owner():
        try:
            os.read(0, 1)  # One blocking read, including if Finder force-quits the starter.
        finally:
            os.kill(os.getpid(), signal.SIGTERM)

    signal.signal(signal.SIGHUP, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    if not offline:
        threading.Thread(target=watch_owner, daemon=True).start()
    return start(info["RTVoiceBuild"], offline, report)


if __name__ == "__main__":
    sys.exit(main())
