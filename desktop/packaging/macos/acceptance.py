"""Validate a trusted Mac release ZIP on a disposable, logged-in Mac."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import platform
import plistlib
import re
import select
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import unicodedata
import zipfile

# The audit also runs under python -I, which omits the script directory.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import signing

NAME = "Realtime Desktop.app"
SMOKE = b"Native preview, silent AudioWorklet, authenticated stop and graceful shutdown passed"
RESTART = b"Workspace suspension and explicit preview restart passed"
STREAMED = b"Streamed preview, ordered receipts, interruption and clean restart passed"
ACCESS_HINT = ("The test launcher cannot use the desktop. Check its access separately "
               "from the permission shown by the app in Check setup.")
APP_HINT = ("Check this build in System Settings → Privacy & Security → Device Control and Data Access "
            "(Accessibility on older systems). Open this copy from Finder and verify Check setup. "
            "A different copy or signature can have a different permission.")
HINTS = {
    "arguments": "Run acceptance.py --help for the supported options.",
    "platform": "Run on a logged-in macOS 13 or newer test host.",
    "archive": "Use the original trusted ZIP from build.sh or release.sh and confirm its SHA-256.",
    "extract": "Verify free space and the ZIP. Extract the original archive with ditto.",
    "bundle": "Rebuild the app with build.sh. Check the bundle ID, versions, icon and microphone description.",
    "signature": "Sign the launcher and its embedded executables. Keep the signed app intact when archiving.",
    "entitlements": "Sign the AppKit launcher with the audio-input entitlement from Entitlements.plist.",
    "notarization": "Use the final Developer ID release ZIP after notarization and stapling.",
    "architecture": "Build the Mac app and helper for the architecture of the test process.",
    "deployment": "Rebuild all executables for macOS 13.0 and set LSMinimumSystemVersion to 13.0.",
    "launch_bridge": "Check that the signed Launch Services bridge can start and close this app in a logged-in session.",
    "recognition": "Rebuild in a fresh CARGO_TARGET_DIR with the expected RT_LOCAL_ASR and CPU audit.",
    "notices": "Rebuild the dependency inventory and include every listed notice with the app.",
    "smoke": "Use an unlocked graphical session. Check the bundled helper, WebKit and AudioWorklet support.",
    "restart": "Rebuild the launcher and helper together. Verify that preview can restart after suspension.",
    "streamed_preview": "Verify streaming, Calculator preview receipts, Stop and clean restart in the bundled WebKit panel.",
    "launch_services": "Check that macOS can open the extracted app in an unlocked test session and finish both preview checks.",
    "host": ACCESS_HINT,
    "app_access": APP_HINT,
    "calculator": "Use the basic Calculator layout on the test desktop. Check Accessibility and retry.",
    "cleanup": "Remove the temporary test copy after closing any remaining test processes.",
}


class Failure(Exception):
    pass


def require(condition):
    if not condition:
        raise Failure()


class Options(argparse.ArgumentParser):
    def error(self, message):
        # argparse normally echoes the invalid input. Keep the JSON path private.
        raise Failure()


def arguments(argv):
    # Require the complete live opt-in. A prefix such as --l must never
    # cause the test helper to launch or focus an application.
    parser = Options(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path, help="Trusted ZIP produced by build.sh or release.sh")
    parser.add_argument("--sha256", help="Expected digest obtained separately from the trusted builder")
    parser.add_argument("--expect-local-asr", action="store_true", help="Require the local Whisper build")
    parser.add_argument("--allow-legacy-smoke", action="store_true",
                        help="Also accept older two-marker archives without the streamed WebKit check")
    parser.add_argument("--require-notarized", action="store_true",
                        help="Require Developer ID, stapling and Gatekeeper checks")
    parser.add_argument("--require-host", action="store_true",
                        help="Treat unavailable Accessibility as a test failure")
    parser.add_argument("--live-calculator", action="store_true",
                        help="Require host access, then open or focus Calculator and inspect buttons")
    return parser.parse_args(argv)


def inspect_archive(archive, expected):
    digest = hashlib.sha256()
    with archive.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    if expected is not None:
        require(expected.lower() == digest.hexdigest())
    with zipfile.ZipFile(archive) as package:
        seen = set()
        entries = package.infolist()
        require(0 < len(entries) <= 50000)
        require(sum(item.file_size for item in entries) <= 1024 ** 3)
        for item in entries:
            name = item.filename.rstrip("/")
            parts = name.split("/")
            require(item.orig_filename == item.filename and not item.flag_bits & 1)
            require(parts[0] in (NAME, "__MACOSX") and "\\" not in name and ":" not in name)
            require(all(p not in ("", ".", "..") for p in parts))
            require(stat.S_IFMT(item.external_attr >> 16) in (0, stat.S_IFREG, stat.S_IFDIR))
            key = unicodedata.normalize("NFD", name).casefold()
            require(key not in seen)
            seen.add(key)
        require(f"{NAME}/Contents/Info.plist" in package.namelist())
    return digest.hexdigest()


def inventory(resources, local):
    rows = json.loads((resources / "third-party.json").read_bytes())
    require(isinstance(rows, list) and rows)
    names = set()
    files = missing = 0
    for row in rows:
        name = row["crate"]
        require(re.fullmatch(r"[a-zA-Z0-9_+.-]+", name) and name not in (".", ".."))
        require(name not in names and isinstance(row["files"], list))
        names.add(name)
        if not row["files"]:
            missing += 1
        for file in row["files"]:
            rel = Path(file)
            require(rel.parts[:2] == ("notices", name) and ".." not in rel.parts)
            require((resources / rel).is_file())
            files += 1
    require(files and any(name.startswith("whisper-rs-sys-") for name in names) == local)
    return {"dependencies": len(names), "files": files, "without_notice_files": missing}


def run(command, work, timeout=15, capture=None):
    # Never inherit provider configuration, proxy credentials or DYLD overrides.
    # Inspect build metadata, entitlements, smoke markers and host denial in memory.
    # Calculator output is discarded at the OS boundary.
    env = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(work), "TMPDIR": str(work)}
    capture_output = capture in ("smoke", "entitlements", "deployment", "owners")
    with subprocess.Popen(command, cwd=work, env=env, stdin=subprocess.DEVNULL,
                          stdout=subprocess.PIPE if capture_output else subprocess.DEVNULL,
                          stderr=subprocess.PIPE if capture == "host" else subprocess.DEVNULL,
                          start_new_session=True) as process:
        try:
            data, error = process.communicate(timeout=timeout)
        except BaseException:
            # Kill only the new process group. A hung smoke test must not leave
            # a controller or helper running on a shared test host.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise
        return process.returncode, error if capture == "host" else data


def check(command, work, **kwargs):
    status, output = run(command, work, **kwargs)
    require(status == 0)
    return output


def check_deployment(executable, minimum, work):
    # A newer test Mac may launch a binary that Launch Services rejects on
    # the supported minimum OS. Check the extracted Mach-O, not its SDK.
    raw = check(["/usr/bin/vtool", "-show-build", executable], work, capture="deployment")
    fields = [line.split() for line in raw.lower().splitlines()]
    require([f for f in fields if f and f[0] in (b"cmd", b"platform", b"minos")] == [
        [b"cmd", b"lc_build_version"], [b"platform", b"macos"], [b"minos", minimum.encode("ascii")]
    ])


def executable_path(pid):
    # Ask the kernel for the actual executable, never argv or a bundle ID.
    import ctypes
    path = ctypes.create_string_buffer(4096)
    if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pidpath(pid, path, len(path)) > 0:
        return Path(os.fsdecode(path.value))
    return None


def stop_extracted(app, work):
    # Launch Services starts the app outside open's process group. Search
    # only for users of these files in this unique private extraction.
    binaries = [app / "Contents/MacOS/RealtimeDesktop", app / "Contents/Helpers/realtime-desktop"]
    bridge = app / "Contents/Helpers/LaunchBridge"
    if bridge.is_file():
        binaries.append(bridge)
    status, data = run(["/usr/sbin/lsof", "-nP", "-t", "--", *binaries],
                       work, timeout=4, capture="owners")
    require(status in (0, 1))  # lsof exits 1 when neither file is in use.
    for line in set(data.splitlines()):
        require(re.fullmatch(rb"[1-9][0-9]{0,8}", line))
        pid = int(line)
        if pid <= 1 or pid == os.getpid():
            continue
        expected = executable_path(pid)
        if expected not in binaries:
            continue
        try:
            with closing(select.kqueue()) as queue:
                queue.control([select.kevent(pid, filter=select.KQ_FILTER_PROC,
                                             flags=select.KQ_EV_ADD, fflags=select.KQ_NOTE_EXIT)], 0, 0)
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    if executable_path(pid) != expected:
                        break
                    os.kill(pid, sig)
                    if queue.control(None, 1, 2):
                        break
                else:
                    raise Failure()
        except ProcessLookupError:
            pass


def launch_services_output(app, work, flag):
    # open requires existing files. Keep each fresh descriptor open so a
    # replaced file or the earlier direct launch cannot supply a marker.
    with tempfile.NamedTemporaryFile(dir=work) as out, tempfile.NamedTemporaryFile(dir=work) as err:
        try:
            check(["/usr/bin/open", "-n", "-W", "--stdout", out.name, "--stderr", err.name,
                   app, "--args", flag], work, timeout=45 if flag == "--smoke-test" else 12)
            for stream in (out, err):
                require(os.path.samefile(stream.fileno(), stream.name))
            out.seek(0)
            output = out.read(65537)
            require(len(output) <= 65536)
            return output
        except BaseException:
            stop_extracted(app, work)
            raise


def app_access(app, work, build):
    # /usr/bin/open can return zero when the app itself reported denial.
    # Check the exact bundle's output, including its build number. Never
    # infer the app's privileges from the shell's --check-host process.
    output = launch_services_output(app, work, "--check-access")
    observed = re.fullmatch(rb"Build ([0-9]+) \| Accessibility (allowed|needed) \| Helper (passed|unavailable)\n", output)
    require(observed and observed[1] == build.encode("ascii"))
    return {"application": observed[2].decode(), "helper": observed[3].decode()}


def audit(app, work, options, report, stage):
    contents = app / "Contents"
    helper = contents / "Helpers/realtime-desktop"
    launcher = contents / "MacOS/RealtimeDesktop"
    bridge = contents / "Helpers/LaunchBridge"
    resources = contents / "Resources"
    stage("bundle")
    require(app.is_dir() and not app.is_symlink() and not any(p.is_symlink() for p in app.rglob("*")))
    require(helper.is_file() and launcher.is_file() and (resources / "Realtime.icns").stat().st_size)
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    require(info["CFBundleIdentifier"] == "com.cdreetz.RealtimeDesktop")
    require(info["CFBundleExecutable"] == launcher.name and info["CFBundlePackageType"] == "APPL")
    require(info["NSMicrophoneUsageDescription"].strip())
    require(re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", info["CFBundleShortVersionString"]))
    require(re.fullmatch(r"[0-9]{1,12}", info["CFBundleVersion"]))
    report.update(version=info["CFBundleShortVersionString"], build=info["CFBundleVersion"])
    modern = "RTLaunchBridge" in info
    require(signing.valid_panel_marker(info))
    if modern:
        require(info["RTLaunchBridge"] is True and bridge.is_file() and os.access(bridge, os.X_OK))
    else:
        require(int(report["build"]) < 32 and not bridge.exists())
    executables = [launcher, helper] + ([bridge] if modern else [])

    stage("signature")
    verify = ["/usr/bin/codesign", "--verify", "--strict"]
    check([*verify, helper], work)
    check([*verify, "--deep", app], work)
    if modern:
        require(signing.verify(app))
    stage("entitlements")
    # The launcher owns WKWebView capture. Inspect its actual signature, since
    # a valid signature and a usage description can both exist without audio.
    raw = check(["/usr/bin/codesign", "--display", "--entitlements", "-", "--xml", launcher],
                work, capture="entitlements")
    require(raw)
    signed = plistlib.loads(raw)
    require(isinstance(signed, dict) and signed.get("com.apple.security.device.audio-input") is True)
    if options.require_notarized:
        stage("notarization")
        require(modern and signing.verify(app, release=True))
        check(["/usr/bin/xcrun", "stapler", "validate", app], work, timeout=60)
        check(["/usr/sbin/spctl", "--assess", "--type", "execute", app], work, timeout=60)

    stage("architecture")
    arch = platform.machine()
    require(arch in ("arm64", "x86_64"))
    for item in executables:
        check(["/usr/bin/lipo", item, "-verify_arch", arch], work)
    report["architecture"] = arch

    stage("deployment")
    minimum = info.get("LSMinimumSystemVersion")
    require(minimum == "13.0")
    for item in executables:
        check_deployment(item, minimum, work)
    report["minimum_macos"] = minimum

    if modern:
        stage("launch_bridge")
        try:
            check([bridge, "--probe", app], work, timeout=15)
        finally:
            stop_extracted(app, work)

    stage("recognition")
    local = info.get("RTLocalASR", False)
    require(isinstance(local, bool) and (local or not options.expect_local_asr))
    require(info.get("RTWhisperBaselineVerified", False) is local)
    report["local_asr"] = local

    stage("notices")
    report["inventory"] = inventory(resources, local)

    stage("smoke")
    output = check([launcher, "--smoke-test"], work, capture="smoke", timeout=45)
    markers = output.splitlines()
    require(SMOKE in markers)
    stage("restart")
    require(RESTART in markers)
    stage("streamed_preview")
    if not modern and options.allow_legacy_smoke and markers == [SMOKE, RESTART]:
        report["checks"]["streamed_preview"] = "legacy_not_exercised"
    else:
        require(markers == [SMOKE, RESTART, STREAMED])

    stage("launch_services")
    require(launch_services_output(app, work, "--smoke-test").splitlines() == markers)

    stage("app_access")
    access = report["launch_services_access"] = app_access(app, work, report["build"])
    needs_control = options.require_host or options.live_calculator
    if access != {"application": "allowed", "helper": "passed"}:
        require(not needs_control)
        report["checks"]["app_access"] = "unavailable"
        report["hint"] = APP_HINT
    stage("host")
    result, reason = run([helper, "--check-host"], work, capture="host")
    denied = result == 1 and b"Accessibility denied." in reason
    if denied and not (options.require_host or options.live_calculator):
        report["checks"]["host"] = "unavailable"
        report.setdefault("hint", ACCESS_HINT)
    else:
        require(result == 0)
    if options.live_calculator:
        stage("calculator")
        check([helper, "--check-calculator"], work, timeout=30)


def main(argv):
    checks = {"notarization": "not_requested", "calculator": "not_requested"}
    report = {"checks": checks, "status": "failed"}
    current = "arguments"

    def stage(name):
        nonlocal current
        if checks.get(current) == "running":
            checks[current] = "passed"
        current = name
        checks[name] = "running"

    try:
        options = arguments(argv)
        if options.live_calculator:
            checks["calculator"] = "blocked"
        if options.require_notarized:
            checks["notarization"] = "blocked"
        stage("platform")
        require(sys.platform == "darwin" and int(platform.mac_ver()[0].split(".")[0]) >= 13)
        stage("archive")
        require(options.archive.is_file() and options.archive.stat().st_size <= 1024 ** 3)
        with tempfile.TemporaryDirectory(prefix="realtime-acceptance-") as tmp:
            work = Path(tmp).resolve()
            # Hash, validate and extract the same private copy even if a build
            # process replaces the original ZIP while acceptance is running.
            archive = work / "package.zip"
            shutil.copyfile(options.archive, archive)
            report["sha256"] = inspect_archive(archive, options.sha256)
            stage("extract")
            stage_dir = work / "extracted"
            stage_dir.mkdir()
            check(["/usr/bin/ditto", "-x", "-k", archive, stage_dir], work, timeout=60)
            audit(stage_dir / NAME, work, options, report, stage)
            stage("cleanup")
        checks[current] = "passed"
        report["status"] = "calculator_passed" if options.live_calculator else "preview_passed"
        code = 0
    except (Exception, KeyboardInterrupt):
        # Never serialize child output, the archive path, raw exceptions or
        # ambient system details. Each stage maps to a fixed recovery action.
        checks[current] = "failed"
        report.update(failed_check=current, hint=HINTS[current])
        code = 1
    print(json.dumps(report, sort_keys=True))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
