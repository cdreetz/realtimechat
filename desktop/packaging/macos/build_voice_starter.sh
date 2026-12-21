#!/bin/bash
# Build the local Finder shortcut after pinning and selecting a numbered Mac release.
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
exec /usr/bin/python3 -IB - "$@" <<'PY'
import os
from pathlib import Path
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile

root = Path.cwd().resolve()
src = root / "packaging/macos"
sys.path.insert(0, str(src))
import voice_starter as starter

if len(sys.argv) < 2 or sys.argv[2:] not in ([], ["--install"]) or not re.fullmatch("[1-9][0-9]{0,11}", sys.argv[1]):
    sys.exit("Usage: bash packaging/macos/build_voice_starter.sh BUILD_NUMBER [--install]")
if sys.platform != "darwin" or platform.machine() not in ("arm64", "x86_64"):
    sys.exit("Run this on the destination Mac.")
number = sys.argv[1]
dist = root / "dist"
install = len(sys.argv) == 3
def ensure_folder(path):
    path.mkdir(mode=0o700, exist_ok=True)
    starter.release._directory(path)
    if path.resolve(strict=True) != path:
        sys.exit("Refusing to install through a symbolic link.")
    return path

base = ensure_folder(Path.home() / "Applications") if install else dist
destination = base / "Start Realtime Voice.app"
if os.path.lexists(destination):
    sys.exit("Move the previous starter aside before publishing another.")
try:
    starter.verify_copy(number)
    if not starter.voice.verified_archive():
        sys.exit("Missing or changed GPU archive.")
except Exception:
    sys.exit("Pin and select the verified Mac app and ZIP in dist first.")

def verify_payload(path):
    starter.voice.DIST = path
    starter.voice.BUNDLE = path / starter.voice.BUNDLE.name
    starter.verify_copy(number)
    if not starter.voice.verified_archive():
        sys.exit("Missing or changed installed GPU archive.")

if install:
    payload = starter.support_path(number)
    ensure_folder(payload.parent)
    if not os.path.lexists(payload):
        with tempfile.TemporaryDirectory(dir=payload.parent, prefix=".install-") as tmp:
            stage = ensure_folder(Path(tmp) / payload.name)
            for source in (dist / f"RealtimeDesktop-{number}-macOS.zip", starter.voice.BUNDLE):
                with (stage / source.name).open("xb") as out:
                    starter.release._read(source, copy=out)
            (stage / ".voice-build").write_text(number + "\n")
            starter.voice.DIST = stage
            starter.release._stage(number, stage / f"Mac Build {number}")
            verify_payload(stage)
            starter.release._publish(stage, payload)
    ensure_folder(payload)
    verify_payload(payload)

identity = "com.cdreetz.RealtimeVoiceStarter"
target = platform.machine() + "-apple-macosx13.0"

def compile_app(source, output, *flags):
    subprocess.run(["/usr/bin/xcrun", "swiftc", "-swift-version", "5", "-O",
                    "-target", target, *flags, src / source, "-o", output], check=True)

with tempfile.TemporaryDirectory(dir=base, prefix=".starter-build-") as tmp:
    app = Path(tmp) / destination.name
    contents = app / "Contents"
    resources = contents / "Resources"
    binary = contents / "MacOS/StartRealtimeVoice"
    review = contents / "Helpers/RecoverVoice"
    for folder in (resources, binary.parent, review.parent):
        folder.mkdir(parents=True)
    for name in ("voice_starter", "try_voice", "connect", "signing", "setup_access",
                 "provision", "verified_build", "acceptance"):
        shutil.copyfile(src / (name + ".py"), resources / (name + ".py"))
    icon = dist / f"Mac Build {number}/Realtime Desktop.app/Contents/Resources/Realtime.icns"
    shutil.copyfile(icon, resources / icon.name)
    (contents / "Info.plist").write_bytes(plistlib.dumps(dict(
        CFBundleExecutable=binary.name, CFBundleIdentifier=identity,
        CFBundleVersion=number, CFBundleShortVersionString="0.1.0",
        CFBundleDisplayName="Start Realtime Voice", CFBundleName="Start Realtime Voice",
        CFBundlePackageType="APPL", CFBundleIconFile=icon.name,
        LSMinimumSystemVersion="13.0", NSHighResolutionCapable=True,
        LSUIElement=True, LSMultipleInstancesProhibited=True, RTVoiceBuild=number,
        **({"RTDevelopmentDist": str(dist)} if install else {}),
    )))
    compile_app("RecoverVoice.swift", review, "-D", "RT_FINDER_STARTER")
    compile_app("VoiceStarter.swift", binary, "-parse-as-library")
    for path, name in [(review, identity + ".recovery"), (app, identity)]:
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", "--identifier",
                        name, "--options", "runtime", "--timestamp=none", path], check=True)
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", app], check=True)
    starter.release._publish(app, destination)
print(destination)
PY
