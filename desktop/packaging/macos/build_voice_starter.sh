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

if len(sys.argv) != 2 or not re.fullmatch("[1-9][0-9]{0,11}", sys.argv[1]):
    sys.exit("Usage: bash packaging/macos/build_voice_starter.sh BUILD_NUMBER")
if sys.platform != "darwin" or platform.machine() not in ("arm64", "x86_64"):
    sys.exit("Run this on the destination Mac.")
number = sys.argv[1]
dist = root / "dist"
destination = dist / "Start Realtime Voice.app"
if os.path.lexists(destination):
    sys.exit("Move the previous starter aside before publishing another.")
try:
    starter.verify_copy(number)
    if not starter.voice.verified_archive():
        sys.exit("Missing or changed GPU archive.")
except Exception:
    sys.exit("Pin and select the verified Mac app and ZIP in dist first.")

identity = "com.cdreetz.RealtimeVoiceStarter"
target = platform.machine() + "-apple-macosx13.0"

def compile_app(source, output, *flags):
    subprocess.run(["/usr/bin/xcrun", "swiftc", "-swift-version", "5", "-O",
                    "-target", target, *flags, src / source, "-o", output], check=True)

with tempfile.TemporaryDirectory(dir=dist, prefix=".starter-build-") as tmp:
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
    )))
    compile_app("RecoverVoice.swift", review)
    compile_app("VoiceStarter.swift", binary, "-parse-as-library")
    for path, name in [(review, identity + ".recovery"), (app, identity)]:
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", "--identifier",
                        name, "--options", "runtime", "--timestamp=none", path], check=True)
    subprocess.run(["/usr/bin/codesign", "--verify", "--deep", "--strict", app], check=True)
    starter.release._publish(app, destination)
print(destination)
PY
