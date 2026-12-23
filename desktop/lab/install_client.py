"""Install the Voice Lab menu app and optional shell shortcut outside Documents."""
from pathlib import Path
import argparse
import os
import plistlib
import re
import shutil
import stat
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = Path.home() / "Library/Application Support/Realtime Voice/Lab"
LINK = Path.home() / "Applications/Open Voice Lab.command"
LAUNCHER = LINK.with_suffix(".app")
LAUNCHER_ID = "com.cdreetz.OpenVoiceLab"
HELPER = LINK.parent / "Voice Lab Clicks.app"
IDENTIFIER = "com.cdreetz.VoiceLabClicks"


def ensure(folder):
    folder.mkdir(exist_ok=True, mode=0o700)
    info = folder.lstat()
    if (folder.resolve(strict=True) != folder or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid() or info.st_mode & 0o022):
        raise ValueError("Expected a private installation location")


def install_helper(helper, identifier, binary, usage, *, upgrade=False):
    """Give the click receiver a separate Launch Services identity.

    Never re-sign a working installation when updating the browser client.
    A rebuilt ad-hoc development app can require a new macOS grant.
    """
    if not binary.is_file():
        raise ValueError(f"Build {binary} first.")
    with tempfile.TemporaryDirectory(dir=LINK.parent) as directory:
        staged = Path(directory) / helper.name
        contents = staged / "Contents"
        (contents / "MacOS").mkdir(parents=True)
        program = contents / "MacOS" / identifier.split(".")[-1]
        shutil.copyfile(binary, program)
        program.chmod(0o700)
        plist = dict(CFBundleName=helper.stem, CFBundleDisplayName=helper.stem,
                     CFBundleExecutable=program.name, CFBundleIdentifier=identifier,
                     CFBundlePackageType="APPL", CFBundleInfoDictionaryVersion="6.0",
                     CFBundleShortVersionString="1.0", CFBundleVersion="1", LSUIElement=True,
                     LSMinimumSystemVersion="13.0",
                     NSAccessibilityUsageDescription=usage)
        (contents / "Info.plist").write_bytes(plistlib.dumps(plist))
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", "--options", "runtime",
                        "--timestamp=none", staged], check=True)
        subprocess.run(["/usr/bin/codesign", "--verify", "--strict", staged], check=True)
        if os.path.lexists(helper):
            if helper.is_symlink() or helper.resolve() != helper:
                raise ValueError(f"Unexpected {helper.name} installation location.")
            subprocess.run(["/usr/bin/codesign", "--verify", "--strict", "-R",
                            '=identifier "' + identifier + '"', helper], check=True)
            installed = helper / "Contents/MacOS" / program.name
            if (installed.read_bytes() != program.read_bytes()
                    or (helper / "Contents/Info.plist").read_bytes() != (contents / "Info.plist").read_bytes()):
                if not upgrade:
                    raise ValueError(f"A different {helper.stem} build is installed. Keep the existing grant or move the old app before replacing it.")
                # Only an explicit native upgrade replaces a signed helper.
                # Keep the previous working copy outside Launch Services.
                backups = SUPPORT / "Backups"
                ensure(backups)
                dest = Path(tempfile.mkdtemp(prefix="controls-", dir=backups))
                subprocess.run(["/usr/bin/ditto", "-c", "-k", "--keepParent", helper,
                                dest / (helper.name + ".zip")], check=True)
                previous = helper.rename(Path(directory) / "previous.app")
                try:
                    staged.rename(helper)
                except OSError:
                    previous.rename(helper)
                    raise
                print("Previous helper backed up in", dest)
        else:
            staged.rename(helper)
    print(helper)


def install_clicks():
    install_helper(HELPER, IDENTIFIER, ROOT / "target/voice-pointer",
                   "Post mouse clicks you allow during a Voice Lab screen share.")


def install_controls(*, upgrade=False):
    app = LINK.parent / "Voice Lab Controls.app"
    identifier = "com.cdreetz.VoiceLabControls"
    if not upgrade and os.path.lexists(app):
        # Updating the browser connection must not replace a user's signed
        # copy of Controls, even after the developer has rebuilt it locally.
        if app.resolve() != app or not app.is_dir():
            raise ValueError("Unexpected Voice Lab Controls.app installation location.")
        subprocess.run(["/usr/bin/codesign", "--verify", "--strict", "-R",
                        '=identifier "' + identifier + '"', app], check=True)
        print("Keeping installed", app)
        return
    # Never package an old target/voice-controls after the wire format changes.
    # The test runs without asking for access or sending desktop input.
    sources = [ROOT / "lab" / name for name in ("Controls.swift", "Drawing.swift", "WindowControls.swift")]
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "voice-controls"
        subprocess.run(["/usr/bin/xcrun", "--sdk", "macosx", "swiftc", "-target",
                        f"{os.uname().machine}-apple-macosx13.0", "-swift-version", "6",
                        "-parse-as-library", "-O", *sources, "-o", binary], check=True)
        subprocess.run([binary, "--self-test"], check=True, timeout=15)
        install_helper(app, identifier, binary,
                       "Post input and, when enabled, list and arrange windows on the display shared with Voice Lab.",
                       upgrade=upgrade)


def install_launcher():
    binary = ROOT / "target/voice-launcher"
    sources = [ROOT / "lab/Launcher.swift", ROOT / "lab/InputIndicator.swift"]
    if not binary.is_file() or any(s.stat().st_mtime_ns > binary.stat().st_mtime_ns for s in sources):
        subprocess.run(["/usr/bin/xcrun", "--sdk", "macosx", "swiftc", "-target",
                        f"{os.uname().machine}-apple-macosx13.0", "-swift-version", "6",
                        "-parse-as-library", "-O", *sources, "-o", binary], check=True)
    with tempfile.TemporaryDirectory(dir=LAUNCHER.parent) as directory:
        staged = Path(directory) / LAUNCHER.name
        contents = staged / "Contents"
        (contents / "MacOS").mkdir(parents=True)
        program = contents / "MacOS/OpenVoiceLab"
        shutil.copyfile(binary, program)
        program.chmod(0o700)
        plist = dict(CFBundleName=LAUNCHER.stem, CFBundleDisplayName=LAUNCHER.stem,
                     CFBundleExecutable=program.name, CFBundleIdentifier=LAUNCHER_ID,
                     CFBundlePackageType="APPL", CFBundleInfoDictionaryVersion="6.0",
                     CFBundleShortVersionString="1.0", CFBundleVersion="1", LSUIElement=True,
                     LSMinimumSystemVersion="13.0")
        (contents / "Info.plist").write_bytes(plistlib.dumps(plist))
        subprocess.run(["/usr/bin/codesign", "--force", "--sign", "-", "--options", "runtime",
                        "--timestamp=none", staged], check=True)
        subprocess.run(["/usr/bin/codesign", "--verify", "--strict", staged], check=True)
        if os.path.lexists(LAUNCHER):
            if LAUNCHER.is_symlink() or LAUNCHER.resolve() != LAUNCHER:
                raise ValueError("Unexpected Voice Lab launcher location.")
            subprocess.run(["/usr/bin/codesign", "--verify", "--strict", "-R",
                            '=identifier "' + LAUNCHER_ID + '"', LAUNCHER], check=True)
            existing = LAUNCHER / "Contents/MacOS/OpenVoiceLab"
            if (existing.read_bytes() == program.read_bytes()
                    and (LAUNCHER / "Contents/Info.plist").read_bytes() == (contents / "Info.plist").read_bytes()):
                return
            previous = LAUNCHER.rename(Path(directory) / "previous.app")
            try:
                staged.rename(LAUNCHER)
            except OSError:
                previous.rename(LAUNCHER)
                raise
        else:
            staged.rename(LAUNCHER)


def install(*, upgrade_controls=False):
    os.umask(0o077)
    sandbox = (ROOT / "target/voice-lab-id").read_text().strip()
    if not re.fullmatch("[a-z0-9]{24}", sandbox):
        raise ValueError("Invalid lab sandbox")
    script = b'''#!/bin/bash
set -eu
cd "$HOME/Library/Application Support/Realtime Voice/Lab"
exec "./Open Voice Lab.command"
'''
    ensure(LINK.parent)
    if os.path.lexists(LINK) and (LINK.is_symlink() or LINK.read_bytes() != script):
        raise ValueError("Refusing to overwrite a different shortcut")
    ensure(SUPPORT.parent)
    ensure(SUPPORT)
    install_clicks()
    install_controls(upgrade=upgrade_controls)
    for folder in ["target", "lab", "packaging", "packaging/macos"]:
        ensure(SUPPORT / folder)
    with tempfile.TemporaryDirectory(dir=SUPPORT) as staging:
        files = ["lab/connect.py", "packaging/macos/connect.py", "packaging/macos/signing.py",
                 "Open Voice Lab.command", "target/voice-lab-id", "target/voice-lab-port"]
        for filename in files:
            target = Path(staging) / Path(filename).name
            if filename == "target/voice-lab-port" and not (ROOT / filename).exists():
                target.write_text("8123\n")
            else:
                shutil.copyfile(ROOT / filename, target)
            target.chmod(0o700 if filename.endswith(".command") else 0o600)
            os.replace(target, SUPPORT / filename)
    if not LINK.exists():
        with LINK.open("xb") as handle:
            handle.write(script)
        LINK.chmod(0o700)
    install_launcher()
    print(LAUNCHER)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--upgrade-controls", action="store_true",
                        help="Back up and replace a changed Controls helper. macOS may require a new grant.")
    install(upgrade_controls=parser.parse_args().upgrade_controls)
