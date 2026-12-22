"""Install the foreground terminal shortcut outside macOS Documents."""
from pathlib import Path
import os
import re
import shutil
import stat
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SUPPORT = Path.home() / "Library/Application Support/Realtime Voice/Lab"
LINK = Path.home() / "Applications/Open Voice Lab.command"


def ensure(folder):
    folder.mkdir(exist_ok=True, mode=0o700)
    info = folder.lstat()
    if (folder.resolve(strict=True) != folder or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.getuid() or info.st_mode & 0o022):
        raise ValueError("Expected a private installation location")


def install():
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
    for folder in ["target", "lab", "packaging", "packaging/macos"]:
        ensure(SUPPORT / folder)
    with tempfile.TemporaryDirectory(dir=SUPPORT) as staging:
        files = ["lab/connect.py", "packaging/macos/connect.py", "packaging/macos/signing.py",
                 "Open Voice Lab.command", "target/voice-lab-id", "target/voice-lab-port",
                 "target/voice-pointer"]
        for filename in files:
            target = Path(staging) / Path(filename).name
            if filename == "target/voice-lab-port" and not (ROOT / filename).exists():
                target.write_text("8123\n")
            else:
                shutil.copyfile(ROOT / filename, target)
            target.chmod(0o700 if filename.endswith((".command","voice-pointer")) else 0o600)
            os.replace(target, SUPPORT / filename)
    if not LINK.exists():
        with LINK.open("xb") as handle:
            handle.write(script)
        LINK.chmod(0o700)
    print(LINK)


if __name__ == "__main__":
    install()
