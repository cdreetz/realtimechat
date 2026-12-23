"""Stage an independent MLX client. No change to the Prime launcher or TCC helpers."""
from pathlib import Path
import os
import plistlib
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
SUPPORT = Path.home() / "Library/Application Support/Realtime Voice/MLX"
APP = Path.home() / "Applications/Voice Lab MLX.app"
IDENTITY = "com.cdreetz.VoiceLabMLX"


def run(*args):
    subprocess.run(args, check=True)


def install():
    os.umask(0o077)
    for path in (APP.parent, SUPPORT.parent):
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.resolve() != path or path.stat().st_uid != os.getuid() or path.stat().st_mode & 0o022:
            raise ValueError("Expected a user-owned installation path")
    if os.path.lexists(APP) or os.path.lexists(SUPPORT):
        raise SystemExit("MLX installation already present. No app or support files were replaced.")
    with tempfile.TemporaryDirectory(dir=APP.parent) as work, tempfile.TemporaryDirectory(dir=SUPPORT.parent) as stage:
        app = Path(work) / APP.name
        support = Path(stage) / "MLX"
        program = app / "Contents/MacOS/VoiceLabMLX"
        program.parent.mkdir(parents=True)
        run("/usr/bin/xcrun", "--sdk", "macosx", "swiftc", "-D", "VOICE_MLX", "-swift-version", "6",
            "-O", "-parse-as-library", ROOT / "lab/Launcher.swift", ROOT / "lab/InputIndicator.swift",
            "-o", program)
        config = dict(CFBundleName=APP.stem, CFBundleDisplayName=APP.stem, CFBundleIdentifier=IDENTITY,
                      CFBundleExecutable=program.name, CFBundlePackageType="APPL", LSUIElement=True,
                      CFBundleShortVersionString="1.0", CFBundleVersion="1")
        (app / "Contents/Info.plist").write_bytes(plistlib.dumps(config))
        run("/usr/bin/codesign", "--force", "--sign", "-", "--options", "runtime", "--timestamp=none", app)
        run("/usr/bin/codesign", "--verify", "--strict", app)
        for path in ("lab/mlx", "packaging/macos", "python"):
            (support / path).mkdir(parents=True, exist_ok=True)
        for name in ("bin", "lib", "pyvenv.cfg", "models"):
            run("/bin/cp", "-cR", ROOT / "target/voice-mlx" / name, support / "python" / name)
        for path in ("lab/mlx/speech.py", "lab/mlx/client.py", "lab/mlx/check.py", "lab/connect.py",
                     "packaging/macos/connect.py", "packaging/macos/signing.py", "lab/lab.js", "lab/silero.py", "lab/pointer.js",
                     "lab/timing.js", "lab/timing.css"):
            shutil.copy(ROOT / path, support / path)
        html = (ROOT / "lab/index.html").read_text()
        html = html.replace('<html lang="en">','<html lang="en" data-mlx>').replace('Voice lab','Voice lab · MLX')
        html = html.replace("Audio stays on your private Prime sandbox. With an OpenAI model selected, Prime also sends new text and images to OpenAI.",
                            "Audio stays on this Mac. OpenAI receives text, tool results and any shared images.")
        if "Prime sandbox" in html or "data-mlx" not in html:
            raise ValueError("Local page needs updated privacy copy")
        (support / "lab/index.html").write_text(html)
        shutil.copy(ROOT / "target/debug/rt-lab", support / "rt-lab")
        support.rename(SUPPORT)
        app.rename(APP)
    print(APP)


if __name__ == "__main__":
    install()
