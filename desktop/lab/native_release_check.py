"""Rehearse the signed Controls upgrade and backup in a disposable directory."""
import argparse
from pathlib import Path
import os
import plistlib
import runpy
import subprocess
import tempfile


NAME = "Voice Lab Controls.app"
IDENTIFIER = "com.cdreetz.VoiceLabControls"
PROGRAM = Path("Contents/MacOS/VoiceLabControls")


def verify(app):
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", "-R",
                    f'=identifier "{IDENTIFIER}"', app], check=True, timeout=10)
    return (app / PROGRAM).read_bytes(), (app / "Contents/Info.plist").read_bytes()


def main(archive):
    # Redirect every application and backup destination before any installation.
    install = runpy.run_path(str(Path(__file__).with_name("install_client.py")))["install_controls"]
    installed = Path.home() / "Applications" / NAME
    old = None
    if archive and os.path.lexists(archive):
        raise FileExistsError(archive)
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory).resolve()
        scratch = root / NAME
        install.__globals__.update(LINK=root / "Test.command", SUPPORT=root)
        if installed.is_dir() and not installed.is_symlink():
            old = verify(installed)
            subprocess.run(["/usr/bin/ditto", installed, scratch], check=True, timeout=10)
            install()
            if verify(scratch) != old:
                raise RuntimeError("Ordinary installation changed the signed helper")
        install(upgrade=True)
        candidate = verify(scratch)
        if plistlib.loads(candidate[1])["CFBundleVersion"] != "2":
            raise RuntimeError("Unexpected candidate version")
        # The actual signed program must pass the offline tests too.
        subprocess.run([scratch / PROGRAM, "--self-test"], check=True, timeout=15)
        install()
        if verify(scratch) != candidate:
            raise RuntimeError("Repeat installation changed the candidate")
        if old is not None and old != candidate:
            backup, = (root / "Backups").glob("controls-*/*.zip")
            restore = root / "restore"
            subprocess.run(["/usr/bin/ditto", "-x", "-k", backup, restore], check=True, timeout=10)
            if verify(restore / NAME) != old:
                raise RuntimeError("Backup does not match the original signed app")
            print("Verified restore of the previous signed build.")
        if old is not None and verify(installed) != old:
            raise RuntimeError("Installed app changed during rehearsal")
        if archive:
            output = root / "candidate.zip"
            subprocess.run(["/usr/bin/ditto", "-c", "-k", "--keepParent", scratch, output],
                           check=True, timeout=10)
            extracted = root / "extracted"
            subprocess.run(["/usr/bin/ditto", "-x", "-k", output, extracted], check=True, timeout=10)
            if verify(extracted / NAME) != candidate:
                raise RuntimeError("Packaged helper differs from tested build")
            with archive.open("xb") as file:
                file.write(output.read_bytes())
            print("Verified candidate archive", archive)
        print("Native release rehearsal passed. No installed apps replaced.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, help="Write a new tested Controls zip")
    main(parser.parse_args().archive)
