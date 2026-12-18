"""Replace a complete Mac build together with its optional release checksum."""
from pathlib import Path
import shutil
import sys
import tempfile

APP = "Realtime Desktop.app"
ZIP = "RealtimeDesktop-macOS.zip"
CHECKSUM = ZIP + ".sha256"


def publish(stage, output):
    if not (stage / APP).is_dir() or not (stage / ZIP).is_file():
        raise ValueError("Incomplete Mac build")
    # Both directories are on the same filesystem. Keep backups outside the
    # caller's scratch directory so a failed rollback cannot erase a release.
    backup = Path(tempfile.mkdtemp(prefix=".mac-previous.", dir=output))
    installed = []
    try:
        for name in (CHECKSUM, ZIP, APP):
            old = output / name
            if old.exists() or old.is_symlink():
                old.replace(backup / name)
        for name in (APP, ZIP, CHECKSUM):
            new = stage / name
            if name != CHECKSUM or new.exists():
                new.replace(output / name)
                installed.append(name)
    except BaseException:
        for name in reversed(installed):
            (output / name).replace(stage / name)
        for old in list(backup.iterdir()):
            old.replace(output / old.name)
        backup.rmdir()
        raise
    shutil.rmtree(backup)


if __name__ == "__main__":
    publish(Path(sys.argv[1]), Path(sys.argv[2]))
