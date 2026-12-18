"""Compare the completed release archive against the build's staged manifest."""
import hashlib
import json
from pathlib import Path
import sys
import tarfile


def verify(archive, stage):
    manifest = (stage / "manifest.json").read_bytes()
    expected = json.loads(manifest)["sha256"]
    expected["manifest.json"] = hashlib.sha256(manifest).hexdigest()
    prefix = stage.name + "/"
    seen = set()
    with tarfile.open(archive, "r|gz") as package:
        for entry in package:
            if entry.isdir() and entry.name == stage.name:
                continue
            relative = entry.name[len(prefix):]
            if not entry.name.startswith(prefix) or any(
                    part in ("", ".", "..") for part in relative.split("/")):
                raise ValueError(f"Invalid archive path {entry.name!r}")
            if entry.isdir():
                continue
            if not entry.isfile() or relative not in expected or relative in seen:
                raise ValueError(f"Unexpected archive entry {entry.name!r}")
            if relative == "realtime-desktop" and not (entry.mode & 0o100):
                raise ValueError("The packaged program is missing its execute permission")
            digest = hashlib.sha256()
            with package.extractfile(entry) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != expected[relative]:
                raise ValueError(f"Digest mismatch for {entry.name!r}")
            seen.add(relative)
    missing = (expected.keys() | {"realtime-desktop"}) - seen
    if missing:
        raise ValueError(f"Missing archive entries {sorted(missing)}")
    print(f"Verified {len(seen)} archived files including the staged manifest")


if __name__ == "__main__":
    verify(Path(sys.argv[1]), Path(sys.argv[2]))
