"""Check the two sealed code identities without running either executable."""
import argparse
from pathlib import Path
import re
import subprocess
import sys


APP_ID = "com.cdreetz.RealtimeDesktop"
HELPER_ID = APP_ID + ".helper"
DEVELOPER_ID = (
    "anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] exists "
    "and certificate leaf[field.1.2.840.113635.100.6.1.13] exists"
)


def _codesign(*args):
    return subprocess.run(
        ["/usr/bin/codesign", *args], check=True, timeout=60,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LC_ALL": "C"},
    ).stdout


def _team(item):
    output = _codesign("--display", "--verbose=4", item)
    fields = re.findall(rb"^TeamIdentifier=(.*)$", output, re.M)
    if len(fields) != 1 or not re.fullmatch(rb"[A-Z0-9]{10}", fields[0]):
        return None
    return fields[0].decode("ascii")


def verify(app: Path, *, release=False) -> bool:
    """Check immutable IDs. Distribution also requires one Developer ID team."""
    helper = app / "Contents/Helpers/realtime-desktop"
    try:
        if release:
            team = _team(app)
            if not team or _team(helper) != team:
                return False
        for item, identifier in ((app, APP_ID), (helper, HELPER_ID)):
            # A leading '=' makes -R an inline requirement. Bind the team to
            # both certificates as well as checking both CodeDirectory values.
            requirement = f'=identifier "{identifier}"'
            if release:
                requirement += f' and {DEVELOPER_ID} and certificate leaf[subject.OU] = "{team}"'
            _codesign("--verify", "--strict", "-R", requirement, item)
    except (OSError, subprocess.SubprocessError):
        return False
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    parser.add_argument("--release", action="store_true")
    args = parser.parse_args()
    if not verify(args.app, release=args.release):
        print("Signing identity check failed. Verify both identifiers and, for release, "
              "use one Developer ID Application team.", file=sys.stderr)
        sys.exit(1)
