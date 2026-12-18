"""Provision one existing, empty Prime H200 sandbox from a trusted sm90 archive."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import tarfile
import tempfile


BUNDLE = "realtime-inference-linux-sm90"
UPLOAD = f"/root/.rt-provision/{BUNDLE}.tar.gz"

# Run only on the dedicated root Ubuntu CUDA image. Nothing received from
# the local filesystem is interpolated into the remote command.
ROOT = r"""
set -euo pipefail
umask 077
[[ $EUID == 0 && $HOME == /root ]]
cd -P /root
"""
PATHS = r"""
bundle=realtime-inference-linux-sm90
stage=.rt-provision
fresh() {
    for name in rt rt-start.log rt-start.pid "$bundle"; do
        [[ ! -e $name && ! -L $name ]] || exit 1
    done
}
"""
RESERVE = r"""
fresh
[[ $(uname -sm) == 'Linux x86_64' ]]
for tool in apt-get tar sha256sum nohup nvidia-smi; do command -v "$tool" >/dev/null; done
gpu=$(nvidia-smi --id=0 --query-gpu=name,compute_cap --format=csv,noheader,nounits)
[[ $gpu == *H200* && $gpu == *'9.0' ]]
# Only one caller may ever proceed to upload into this directory.
mkdir -m 700 "$stage"
"""
VERIFY = r"""
fresh
[[ -d $stage && ! -L $stage && -O $stage && $(stat -c %a "$stage") == 700 ]]
file=$stage/$bundle.tar.gz
[[ -f $file && ! -L $file && -O $file ]]
# Pin the inode across verification and extraction. Never use a digest
# embedded in the package as the source of trust.
exec 7<"$file"
archive=/proc/$$/fd/7
[[ $(sha256sum < "$archive") == "$1  -" ]]
mkdir -m 700 "$bundle"
tar --no-same-owner --no-same-permissions --strip-components=1 -xzf "$archive" -C "$bundle"
exec 7<&-
(cd "$bundle" && sha256sum --strict --quiet -c SHA256SUMS)
# Reserve the same runtime that bootstrap and connect.py use, before apt.
mkdir -m 700 rt
"""
LAUNCH_TEMPLATE = r"""
set -C
exec 8>rt-start.log 9>rt-start.pid
cd "$bundle"
nohup env -i HOME=/root LANG=C.UTF-8 DEBIAN_FRONTEND=noninteractive \
    PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    /bin/bash -ec '
        apt-get update -qq
        apt-get install -y --no-install-recommends ca-certificates curl python3.10 python3.10-venv diffutils util-linux libgomp1
        touch /root/.rt-provision/bootstrap
        exec {bootstrap}
    ' </dev/null >&8 2>&1 8>&- 9>&- &
printf '%s\n' "$!" >&9
"""
LAUNCH = LAUNCH_TEMPLATE.format(bootstrap="packaging/prime/bootstrap.sh")
VISION_LAUNCH = LAUNCH_TEMPLATE.format(bootstrap="env RT_PRIVATE_VISION=1 packaging/prime/bootstrap.sh")
STATUS = r"""
state=absent
if [[ -d $stage && ! -L $stage ]]; then
    state=incomplete
    if [[ -f rt-start.pid && ! -L rt-start.pid ]]; then
        state=stopped
        if read -r -n 12 pid <rt-start.pid && [[ $pid =~ ^[1-9][0-9]{0,9}$ &&
              /proc/$pid/cwd -ef $bundle ]]; then
            state=installing
            if [[ -f $stage/bootstrap ]]; then state=started; fi
        fi
    fi
fi
printf 'RT_PROVISION_STATUS=%s\n' "$state"
"""
STATES = {
    "absent": "No deployment by this helper.",
    "incomplete": "Reserved but launch not confirmed. Check the upload and verification.",
    "stopped": "Deployment stopped. Inspect /root/rt-start.log privately on the sandbox.",
    "installing": "Installing Linux prerequisites.",
    "started": "Bootstrap or service running. Verify readiness with connect.py SANDBOX_ID --check-only.",
}


class Failure(Exception):
    pass


class Options(argparse.ArgumentParser):
    def error(self, message):
        raise Failure("Use provision.py SANDBOX_ID (--archive FILE --sha256 TRUSTED_SHA256 [--private-vision] | --status).")


def supports_private_vision(archive, member):
    # Compatibility check for the pinned bootstrap format. The independent
    # archive digest, not the contents of this script, establishes trust.
    if not member.isfile() or not 0 < member.size <= 128 * 1024:
        return False
    with archive.extractfile(member) as script:
        for line in script.read().splitlines():
            args = line.partition(b"#")[0].split()
            if (args and args[0] == b'"${clean[@]}"'
                    and b'"RT_PRIVATE_VISION=${RT_PRIVATE_VISION-0}"' in args):
                return True
    return False


def snapshot(source, output, expected, *, private_vision=False):
    digest = hashlib.sha256()
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as src, output.open("xb") as dst:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise Failure("Use a regular, non-symlink archive.")
        while block := src.read(1024 * 1024):
            digest.update(block)
            dst.write(block)
    if digest.hexdigest() != expected:
        raise Failure("Archive SHA-256 mismatch. Nothing uploaded.")
    # The package contains regular files and directories under one root.
    # Reject traversal, aliased names and links before contacting Prime.
    names = set()
    with tarfile.open(output, "r|gz") as archive:
        for member in archive:
            parts = member.name.split("/")
            if (parts[0] != BUNDLE or any(p in ("", ".", "..") for p in parts)
                    or member.name in names or not (member.isfile() or member.isdir())):
                raise Failure("Unexpected archive path or member type.")
            names.add(member.name)
            if (private_vision and member.name == f"{BUNDLE}/packaging/prime/bootstrap.sh"
                    and not supports_private_vision(archive, member)):
                raise Failure("This archive lacks private vision support. Use a trusted vision-capable "
                              "sm90 archive and its SHA-256. Nothing uploaded.")
    for name in ("SHA256SUMS", "bin/rt-gateway", "bin/llama-server", "packaging/prime/bootstrap.sh"):
        if f"{BUNDLE}/{name}" not in names:
            raise Failure("Incomplete sm90 archive.")


def prime(args, failure, timeout=60):
    # Retain CLI authentication locally. Never forward model configuration.
    allowed = ("HOME", "PATH", "TMPDIR", "USER", "LANG", "LC_ALL", "XDG_CONFIG_HOME",
               "PRIME_API_KEY", "PRIME_TEAM_ID", "SSL_CERT_FILE")
    result = subprocess.run(["prime", "--plain", "sandbox", *args],
                            env={k: os.environ[k] for k in allowed if k in os.environ},
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, timeout=timeout)
    if result.returncode:
        raise Failure(failure)
    return result.stdout


def main(argv):
    try:
        parser = Options(description=__doc__, allow_abbrev=False)
        parser.add_argument("sandbox")
        parser.add_argument("--archive")
        parser.add_argument("--sha256", help="SHA-256 supplied independently by the trusted builder")
        parser.add_argument("--private-vision", action="store_true",
                            help="add the private screenshot model when provisioning a fresh server")
        parser.add_argument("--status", action="store_true", help="read deployment stage only")
        args = parser.parse_args(argv)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", args.sandbox):
            raise Failure("Invalid Prime sandbox ID.")
        run = ["run", args.sandbox, "--", "bash", "-c"]
        if args.status:
            if args.archive is not None or args.sha256 is not None or args.private_vision:
                parser.error("")
            output = prime([*run, ROOT + PATHS + STATUS], "Cannot check deployment status.")
            stages = re.findall(rb"(?m)^RT_PROVISION_STATUS=([a-z]+)\r?$", output)
            if len(stages) != 1 or stages[0].decode() not in STATES:
                raise Failure("Cannot verify deployment status.")
            print(STATES[stages[0].decode()])
            return 0
        if not args.archive or not re.fullmatch(r"[0-9A-Fa-f]{64}", args.sha256 or ""):
            parser.error("")
        expected = args.sha256.lower()
        with tempfile.TemporaryDirectory() as work:
            copy = Path(work).resolve() / (BUNDLE + ".tar.gz")
            snapshot(args.archive, copy, expected, private_vision=args.private_vision)
            prime([*run, ROOT + PATHS + RESERVE],
                  "Cannot reserve deployment. Check CLI access and use an empty root H200 sandbox.")
            prime(["upload", args.sandbox, str(copy), UPLOAD], "Archive upload failed.", timeout=300)
            launch = VISION_LAUNCH if args.private_vision else LAUNCH
            prime([*run, ROOT + PATHS + VERIFY + launch, "provision", expected],
                  "Remote verification or launch failed. Check --status before retrying.")
        print("Detached launch requested. Use --status to check progress.")
        return 0
    except KeyboardInterrupt:
        return 130
    except Failure as error:
        print(error, file=sys.stderr)
    except Exception:
        # No CLI output, paths, archive contents or raw exceptions.
        print("Deployment error. Check the archive, Prime CLI and --status.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
