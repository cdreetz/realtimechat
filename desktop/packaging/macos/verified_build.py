"""Select a pinned development build offline. Never launch an app or replace one."""
import ctypes
import hashlib
import os
from pathlib import Path
import stat
import sys
import tempfile

import acceptance
import provision
import try_voice as voice


# Trust the independently checked release, never the adjacent .sha256 file.
ARCHIVES = {
    "42": "9b302206839598d7648c5ef1a662dafbde9046d4446357d82fa5423d4b2fb357",
    "43": "323ba6ad0ee34e3304354836258b5342cb056a99bc1356371dd5752406c0c7e2",
    "46": "96cbbe765c529c65ef89b1f9a05273ceca0f1921deea5df4be366502053eaf8c",
    "48": "1a27f2a3e594f2eaf65c7e81274b371f36f52f6373835080e3f8331888b3e06b",
    "49": "a79ced7eb1b5cf1c70766ad8c9f38fdff47b3b848a280107e27e27030fd285f4",
    "50": "eb09f92b0892eefbe967c7315dacf40dd722e0374c4ff409aa5f6f325c3f8e62",
    "51": "682205e945699d41415bdfd61c61ffe214f5aa80e846c3f3de06874c52fc929b",
    "52": "23a75b59968b340d9540b971999e04cfbdcbb9866775ee477f2750cecedf8b50",
    "53": "84296cf1c89434d84421284f8ce7fd8d195946f314b7d079a9330ef5b6c6d51d",
}
ROLLBACK = {
    "Info.plist": "fda891df04a2c1f6202e046655bfb146d99d4803da216eb0cd8a212c07403c7f",
    "MacOS/RealtimeDesktop": "93661177f24ac800d76d05fb86558822be834db6f3b3e9109e48c516ed7ec52b",
    "Helpers/realtime-desktop": "f3cf9b95e13a558b1d36f7c7405307fea569f14989eda9b317fd5448d6e3052f",
}


def _check(ok, message="Cannot verify the numbered Mac build."):
    if not ok:
        raise provision.Failure(message)


def _directory(path):
    info = path.lstat()
    _check(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid() and not info.st_mode & 0o022)


def _read(path, *, copy=None):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as src:
        info = os.fstat(fd)
        _check(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
               and not info.st_mode & 0o022 and info.st_nlink == 1 and info.st_size <= 256 << 20)
        digest = hashlib.sha256()
        remaining = info.st_size
        while remaining:
            block = src.read(min(remaining, 262144))
            _check(block)
            remaining -= len(block)
            if copy is not None:
                copy.write(block)
            else:
                digest.update(block)
        now = path.lstat()
        _check(os.path.samestat(info, now) and info.st_ctime_ns == now.st_ctime_ns)
        return digest.hexdigest()


def _verify(folder, build):
    _directory(folder)
    bundle = folder / acceptance.NAME
    _directory(bundle)
    contents = bundle / "Contents"
    _directory(contents)
    files = {}
    # Include the signed resources when comparing an existing bundle. Never
    # accept a re-signed replacement with the same build number and IDs.
    def walk(path):
        for child in path.iterdir():
            name = str(child.relative_to(bundle))
            _check(len(files) < 50000)
            if stat.S_ISDIR(child.lstat().st_mode):
                _directory(child)
                files[name] = None
                walk(child)
            else:
                files[name] = _read(child)
    walk(bundle)
    if build == "28":
        _check(all(files.get("Contents/" + name) == digest for name, digest in ROLLBACK.items()),
               "The existing Build 28 does not match the verified rollback copy.")
    else:
        _check(files.get("Contents/Helpers/LaunchBridge"))
    # app_identity includes deep signature and entitlement checks, plus
    # connect.bridge_for's signing identifiers for modern launchers.
    number, _ = voice.app_identity(contents / "MacOS/RealtimeDesktop")
    _check(number == build, "The signed app has a different build number.")
    return files


def _publish(stage, destination):
    # Darwin's ordinary rename can replace an existing empty directory.
    # Fail closed even if another process won the race to create this path.
    rename = ctypes.CDLL(None, use_errno=True).renamex_np
    rename.argtypes = (ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint)
    rename.restype = ctypes.c_int
    rename_excl = 0x00000004
    _check(rename(os.fsencode(stage), os.fsencode(destination), rename_excl) == 0,
           "Could not place the verified app in dist without replacing an existing copy.")


def _stage(build, destination):
    source = voice.DIST / f"RealtimeDesktop-{build}-macOS.zip"
    with tempfile.TemporaryDirectory(prefix=".voice-stage-", dir=voice.DIST) as tmp:
        work = Path(tmp)
        archive = work / "checked.zip"
        with archive.open("xb") as out:
            _read(source, copy=out)
        try:
            acceptance.inspect_archive(archive, ARCHIVES[build])
        except acceptance.Failure:
            raise provision.Failure("The Mac ZIP does not match the verified release.") from None
        stage = work / "app"
        stage.mkdir(mode=0o700)
        acceptance.check(["/usr/bin/ditto", "-x", "-k", archive, stage], work, timeout=60)
        _check(list(stage.iterdir()) == [stage / acceptance.NAME])
        expected = _verify(stage, build)
        if not os.path.lexists(destination):
            _publish(stage, destination)
        _check(_verify(destination, build) == expected,
               "An existing copy differs from the verified release. Nothing was replaced.")


def select(build: str) -> str:
    """Prepare a checked numbered app and change only the voice selection."""
    _check(sys.platform == "darwin", "Run this shortcut on the Mac.")
    allowed = {"28", *ARCHIVES}
    _check(type(build) is str and build in allowed,
           "Choose a verified build number: " + ", ".join(sorted(allowed, key=int)) + ".")
    try:
        _directory(voice.DIST)
        _check(voice.DIST.resolve(strict=True) == voice.DIST)
        with voice.voice_lock():
            before = voice.selection()
            _check(before.digest is None and before.build in allowed,
                   "Only a verified numbered development selection can be switched this way.")
            destination = voice.DIST / f"Mac Build {build}"
            if build == "28":
                _verify(destination, build)
            else:
                _stage(build, destination)
            if before != voice.selection():
                raise provision.Failure("The voice selection changed. Run setup again.")
            if before.build != build:
                voice.save_selection(before, build + "\n")
    except provision.Failure:
        raise
    except Exception:
        raise provision.Failure("Cannot verify or stage that Mac build. Check the files in dist.") from None
    return f"Selected Build {build} for Try Realtime Voice. No app launched. Permissions are unchanged."
