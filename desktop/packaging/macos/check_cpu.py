"""Select the helper and verify its Whisper build from one Cargo event stream."""
import json
import os
from pathlib import Path
import shlex
import sys


def check_whisper(build, arch):
    cache = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        key, sep, value = line.partition("=")
        if sep and not line.startswith(("//", "#")):
            cache[key.partition(":")[0]] = value
    expected = {
        "CMAKE_OSX_ARCHITECTURES": arch,
        "BUILD_SHARED_LIBS": "OFF",
        "GGML_NATIVE": "OFF",
        "GGML_ACCELERATE": "ON",
        "GGML_BLAS": "ON",
        "GGML_BLAS_VENDOR": "Apple",
    }
    for key, value in expected.items():
        if cache.get(key) != value:
            raise ValueError(f"Expected {key}={value} in the selected Whisper cache")

    # The Accelerate option alone does not prove find_library succeeded.
    required = {"whisper.cpp": None, "ggml-cpu.c": "-DGGML_USE_ACCELERATE",
                "ggml-blas.cpp": "-DGGML_BLAS_USE_ACCELERATE"}
    found = set()
    commands = json.loads((build / "compile_commands.json").read_bytes())
    if not isinstance(commands, list):
        raise ValueError("Invalid Whisper compile database")
    for item in commands:
        source = Path(item["file"]).name
        args = item["arguments"] if "arguments" in item else shlex.split(item["command"])
        if not isinstance(args, list) or not args or not all(isinstance(a, str) for a in args):
            raise ValueError("Invalid Whisper command")
        for index, arg in enumerate(args):
            if arg == "-arch" and args[index + 1:index + 2] != [arch]:
                raise ValueError("Mismatched Whisper compilation architecture")
            if arg in ("-march=x86-64", "-march=armv8-a", "-mcpu=generic", "-mcpu=apple-m1"):
                continue
            if arg.startswith(("-march=", "-mcpu=", "-mtune=native", "-mavx512", "-mamx-",
                               "-mavxvnni", "-target-cpu", "-target-feature", "@")):
                raise ValueError("Unsupported Whisper CPU flags or opaque response file")
        if source in required:
            if required[source] and required[source] not in args:
                raise ValueError(f"Missing Accelerate support in {source}")
            found.add(source)
    if found != required.keys():
        raise ValueError("Incomplete Whisper compile database")


def select_helper(messages, arch, local):
    helpers, builds = [], []
    finished = False
    for line in messages:
        row = json.loads(line)
        reason = row["reason"]
        if reason == "compiler-artifact":
            target = row["target"]
            if target["name"] == "realtime-desktop" and target["kind"] == ["bin"]:
                if ("local-asr" in row["features"]) != local:
                    raise ValueError("Unexpected helper speech features")
                helpers.append(Path(row["executable"]))
        elif reason == "build-script-executed":
            # The package ID format varies by Cargo version. OUT_DIR identifies
            # the exact build-script instance, including when reused from cache.
            out = Path(row["out_dir"])
            if out.parent.name.startswith("whisper-rs-sys-"):
                builds.append(out / "build")
        elif reason == "build-finished":
            finished = row["success"] is True

    if not finished or len(helpers) != 1 or len(builds) != int(local):
        raise ValueError("Missing or ambiguous Cargo artifacts")
    helper = helpers[0]
    if not helper.is_absolute() or not helper.is_file() or not os.access(helper, os.X_OK):
        raise ValueError("Missing Cargo helper executable")
    if local:
        check_whisper(builds[0], arch)
    return helper


if __name__ == "__main__":
    try:
        with Path(sys.argv[1]).open() as events:
            print(select_helper(events, sys.argv[2], sys.argv[3] == "1"))
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise SystemExit(f"Mac helper audit failed. {error}. Use a fresh CARGO_TARGET_DIR.")
