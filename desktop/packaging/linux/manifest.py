"""Audit the Linux build, collect native and Cargo notices, and hash staged files."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

stage = Path(sys.argv[1])
binary = stage / "realtime-desktop"
local = os.getenv("RT_LOCAL_ASR", "1") == "1"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def output(*cmd):
    return subprocess.check_output(cmd, text=True)


def check_ggml():
    builds = Path(os.environ["CARGO_TARGET_DIR"]) / "release" / "build"
    caches = list(builds.glob("whisper-rs-sys-*/out/**/CMakeCache.txt"))
    if not caches:
        raise SystemExit("Missing whisper.cpp CMake cache. Build with a fresh CARGO_TARGET_DIR.")
    for path in caches:
        cache = path.read_text()
        for key, value in (("GGML_NATIVE", "OFF"), ("GGML_AVX2", "ON"), ("GGML_AVX512", "OFF")):
            if not re.search(rf"^{key}:[^=]+={value}$", cache, re.M):
                raise SystemExit(f"Expected {key}={value} in {path}. Use a fresh CARGO_TARGET_DIR.")
        flags = (path.parent / "compile_commands.json").read_text()
        if "-mavx2" not in flags or re.search(r"-m(?:arch=native|avx512|amx-|avxvnni)", flags):
            raise SystemExit("Unsupported whisper.cpp compiler options. Inspect " + str(path.parent))


def notices():
    args = ["cargo", "metadata", "--locked", "--offline", "--format-version=1",
            "--filter-platform", "x86_64-unknown-linux-gnu"]
    if local:
        args += ["--features", "realtime-desktop/local-asr"]
    metadata = json.loads(output(*args))
    packages = {p["id"]: p for p in metadata["packages"]}
    nodes = {n["id"]: n for n in metadata["resolve"]["nodes"]}
    root = next(p for p in packages.values() if p["name"] == "realtime-desktop")
    pending, seen = [root["id"]], set()
    while pending:
        item = pending.pop()
        if item in seen:
            continue
        seen.add(item)
        for edge in nodes[item]["deps"]:
            if any(entry["kind"] is None for entry in edge["dep_kinds"]):
                pending.append(edge["pkg"])

    rows = []
    for key in sorted(seen):
        pkg = packages[key]
        if not pkg["source"]:
            continue
        name = pkg["name"] + "-" + pkg["version"]
        src = Path(pkg["manifest_path"]).parent
        copied = []
        for path in sorted(src.rglob("*")):
            if not path.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT")):
                continue
            if path.is_symlink() or not path.is_file() or path.suffix in (".rs", ".py", ".sh"):
                continue
            rel = Path("notices") / name / path.relative_to(src)
            (stage / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, stage / rel)
            copied.append(str(rel))
        rows.append({"crate": name, "license": pkg["license"], "repository": pkg["repository"],
                     "files": copied})
    (stage / "third-party.json").write_text(json.dumps(rows, indent=2) + "\n")
    missing = [r["crate"] for r in rows if not r["files"]]
    print("Third-party dependency inventory", len(rows), "without notice files", missing)
    return root["version"]


if local:
    check_ggml()
versions = output("readelf", "--version-info", binary)
symbols = {}
for family, version in re.findall(r"Name: (GLIBC|GLIBCXX|CXXABI|GCC)_([0-9.]+)", versions):
    current = symbols.get(family, "0")
    symbols[family] = max(version, current, key=lambda v: tuple(map(int, v.split("."))))
manifest = {
    "version": notices(),
    "target": "x86_64-unknown-linux-gnu",
    "cpu": "x86-64-v3" if local else "x86-64",
    "features": ["local-asr"] if local else [],
    "rustc": output("rustc", "--version").strip(),
    "cargo_lock_sha256": sha256(Path("Cargo.lock")),
    "shared_libraries": sorted(re.findall(r"Shared library: \[(.*?)\]", output("readelf", "-d", binary))),
    "minimum_symbol_versions": symbols,
    "sha256": {str(p.relative_to(stage)): sha256(p) for p in sorted(stage.rglob("*")) if p.is_file()},
}
(stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
