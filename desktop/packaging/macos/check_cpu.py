"""Reject a native-tuned Whisper helper before packaging it."""
from pathlib import Path
import re
import sys

caches = list(Path(sys.argv[1]).glob("whisper-rs-sys-*/out/**/CMakeCache.txt"))
if not caches:
    raise SystemExit("Missing Whisper build metadata")
for cache in caches:
    if not re.search(r"^GGML_NATIVE:[^=]+=OFF$", cache.read_text(), re.M):
        raise SystemExit("Unverified Whisper CPU baseline. Use a fresh CARGO_TARGET_DIR.")
    commands = (cache.parent / "compile_commands.json").read_text()
    if re.search(r"-m(?:arch=native|cpu=native|avx512|amx-|avxvnni)", commands):
        raise SystemExit("Unsupported CPU flags in " + str(cache.parent))
