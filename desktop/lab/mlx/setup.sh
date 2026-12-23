#!/bin/bash
# Run once from an Apple Silicon Mac. The optional install is a separate step.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo "Requires Apple Silicon" >&2; exit 1; }
export VIRTUAL_ENV="$PWD/target/voice-mlx"
if [[ ! -x "$VIRTUAL_ENV/bin/python" ]]; then
    uv venv --python 3.12 "$VIRTUAL_ENV"
fi
export PATH="$VIRTUAL_ENV/bin:$PATH"
uv pip install 'mlx==0.33.0' 'mlx-whisper==0.4.3' 'mlx-audio==0.6.13' 'misaki[en]==0.9.4' \
    'spacy==3.8.21' 'silero-vad==6.3' 'torch==2.8.0' 'torchaudio==2.8.0' 'onnxruntime==1.32.0' \
    'soundfile==0.14.0' 'scipy==1.18.1' 'numpy==2.5.5' 'websockets==17.4' 'huggingface-hub==2.8.0'
wheel=en_core_web_sm-3.8.0-py3-none-any.whl
if ! python -I -c 'import importlib.metadata as m; assert m.version("en-core-web-sm") == "3.8.0"' 2>/dev/null; then
    curl -fsSL --retry 2 -o "$VIRTUAL_ENV/$wheel" "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/$wheel"
    echo "1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85  $VIRTUAL_ENV/$wheel" | shasum -a 256 -c -
    uv pip install "$VIRTUAL_ENV/$wheel"
fi
uv pip check
python -I - <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
import sys
sys.path.insert(0, str(Path("lab/mlx").resolve()))
from speech import VOICES
root = Path(sys.prefix) / "models"
for model, revision, files in [
    ("Kokoro-82M-bf16", "a71e4d38b236d968966a2002c4c895dbd12b1c3c",
     ["kokoro-v1_0.safetensors"] + [f"voices/{v}.safetensors" for v in VOICES]),
    ("whisper-large-v3-turbo", "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb", ["weights.safetensors"]),
]:
    snapshot_download("mlx-community/" + model, revision=revision, local_dir=root / model,
                      allow_patterns=["config.json", *files], token=False)
PY
cargo build --locked -p rt-gateway --features voice-lab --bin rt-lab
python -IBu lab/mlx/check.py
