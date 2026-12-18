#!/usr/bin/env bash
# Provision once on the Linux CUDA 12.8 host, then source VENV/voice.env.
# stdout is also a sourceable copy of the exports. All diagnostics use stderr.
set -euo pipefail
umask 077
fail() { printf '%s\n' "$*" >&2; exit 1; }
if (( $# != 1 )) || [[ ${1-} != /* ]]; then
    echo 'Usage: voice.sh /absolute/path/to/new-venv' >&2
    exit 2
fi
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'Use the Linux x86-64 CUDA host.'
python=$(command -v python3.10) || fail 'Install python3.10 and python3.10-venv first.'
# The dynamic loader treats both colon and semicolon as path separators
# and expands dollar-prefixed tokens. Check the resolved path as well.
root=$(realpath -m -- "$1")
[[ $root != *:* && $root != *';'* && $root != *'$'* && $root != *[[:cntrl:]]* ]] ||
    fail 'Use a directory name safe for LD_LIBRARY_PATH.'
# venv embeds absolute paths, so create it in place. The concurrent bootstrap
# reserves a new directory and passes its open descriptor for safe rollback.
if [[ -v RT_VOICE_RESERVED_FD ]]; then
    fd=$RT_VOICE_RESERVED_FD
    [[ $fd =~ ^[0-9]+$ && -d $1 && ! -L $1 && -O $1 && $1 -ef /proc/self/fd/$fd ]] ||
        fail 'Invalid voice reservation.'
    exec {fd}<&-
    (shopt -s dotglob nullglob; entries=("$1"/*); (( ! ${#entries[@]} ))) ||
        fail 'Voice reservation is not empty.'
else
    mkdir -m 700 -- "$1" || fail 'Choose a new directory under an existing parent.'
fi
cd -P -- "$1"
[[ $PWD == "$root" ]] || fail 'The installation path changed.'
clean=(env -i "HOME=$root" PATH=/usr/bin:/bin LANG=C.UTF-8 PIP_CONFIG_FILE=/dev/null)
"${clean[@]}" "$python" -I -m venv "$root" >&2
interpreter="$root/bin/python"
pip=("${clean[@]}" "$interpreter" -I -m pip --isolated --disable-pip-version-check
     --no-cache-dir install --only-binary=:all:)
"${pip[@]}" numpy==2.2.6 pathvalidate==3.3.1 onnxruntime-gpu==1.23.2 \
    nvidia-cublas-cu12==12.9.3.13 nvidia-cuda-nvrtc-cu12==12.9.86 \
    nvidia-cudnn-cu12==9.12.0.46 >&2
# Piper's declared CPU runtime would overwrite the GPU module.
"${pip[@]}" --no-deps piper-tts==1.9.2 >&2

nvidia="$root/lib/python3.10/site-packages/nvidia"
libs="$nvidia/cudnn/lib:$nvidia/cublas/lib:$nvidia/cuda_nvrtc/lib"
# Check the actual dynamic dependencies. The gateway separately verifies a
# real convolution on CUDA with the selected voice before accepting speech.
"${clean[@]}" "LD_LIBRARY_PATH=$libs${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    "$interpreter" -I - "$nvidia" >&2 <<'PY'
import ctypes
from pathlib import Path
import sys

import onnxruntime as ort
from piper_tts import PiperConfig, PiperVoice

if "CUDAExecutionProvider" not in ort.get_available_providers():
    raise SystemExit("ONNX Runtime has no CUDA provider")
for library in ("cublas/lib/libcublas.so.12", "cuda_nvrtc/lib/libnvrtc.so.12",
                "cudnn/lib/libcudnn.so.9"):
    ctypes.CDLL(str(Path(sys.argv[1]) / library))
PY

# Keep the caller's library paths at source time, without adding an empty
# path element or recording any inherited environment in the generated file.
set -C
{
    printf 'export RT_PIPER_PYTHON=%q\n' "$interpreter"
    printf 'export LD_LIBRARY_PATH=%q"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n' "$libs"
} > .voice.env.part
ln -T -- .voice.env.part voice.env
rm -- .voice.env.part
cat voice.env
