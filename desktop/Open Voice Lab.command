#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
if [[ ! -x "$HOME/.local/bin/prime" ]]; then
    echo "Install the Prime CLI in ~/.local/bin before opening Voice Lab." >&2
    exit 1
fi
if [[ ! -s target/voice-lab-id ]]; then
    echo "No Voice Lab sandbox is configured in desktop/target/voice-lab-id." >&2
    exit 1
fi
python="$HOME/.local/share/uv/tools/prime/bin/python"
if [[ ! -x "$python" ]]; then
    python=/usr/bin/python3
fi
exec "$python" -I -B -u lab/connect.py "$(<target/voice-lab-id)"
