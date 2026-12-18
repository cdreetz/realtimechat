#!/bin/bash
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
python="$HOME/.local/share/uv/tools/prime/bin/python"
if [[ ! -x "$python" ]]; then
    echo "This development shortcut needs the Prime CLI installed via uv."
    exit 1
fi
exec "$python" -E -s -B -u packaging/macos/try_voice.py "$@"
