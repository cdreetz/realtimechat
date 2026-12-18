#!/bin/sh
# Run from desktop/. No real desktop, bus, provider, home or credentials.
set -eu
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
mkdir -m 700 "$scratch/run"
env -i PATH="$PATH" HOME="$scratch" LANG=C.UTF-8 XDG_RUNTIME_DIR="$scratch/run" \
    XDG_SESSION_TYPE=x11 RT_HOST_TEST=1 \
    xvfb-run -a -s "-screen 0 1440x900x24" dbus-run-session -- sh -ec '
        openbox >"$HOME/openbox.log" 2>&1 &
        wm=$!
        trap "kill $wm 2>/dev/null || true" EXIT
        for i in $(seq 1 100); do
            if xprop -root _NET_CLIENT_LIST_STACKING | grep -q WINDOW; then break; fi
            sleep 0.02
        done
        printf "private-control-content" > "$HOME/private-control-caption.txt"
        mousepad "$HOME/private-control-caption.txt" >"$HOME/editor.log" 2>&1 &
        python3 tests/controls.py "$@"
    ' sh "$@"
