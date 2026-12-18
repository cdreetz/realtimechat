#!/bin/sh
# Run from desktop/. Uses a fresh home, D-Bus session and virtual desktop.
set -eu
command -v openbox >/dev/null
command -v mousepad >/dev/null
command -v xcalc >/dev/null
command -v xedit >/dev/null
export RT_HOST_TEST=1
export CARGO_HOME="${CARGO_HOME:-$HOME/.cargo}"
export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.rustup}"
export XDG_SESSION_TYPE=x11
export HOME="$(mktemp -d)"
trap 'rm -rf "$HOME"' EXIT
export XDG_RUNTIME_DIR="$HOME/run"
mkdir -m 700 "$XDG_RUNTIME_DIR"
xvfb-run -a -s "-screen 0 1440x900x24" dbus-run-session -- sh -ec '
    openbox >"$HOME/openbox.log" 2>&1 &
    wm=$!
    trap "kill $wm 2>/dev/null || true" EXIT
    for n in $(seq 1 100); do
        if xprop -root _NET_CLIENT_LIST_STACKING | grep -q "WINDOW"; then break; fi
        sleep 0.02
    done
    cargo test -p rt-host -- --ignored --nocapture --test-threads=1
'
