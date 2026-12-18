#!/bin/sh
# Exercise a real model-driven calculator action on an empty virtual desktop.
set -eu
unset OPENAI_API_KEY RT_CHAT_API_KEY RT_WORKER_API_KEY RT_PRIME_TEAM_ID DBUS_SESSION_BUS_ADDRESS RT_STATE_DIR
if [ "${1:-}" = --gateway ]; then
    shift
    [ "${RT_REMOTE_BASE_URL:-}" = http://127.0.0.1:9041/v1 ] || exit 2
    : "${RT_REMOTE_API_KEY:?Missing private gateway token}" "${RT_REMOTE_MODEL:?Missing model}"
    unset RT_WHISPER_MODEL RT_PIPER_MODEL RT_PIPER_PYTHON RT_REMOTE_TASKS
else
    unset RT_REMOTE_BASE_URL RT_REMOTE_MODEL RT_REMOTE_API_KEY RT_REMOTE_TASKS
    case "${RT_CHAT_BASE_URL:-}" in
        http://127.0.0.1:*|http://localhost:*) ;;
        "") : "${RT_LLAMA_SERVER:?Set local server and model paths or RT_CHAT_BASE_URL}"
            : "${RT_GGUF_MODEL:?Set the local GGUF path}" ;;
        *) echo "Set RT_CHAT_BASE_URL to the local chat server in this sandbox" >&2; exit 1;;
    esac
fi
export RT_HOST_TEST=1 XDG_SESSION_TYPE=x11
export HOME="$(mktemp -d)"
trap 'rm -rf "$HOME"' EXIT
export XDG_RUNTIME_DIR="$HOME/run"
mkdir -m 700 "$XDG_RUNTIME_DIR"
xvfb-run -a -s "-screen 0 1440x900x24" dbus-run-session -- sh -ec '
    openbox >"$HOME/openbox.log" 2>&1 &
    wm=$!
    trap "kill $wm 2>/dev/null || true" EXIT
    for i in $(seq 1 100); do
        if xprop -root _NET_CLIENT_LIST_STACKING | grep -q WINDOW; then break; fi
        sleep 0.02
    done
    python3 tests/providers.py --isolated-x11 "$@"
' sh "$@"
