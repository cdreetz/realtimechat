#!/usr/bin/env bash
# Run inside a prepared private H200 sandbox, from the release directory.
# The caller supplies the optional OpenAI key via environment, never argv.
set -euo pipefail
umask 077
export RT_LAB_PORT="${RT_LAB_PORT:-8125}" RT_QWEN_ENGINE=qwen4-h200-v3
export RT_LAB_PYTHON="${RT_LAB_PYTHON:-/root/voice/bin/python}"
unset RT_QWEN_KEY
case "$RT_LAB_PORT" in 8123|8124|8125) ;; *) echo "Invalid Voice Lab port" >&2; exit 1;; esac
test -x ./target/release/rt-lab
for asset in index.html lab.js pointer.js timing.js timing.css silero.py; do
    test -r "lab/$asset"
done

# Fail before publishing a new release if either dependency is missing.
"$RT_LAB_PYTHON" -I -B - <<'PY'
import http.client, json, os, socket
for path in ("/health", "/v1/models"):
    conn = http.client.HTTPConnection("127.0.0.1", 8080, timeout=5)
    conn.request("GET", path)
    res = conn.getresponse()
    if res.status != 200:
        raise SystemExit("Native Qwen server unavailable")
    data = json.loads(res.read(65536))
    conn.close()
    if path == "/health" and data.get("status") != "ok":
        raise SystemExit("Native Qwen engine is not ready")
    if path == "/v1/models" and "Qwen/Qwen4-35B-A3B-FP8" not in [m["id"] for m in data["data"]]:
        raise SystemExit("Unexpected Qwen checkpoint")
with socket.create_connection(("127.0.0.1", 9041), timeout=3):
    pass
with socket.socket() as sock:
    sock.bind(("127.0.0.1", int(os.environ["RT_LAB_PORT"])))
PY
RT_LAB_TOKEN=$(cat "$HOME/.rt-lab-token")
RT_GATEWAY_TOKEN=$(cat "$HOME/.rt-lab-gateway")
export RT_LAB_TOKEN RT_GATEWAY_TOKEN
mkdir -p target
nohup ./target/release/rt-lab </dev/null >"target/lab-$RT_LAB_PORT.log" 2>&1 &
echo "$!" >"target/lab-$RT_LAB_PORT.pid"
echo "Started Voice Lab for Qwen4 v3 on 127.0.0.1:$RT_LAB_PORT"
