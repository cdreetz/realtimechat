#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
app="${1:-dist/Realtime Desktop.app}"
test -x "$app/Contents/Helpers/realtime-desktop"
test -s "$app/Contents/Resources/Realtime.icns"
test -s "$app/Contents/Resources/third-party.json"
test -d "$app/Contents/Resources/notices"
plutil -lint "$app/Contents/Info.plist"
codesign --verify --strict --verbose=2 "$app/Contents/Helpers/realtime-desktop"
codesign --verify --deep --strict --verbose=2 "$app"
# Requires a logged-in WindowServer. No mic, API credentials or live control.
# Match the release audit's clean environment, timeout and positive check.
python3 -I - "$app" <<'PY'
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path("packaging/macos").resolve()))
from acceptance import RESTART, SMOKE, STREAMED, run

launcher = Path(sys.argv[1]).resolve() / "Contents/MacOS/RealtimeDesktop"
try:
    with tempfile.TemporaryDirectory() as work:
        status, output = run([launcher, "--smoke-test"], work, capture="smoke", timeout=45)
except subprocess.TimeoutExpired:
    raise SystemExit("Native smoke test timed out.")
if status or SMOKE not in output.splitlines():
    raise SystemExit("Native smoke test failed or did not confirm graceful shutdown.")
if RESTART not in output.splitlines():
    raise SystemExit("Native smoke test did not confirm workspace suspension and restart.")
if output.splitlines() != [SMOKE, RESTART, STREAMED]:
    raise SystemExit("Native smoke test did not confirm streamed preview, Stop and clean restart.")
print(SMOKE.decode())
print(RESTART.decode())
print(STREAMED.decode())
PY
