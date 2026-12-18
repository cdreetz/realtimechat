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
"$app/Contents/MacOS/RealtimeDesktop" --smoke-test
