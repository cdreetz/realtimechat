#!/bin/bash
# Build a native, same-architecture macOS app. No downloads of model weights.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $(uname -s) == Darwin ]] || { echo "Use a Mac build host." >&2; exit 1; }
src=packaging/macos
export MACOSX_DEPLOYMENT_TARGET=13.0
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/dist-macos}"
# release.sh supplies a private output directory until notarization succeeds.
output="${1:-$PWD/dist}"
mkdir -p "$output"
temp=$(mktemp -d "$output/.mac-build.XXXXXXXX")
trap 'rm -rf "$temp"' EXIT
name='Realtime Desktop.app'
app="$temp/$name"
contents="$app/Contents"
mkdir -p "$contents"/{MacOS,Resources,Helpers} "$temp/Realtime.iconset"
cp "$src/Info.plist" "$contents/Info.plist"
args=(build --locked --release -p realtime-desktop)
case ${RT_LOCAL_ASR:-1} in
    1)
    export CMAKE_PROJECT_INCLUDE="$PWD/$src/baseline.cmake"
    args+=(--features local-asr)
    plutil -insert RTLocalASR -bool YES "$contents/Info.plist"
    ;;
    0) ;;
    *) echo "Use RT_LOCAL_ASR=1 or RT_LOCAL_ASR=0." >&2; exit 1 ;;
esac
if [[ -n ${RT_VERSION:-} ]]; then
    [[ "$RT_VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "Expected RT_VERSION=x.y.z" >&2; exit 1; }
    plutil -replace CFBundleShortVersionString -string "$RT_VERSION" "$contents/Info.plist"
fi
if [[ -n ${RT_BUILD:-} ]]; then
    [[ "$RT_BUILD" =~ ^[0-9]+$ ]] || { echo "Expected numeric RT_BUILD" >&2; exit 1; }
    plutil -replace CFBundleVersion -string "$RT_BUILD" "$contents/Info.plist"
fi
plutil -lint "$contents/Info.plist" "$src/Entitlements.plist"
cargo "${args[@]}"
triple=$(rustc -vV | awk '/^host: / {print $2}')
[[ "$triple" == *-apple-darwin ]] || exit 1
python3 packaging/notices.py "$contents/Resources" "$triple" "${RT_LOCAL_ASR:-1}"
if [[ ${RT_LOCAL_ASR:-1} == 1 ]]; then
    python3 "$src/check_cpu.py" "$CARGO_TARGET_DIR/release/build"
    # Seal the successful build-time check into the signed bundle.
    plutil -insert RTWhisperBaselineVerified -bool YES "$contents/Info.plist"
fi
install -m 755 "$CARGO_TARGET_DIR/release/realtime-desktop" "$contents/Helpers/realtime-desktop"
swift=(xcrun --sdk macosx swiftc -swift-version 5 -O)
"${swift[@]}" "$src/Session.swift" "$src/SessionTests.swift" -o "$temp/session-tests"
"$temp/session-tests"
"${swift[@]}" "$src/Icon.swift" -o "$temp/icon"
"$temp/icon" "$temp/Realtime.iconset"
iconutil -c icns "$temp/Realtime.iconset" -o "$contents/Resources/Realtime.icns"
xcrun --sdk macosx clang -O2 -c "$src/HotKey.c" -o "$temp/HotKey.o"
"${swift[@]}" -parse-as-library -import-objc-header "$src/HotKey.h" \
    "$src/main.swift" "$src/Session.swift" "$src/Credentials.swift" "$temp/HotKey.o" \
    -framework WebKit -framework AppKit -framework AVFoundation -framework Carbon -framework Security \
    -framework ApplicationServices -o "$contents/MacOS/RealtimeDesktop"
identity=${RT_SIGN_IDENTITY:--}
sign=(codesign --force --sign "$identity" --options runtime)
if [[ "$identity" != - ]]; then sign+=(--timestamp); fi
"${sign[@]}" "$contents/Helpers/realtime-desktop"
"${sign[@]}" --entitlements "$src/Entitlements.plist" "$app"
codesign --verify --deep --strict --verbose=2 "$app"
ditto -c -k --keepParent --sequesterRsrc "$app" "$temp/RealtimeDesktop-macOS.zip"
python3 "$src/publish.py" "$temp" "$output"
echo "Built $output/$name and $output/RealtimeDesktop-macOS.zip"
