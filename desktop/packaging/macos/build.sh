#!/bin/bash
# Build a native, same-architecture macOS app. No downloads of model weights.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $(uname -s) == Darwin ]] || { echo "Use a Mac build host." >&2; exit 1; }
src=packaging/macos
arch=$(uname -m)
triple=$(rustc -vV | awk '/^host: / {print $2}')
case "$arch/$triple" in
    arm64/aarch64-apple-darwin|x86_64/x86_64-apple-darwin) ;;
    *) echo "Use a native Mac Rust toolchain matching $arch." >&2; exit 1 ;;
esac
if [[ $(/usr/sbin/sysctl -in sysctl.proc_translated 2>/dev/null || true) == 1 ]]; then
    echo "Build with a native arm64 terminal and Rust toolchain on Apple Silicon." >&2
    exit 1
fi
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
plutil -insert RTLaunchBridge -bool YES "$contents/Info.plist"
plutil -insert RTBridgePanelReady -bool YES "$contents/Info.plist"
args=(build --locked --release --target "$triple" --message-format=json-render-diagnostics -p realtime-desktop)
case ${RT_LOCAL_ASR:-0} in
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
cargo "${args[@]}" > "$temp/artifacts.jsonl"
# Bind both the helper and its speech audit to this invocation, even on cache hits.
helper=$(python3 -I "$src/check_cpu.py" "$temp/artifacts.jsonl" "$arch" "${RT_LOCAL_ASR:-0}")
install -m 755 "$helper" "$contents/Helpers/realtime-desktop"
/usr/bin/lipo "$contents/Helpers/realtime-desktop" -verify_arch "$arch"
python3 packaging/notices.py "$contents/Resources" "$triple" "${RT_LOCAL_ASR:-0}"
if [[ ${RT_LOCAL_ASR:-0} == 1 ]]; then
    # Seal the successful build-time check into the signed bundle.
    plutil -insert RTWhisperBaselineVerified -bool YES "$contents/Info.plist"
fi
# Swift can infer a newer deployment target than the OS running the build.
# Set it explicitly for every object linked into the launcher.
target="$arch-apple-macosx$MACOSX_DEPLOYMENT_TARGET"
swift=(xcrun --sdk macosx swiftc -target "$target" -swift-version 5 -O)
"${swift[@]}" "$src/Session.swift" "$src/SessionTests.swift" -o "$temp/session-tests"
"$temp/session-tests"
"${swift[@]}" -parse-as-library "$src/Session.swift" "$src/AccessGuide.swift" "$src/AccessGuideTests.swift" -framework AppKit -o "$temp/guide-tests"
"$temp/guide-tests"
"${swift[@]}" -parse-as-library -D RT_MAIL_TESTS "$src/Session.swift" "$src/Mail.swift" \
    "$src/MailTests.swift" -framework Security -framework AppKit -o "$temp/mail-tests"
"$temp/mail-tests"
"${swift[@]}" "$src/Icon.swift" -o "$temp/icon"
"$temp/icon" "$temp/Realtime.iconset"
iconutil -c icns "$temp/Realtime.iconset" -o "$contents/Resources/Realtime.icns"
xcrun --sdk macosx clang -target "$target" -O2 -c "$src/HotKey.c" -o "$temp/HotKey.o"
"${swift[@]}" -parse-as-library "$src/LaunchBridge.swift" "$src/BridgePeer.swift" "$src/BridgeWire.swift" -framework AppKit -framework Security \
    -o "$contents/Helpers/LaunchBridge"
"${swift[@]}" -parse-as-library -import-objc-header "$src/HotKey.h" \
    "$src/main.swift" "$src/Session.swift" "$src/Credentials.swift" "$src/Vision.swift" "$src/VoicePreview.swift" "$src/Mail.swift" "$temp/HotKey.o" \
    "$src/VoiceHUD.swift" "$src/AccessGuide.swift" "$src/BridgePeer.swift" "$src/BridgeWire.swift" \
    -framework WebKit -framework AppKit -framework AVFoundation -framework Carbon -framework Security \
    -framework ApplicationServices -o "$contents/MacOS/RealtimeDesktop"
/usr/bin/lipo "$contents/MacOS/RealtimeDesktop" -verify_arch "$arch"
for executable in "$contents/MacOS/RealtimeDesktop" "$contents/Helpers/realtime-desktop" "$contents/Helpers/LaunchBridge"; do
    minimum=$(/usr/bin/vtool -show-build "$executable" | awk '$1 == "minos" { print $2 }')
    if [[ "$minimum" != "$MACOSX_DEPLOYMENT_TARGET" ]]; then
        echo "Unexpected minimum macOS version in ${executable##*/}: $minimum" >&2
        exit 1
    fi
done
identity=${RT_SIGN_IDENTITY:--}
sign=(codesign --force --sign "$identity" --options runtime)
if [[ "$identity" != - ]]; then sign+=(--timestamp); fi
# A loose Mach-O can otherwise acquire a new hash-suffixed signing identifier
# on each build. The launcher continues to take its identifier from Info.plist.
"${sign[@]}" --identifier com.cdreetz.RealtimeDesktop.helper "$contents/Helpers/realtime-desktop"
"${sign[@]}" --identifier com.cdreetz.RealtimeDesktop.bridge "$contents/Helpers/LaunchBridge"
"${sign[@]}" --entitlements "$src/Entitlements.plist" "$app"
codesign --verify --deep --strict --verbose=2 "$app"
python3 "$src/signing.py" "$app"
ditto -c -k --keepParent --sequesterRsrc "$app" "$temp/RealtimeDesktop-macOS.zip"
python3 "$src/publish.py" "$temp" "$output"
echo "Built $output/$name and $output/RealtimeDesktop-macOS.zip"
