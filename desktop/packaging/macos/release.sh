#!/bin/bash
# Explicit distribution step only. Keychain credentials must already be set up.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${RT_SIGN_IDENTITY:?Set a Developer ID Application signing identity}"
: "${RT_NOTARY_PROFILE:?Set the notarytool Keychain profile name}"
: "${RT_VERSION:?Set the release version x.y.z}"
: "${RT_BUILD:?Set the build number}"
[[ "$RT_SIGN_IDENTITY" != - ]] || exit 1
packaging/macos/build.sh
packaging/macos/smoke.sh
app='dist/Realtime Desktop.app'
zip='dist/RealtimeDesktop-macOS.zip'
codesign --verify --deep --strict --test-requirement='anchor apple generic and certificate leaf[field.1.2.840.113635.100.6.1.13] exists' "$app"
xcrun notarytool submit "$zip" --keychain-profile "$RT_NOTARY_PROFILE" --wait
xcrun stapler staple "$app"
xcrun stapler validate "$app"
spctl --assess --type execute --verbose=2 "$app"
temp=$(mktemp -d "$PWD/dist/.mac-release.XXXXXXXX")
trap 'rm -rf "$temp"' EXIT
ditto -c -k --keepParent --sequesterRsrc "$app" "$temp/release.zip"
mv "$temp/release.zip" "$zip"
shasum -a 256 "$zip" > "$zip.sha256"
echo "Stapled release archive and checksum ready in dist."
