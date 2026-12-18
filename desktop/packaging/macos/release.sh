#!/bin/bash
# Explicit distribution step only. Keychain credentials must already be set up.
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${RT_SIGN_IDENTITY:?Set a Developer ID Application signing identity}"
: "${RT_NOTARY_PROFILE:?Set the notarytool Keychain profile name}"
: "${RT_VERSION:?Set the release version x.y.z}"
: "${RT_BUILD:?Set the build number}"
[[ "$RT_SIGN_IDENTITY" != - ]] || exit 1
mkdir -p dist
temp=$(mktemp -d "$PWD/dist/.mac-release.XXXXXXXX")
trap 'rm -rf "$temp"' EXIT
packaging/macos/build.sh "$temp"
app="$temp/Realtime Desktop.app"
archive=RealtimeDesktop-macOS.zip
zip="$temp/$archive"
packaging/macos/smoke.sh "$app"
for item in "$app" "$app/Contents/Helpers/realtime-desktop"; do
    # codesign treats a requirement without a leading "=" as a file path.
    codesign --verify --strict -R '=anchor apple generic and certificate leaf[field.1.2.840.113635.100.6.1.13] exists' "$item"
done
xcrun notarytool submit "$zip" --keychain-profile "$RT_NOTARY_PROFILE" --wait --output-format json > "$temp/submission.json"
if [[ $(plutil -extract status raw -o - "$temp/submission.json") != Accepted ]]; then
    echo "Apple did not accept the submission. Check notarytool history before retrying." >&2
    exit 1
fi
xcrun stapler staple "$app"
xcrun stapler validate "$app"
spctl --assess --type execute --verbose=2 "$app"
ditto -c -k --keepParent --sequesterRsrc "$app" "$temp/release.zip"
mv "$temp/release.zip" "$zip"
(cd "$temp"; shasum -a 256 "$archive" > "$archive.sha256")
# Check the final archive after stapling and repacking, before replacing dist.
audit=("$zip" --require-notarized --sha256 "$(awk 'NR == 1 {print $1}' "$zip.sha256")")
if [[ ${RT_LOCAL_ASR:-1} == 1 ]]; then audit+=(--expect-local-asr); fi
python3 packaging/macos/acceptance.py "${audit[@]}"
python3 packaging/macos/publish.py "$temp" dist
echo "Stapled release archive and checksum ready in dist."
