#!/bin/sh
# Intentional manual gate. Never run as part of build, smoke or distribution.
set -eu
if [ "$#" -ne 1 ] || [ "$1" != "--disposable-test-account" ] ||
   [ "${RT_DISPOSABLE_MAC:-}" != 1 ] || [ "$(/usr/bin/uname -s)" != Darwin ] ||
   [ "$(/usr/bin/id -u)" = 0 ]; then
    echo "Requires explicit opt-in on a disposable non-root macOS account. See the Mac guide." >&2
    exit 2
fi
cd "$(dirname "$0")"
umask 077
stage=$(/usr/bin/mktemp -d /private/tmp/rt-keychain.XXXXXXXX)
trap '/bin/rm -rf "$stage"' EXIT
testbin="$stage/KeychainAcceptance"
if ! /usr/bin/xcrun --sdk macosx swiftc -swift-version 5 -O -parse-as-library \
    -D RT_KEYCHAIN_ACCEPTANCE Credentials.swift KeychainAcceptance.swift \
    -framework Security -o "$testbin" >/dev/null 2>&1 ||
   ! /usr/bin/codesign --force --sign - --options runtime "$testbin" >/dev/null 2>&1; then
    echo "Keychain check build failed." >&2
    exit 1
fi
if ! /usr/bin/env -i HOME="$HOME" PATH=/usr/bin:/bin TMPDIR="$stage" \
    RT_DISPOSABLE_MAC=1 "$testbin" "$1" >/dev/null 2>&1; then
    echo "Keychain check failed. Discard the disposable account." >&2
    exit 1
fi
echo "Keychain creation, readback, update and removal passed."
