#!/bin/bash
# Install only to the current user's Applications folder. Keep an existing
# installation intact unless the operator explicitly supplies --replace.
set -euo pipefail
cd "$(dirname "$0")/../.."
name='Realtime Desktop.app'
app="dist/$name"
codesign --verify --deep --strict --verbose=2 "$app"
mkdir -p "$HOME/Applications"
dest="$HOME/Applications/$name"
if [[ -e "$dest" && ${1:-} != --replace ]]; then
    echo "App already installed. Quit it and use install.sh --replace to update." >&2
    exit 1
fi
if pgrep -x RealtimeDesktop >/dev/null; then
    echo "Quit Realtime Desktop before installation." >&2
    exit 1
fi
stage=$(mktemp -d "$HOME/Applications/.realtime-install.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
ditto "$app" "$stage/$name"
codesign --verify --deep --strict "$stage/$name"
if [[ -e "$dest" ]]; then mv "$dest" "$stage/previous.app"; fi
if ! mv "$stage/$name" "$dest"; then
    if [[ -d "$stage/previous.app" ]]; then
        mv "$stage/previous.app" "$dest" || { trap - EXIT; echo "Backup in $stage" >&2; }
    fi
    exit 1
fi
echo "Installed $dest"
