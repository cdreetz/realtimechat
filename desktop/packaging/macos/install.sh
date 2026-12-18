#!/bin/bash
# Install only to the current user's Applications folder. Keep an existing
# installation intact unless the operator explicitly supplies --replace.
set -euo pipefail
cd "$(dirname "$0")/../.."
name='Realtime Desktop.app'
replace=no
selected=''
usage() {
    echo "Usage: packaging/macos/install.sh [--selected BUILD] [--replace]" >&2
    exit 2
}
while (( $# )); do
    case "$1" in
        --replace) [[ $replace == no ]] || usage; replace=yes ;;
        --selected)
            [[ -z $selected && ${2:-} =~ ^[1-9][0-9]{0,11}$ ]] || usage
            selected=$2
            shift ;;
        *) usage ;;
    esac
    shift
done
app="dist/$name"
if [[ -n $selected ]]; then app="dist/Mac Build $selected/$name"; fi

# Use the voice shortcut's actual marker, signature, metadata and bridge checks.
# Never treat a missing/broken numbered app as permission to use the root copy.
verified_source() {
    python3 -IB - "$app" "$selected" "$@" <<'PY'
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd() / "packaging/macos"))
import try_voice as voice

def identity(bundle):
    if bundle.resolve() != bundle:
        sys.exit("Refusing a redirected app path.")
    contents = bundle / "Contents"
    launcher = contents / "MacOS/RealtimeDesktop"
    build, files = voice.app_identity(launcher)
    # Different signed builds can share the same CFBundleVersion.
    digest = hashlib.sha256()
    for path in (contents / "Info.plist", launcher, contents / "Helpers/realtime-desktop",
                 contents / "Helpers/LaunchBridge"):
        if path.is_file():
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(262144), b""):
                    digest.update(block)
    return (build, digest.hexdigest()), files

try:
    source = Path.cwd() / sys.argv[1]
    choice = voice.selection()
    if choice.digest:
        sys.exit("Voice is pinned to the installed app. Run Set Up Realtime Desktop.command "
                 "with --use-development before replacing it.")
    selected = choice.build
    if selected != (sys.argv[2] or None):
        if selected:
            sys.exit(f"Voice selects Build {selected}. To install that copy, use "
                     f"packaging/macos/install.sh --selected {selected}. "
                     "For the root dist app, first deselect the numbered build in dist/.voice-build.")
        sys.exit("No numbered build is selected. Omit --selected to install the root dist app.")
    stamp, files = identity(source)
    if selected and selected != stamp[0]:
        sys.exit("Selected build and signed app version disagree. Verify dist/.voice-build.")
    if len(sys.argv) == 4 and identity(Path(sys.argv[3]))[0] != stamp:
        sys.exit("The staged app differs from the selected source. Nothing installed.")
    if choice != voice.selection():
        sys.exit("Voice selection changed. Verify dist/.voice-build and retry.")
    print(stamp[0], stamp[1], files)
except voice.provision.Failure as error:
    sys.exit(str(error))
except OSError:
    sys.exit("Cannot verify the selected Mac build.")
PY
}
snapshot=$(verified_source)
if [[ $HOME != /* || -L "$HOME/Applications" ]]; then
    echo "Expected a local Applications folder." >&2
    exit 1
fi
dest="$HOME/Applications/$name"
check_destination() {
    if [[ -L "$dest" || ( -e "$dest" && ! -d "$dest" ) ]]; then
        echo "Refusing an unexpected installation path." >&2
        exit 1
    fi
    if [[ -e "$dest" && $replace != yes ]]; then
        echo "App already installed. Quit it and add --replace to update." >&2
        exit 1
    fi
    if pgrep -x RealtimeDesktop >/dev/null; then
        echo "Quit Realtime Desktop before installation." >&2
        exit 1
    elif [[ $? != 1 ]]; then
        echo "Cannot verify that Realtime Desktop has quit." >&2
        exit 1
    fi
}
check_destination
mkdir -p "$HOME/Applications"
stage=$(mktemp -d "$HOME/Applications/.realtime-install.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
ditto "$app" "$stage/$name"
copied=$(verified_source "$stage/$name")
if [[ $copied != "$snapshot" ]]; then
    echo "Source changed during installation. Verify the selected build and retry." >&2
    exit 1
fi
check_destination
if [[ -e "$dest" ]]; then mv "$dest" "$stage/previous.app"; fi
if ! mv "$stage/$name" "$dest"; then
    if [[ -d "$stage/previous.app" ]]; then
        mv "$stage/previous.app" "$dest" || { trap - EXIT; echo "Backup in $stage" >&2; }
    fi
    exit 1
fi
echo "Installed Build ${snapshot%% *} at $dest"
echo "Voice selection is unchanged. Verify app and helper permissions in Check setup."
