#!/bin/sh
# Build in a dedicated target directory. Never publish host-tuned GGML.
set -eu
cd "$(dirname "$0")/.."
test "$(uname -s)-$(uname -m)" = Linux-x86_64
export LC_ALL=C
umask 022
name=realtime-desktop-linux-x86_64
case "${RT_LOCAL_ASR:-1}" in
    1)
        export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/dist-v3}"
        export CMAKE_PROJECT_INCLUDE="$PWD/packaging/linux/x86-64-v3.cmake"
        set -- --features local-asr
        ;;
    0)
        export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target/dist-api}"
        name="$name-api"
        set --
        ;;
    *) echo "Use RT_LOCAL_ASR=1 or RT_LOCAL_ASR=0." >&2; exit 1 ;;
esac
cargo build --locked --release -p realtime-desktop "$@"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
stage="$out/$name"
mkdir -p target/packages "$stage/crates/local-asr" "$stage/docs" "$stage/packaging/linux" "$stage/packaging/macos" "$stage/crates/engine/data"
install -m755 "$CARGO_TARGET_DIR/release/realtime-desktop" "$stage/"
cp README.md packaging/linux/USAGE.md "$stage/"
cp packaging/linux/README.md "$stage/packaging/linux/"
cp packaging/macos/README.md "$stage/packaging/macos/"
cp crates/engine/README.md "$stage/crates/engine/"
cp crates/local-asr/README.md "$stage/crates/local-asr/"
cp crates/engine/data/*.tsv "$stage/crates/engine/data/"
cp docs/*.md docs/*.txt docs/*.jsonl docs/*.mp4 "$stage/docs/"
"$stage/realtime-desktop" --help
ldd "$stage/realtime-desktop" > "$out/links"
if grep 'not found' "$out/links"; then exit 1; fi
python3 packaging/linux/manifest.py "$stage"
tar --sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner -C "$out" -czf "$out/$name.tar.gz" "$name"
# Verify the compressed result before replacing a previously usable archive.
python3 packaging/linux/verify.py "$out/$name.tar.gz" "$stage"
mv "$out/$name.tar.gz" "target/packages/$name.tar.gz"
cd target/packages
sha256sum realtime-desktop-linux-*.tar.gz > SHA256SUMS
sha256sum -c SHA256SUMS
