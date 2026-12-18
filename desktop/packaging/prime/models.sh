#!/usr/bin/env bash
# Fetch the tested public weights on a Linux model host. No gateway token needed.
set -euo pipefail
umask 077
if (( $# != 1 )) || [[ -z ${1-} ]]; then
    echo 'Usage: [RT_PRIVATE_VISION=1] [RT_WHISPER_VARIANT=small.en|base.en] models.sh MODEL_DIRECTORY' >&2
    exit 2
fi
# Select only pinned speech weights. Existing installations can keep both.
case ${RT_WHISPER_VARIANT-small.en} in
    small.en)
        whisper=ggml-small.en.bin
        whisper_sha=c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d
        ;;
    base.en)
        whisper=ggml-base.en.bin
        whisper_sha=a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002
        ;;
    *)
        echo 'Set RT_WHISPER_VARIANT to small.en or base.en.' >&2
        exit 2
        ;;
esac
transfer=
if [[ ${RT_MODEL_RANGES-0} == 1 ]]; then
    script=$(/usr/bin/realpath -- "$0")
    transfer=${script%/*}/transfer.py
    [[ -f $transfer ]] || { echo "Missing pinned model downloader." >&2; exit 1; }
fi
destination=$1
[[ $destination == /* ]] || destination="$PWD/$destination"
mkdir -p -- "$destination"
cd -P -- "$destination"

assets=(
    '061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf'
    "$whisper_sha ggerganov/whisper.cpp/resolve/main/$whisper"
    '6f52a751e2349abe7a76735eb09dc1875298c77ea2342ffd2fef79ff81b87f22 rhasspy/piper-voices/resolve/main/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx'
    '141d612cc0a95ed7efc1ca936b845c2364967f2e9217c5dbfcf69fc4d6c65860 rhasspy/piper-voices/resolve/main/en/en_US/ljspeech/medium/en_US-ljspeech-medium.onnx.json'
)
case ${RT_PRIVATE_VISION-0} in
    0) ;;
    1)
        for setting in RT_PRIME_CHAT_MODEL RT_PRIME_API_KEY_FILE RT_PRIME_TEAM_ID \
                       RT_CHAT_MODEL RT_CHAT_BASE_URL RT_CHAT_API_KEY; do
            if [[ -v $setting ]]; then
                echo 'Private vision requires the bundled private planner.' >&2
                exit 2
            fi
        done
        # The three large GGUF transfers go first.
        vision=Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/1cd86afb9a95c410a6038ab3b40d8b578c892266
        assets=(
            "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a $vision/Qwen3VL-4B-Instruct-Q4_K_M.gguf"
            "256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331 $vision/mmproj-Qwen3VL-4B-Instruct-F16.gguf"
            "${assets[@]}"
        )
        ;;
    *) echo 'Set RT_PRIVATE_VISION to 0 or 1.' >&2; exit 2 ;;
esac

verified() {
    local path=$1 expected=$2 actual
    [[ ! -L $path && -f $path ]] || return 1
    actual=$(sha256sum < "$path") || return 1
    [[ ${actual%% *} == "$expected" ]]
}

# Check every existing destination before downloading anything. Reject
# symlinks (including dangling links), non-files and mismatched contents.
missing=()
for asset in "${assets[@]}"; do
    read -r expected source <<< "$asset"
    name=${source##*/}
    if [[ -e $name || -L $name ]]; then
        verified "$name" "$expected" || {
            echo "Refusing to replace unverified file $name" >&2
            exit 1
        }
        echo "Reusing verified $name" >&2
    else
        missing+=("$asset")
    fi
done

if (( ${#missing[@]} )); then
    stage=$(mktemp -d .rt-models.XXXXXXXX)
    cleanup() {
        rm -f -- "$stage"/*.part
        rmdir -- "$stage"
    }
    trap cleanup EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    trap 'exit 129' HUP
    # The downloader's completion notices
    # allow independent SHA-256 checks to overlap the remaining transfers.
    # stdout belongs exclusively to the verified shell exports below.
    /usr/bin/python3 -I -B - "$stage" "$transfer" "${missing[@]}" <<'PY'
from concurrent.futures import ThreadPoolExecutor
import hashlib, os, stat, subprocess, sys, threading, time

stage, transfer, *assets = sys.argv[1:]
if not transfer and not os.access("/usr/bin/stdbuf", os.X_OK):
    sys.exit("Install GNU coreutils before downloading weights.")
command = ["/usr/bin/stdbuf", "-oL", "curl", "--disable", "--fail", "--fail-early",
           "--location", "--silent", "--show-error", "--proto", "=https",
           "--proto-redir", "=https", "--connect-timeout", "20", "--max-time", "600",
           "--retry", "3", "--retry-connrefused", "--parallel", "--parallel-max", "3",
           "--no-buffer", "--write-out", "%{filename_effective}\n"]
if transfer:
    command = [sys.executable, "-I", "-B", transfer]
    sizes = {
        "ggml-small.en.bin": 487614201,
        "ggml-base.en.bin": 147964211,
        "en_US-ljspeech-medium.onnx": 63531379,
        "en_US-ljspeech-medium.onnx.json": 4972,
        "Qwen3-1.7B-Q8_0.gguf": 1834426016,
        "Qwen3VL-4B-Instruct-Q4_K_M.gguf": 2497281664,
        "mmproj-Qwen3VL-4B-Instruct-F16.gguf": 836180256,
    }
pins = {}
for asset in assets:
    expected, source = asset.split()
    name = source.rsplit("/", 1)[1]
    target = f"{stage}/{name}.part"
    pins[target] = (name, expected)
    print(f"Downloading {name}", file=sys.stderr)
    url = f"https://huggingface.co/{source}?download=true"
    command.extend([target, str(sizes[name]), url] if transfer else ["--output", target, "--url", url])

def identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

cancel = threading.Event()
def verify(path):
    name, expected = pins[path]
    digest = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise SystemExit(f"Invalid staged weight {name}")
        while block := source.read(1024 * 1024):
            if cancel.is_set():
                return None
            digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(f"SHA-256 mismatch for {name}")
        return identity(info), time.monotonic()

def failed(check):
    # Wake a reader blocked on a slow peer as soon as any digest fails.
    if check.exception() is not None:
        cancel.set()
        downloader.terminate()

checks = {}
def submit(path):
    if path not in pins or path in checks:
        raise SystemExit("Unexpected model transfer completion.")
    checks[path] = pool.submit(verify, path)
    checks[path].add_done_callback(failed)

start = time.monotonic()
with ThreadPoolExecutor(max_workers=3) as pool, subprocess.Popen(
        command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE) as downloader:
    try:
        for line in downloader.stdout:
            submit(os.fsdecode(line.removesuffix(b"\n")))
        status = downloader.wait()
        transferred = time.monotonic()
        if status:
            cancel.set()
        else:
            # Even an older curl that omits a completion notice must have
            # every expected file verified before publication.
            for path in pins.keys() - checks.keys():
                submit(path)
        results = {path: job.result() for path, job in checks.items()}
        if status or cancel.is_set():
            raise SystemExit("Model transfer failed.")
        # A completed check can precede the slowest download by seconds.
        # Refuse a changed or replaced file, including any new symlink.
        for path, (fingerprint, _) in results.items():
            if identity(os.lstat(path)) != fingerprint:
                raise SystemExit("Staged model changed after verification.")
        overlap = sum(finished < transferred for _, finished in results.values())
        backend = "range worker" if transfer else "curl"
        print(f"Model transfers {transferred-start:.2f}s, verification tail "
              f"{time.monotonic()-transferred:.2f}s, {overlap}/{len(pins)} checked before {backend} exit.",
              file=sys.stderr)
    except OSError:
        raise SystemExit("Could not verify a staged model.") from None
    finally:
        cancel.set()
        if downloader.poll() is None:
            downloader.terminate()
PY
    # Publish only after every download passed. A same-filesystem hard link
    # creates each name atomically and cannot clobber a racing writer.
    for asset in "${missing[@]}"; do
        read -r expected source <<< "$asset"
        name=${source##*/}
        if ! ln -T -- "$stage/$name.part" "$name" 2>/dev/null; then
            verified "$name" "$expected" || {
                echo "Could not safely publish $name" >&2
                exit 1
            }
        fi
    done
fi

printf 'export RT_GGUF_MODEL=%q\n' "$PWD/Qwen3-1.7B-Q8_0.gguf"
printf 'export RT_WHISPER_MODEL=%q\n' "$PWD/$whisper"
printf 'export RT_PIPER_MODEL=%q\n' "$PWD/en_US-ljspeech-medium.onnx"
