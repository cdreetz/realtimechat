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
batch=()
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
        vision=Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/1cd86afb9a95c410a6038ab3b40d8b578c892266
        assets=(
            "66358cb18bb6b3b1b6675aa412c7a88ef01d228f481184d13668e5201c730a0a $vision/Qwen3VL-4B-Instruct-Q4_K_M.gguf"
            "256f3a43bd4205ffef48d6b92715e1e70b5b0e9aef06522584967513a9985331 $vision/mmproj-Qwen3VL-4B-Instruct-F16.gguf"
            "${assets[@]}"
        )
        # Start the three large GGUF transfers together. One curl owns
        # every transfer so failure and signal cleanup remain bounded.
        batch=(--parallel --parallel-max 3)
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
    downloads=()
    for asset in "${missing[@]}"; do
        read -r expected source <<< "$asset"
        name=${source##*/}
        echo "Downloading $name" >&2
        downloads+=(--output "$stage/$name.part" --url "https://huggingface.co/$source?download=true")
    done
    curl --disable --fail --fail-early --location --silent --show-error \
        --proto '=https' --proto-redir '=https' --connect-timeout 20 \
        --max-time 600 --retry 3 --retry-connrefused "${batch[@]}" "${downloads[@]}"
    for asset in "${missing[@]}"; do
        read -r expected source <<< "$asset"
        name=${source##*/}
        verified "$stage/$name.part" "$expected" || {
            echo "SHA-256 mismatch for $name" >&2
            exit 1
        }
    done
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
