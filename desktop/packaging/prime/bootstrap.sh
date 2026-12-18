#!/usr/bin/env bash
# Run the verified binary bundle under an external supervisor or nohup.
# This script stays in the foreground and execs the service in the same PID.
set +x
set -euo pipefail
umask 077
fail() { printf '%s\n' "$*" >&2; exit 1; }
(( $# == 0 )) || fail 'Usage: packaging/prime/bootstrap.sh'
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'Use a Linux x86-64 NVIDIA host.'
[[ ${HOME:-} == /* && -d $HOME ]] || fail 'Set HOME to an absolute home directory.'
export PATH=/usr/local/cuda/bin:/usr/local/nvidia/bin:/usr/bin:/bin
for tool in nvidia-smi ldd python3.10 curl sha256sum realpath mktemp ln stat cmp flock; do
    command -v "$tool" >/dev/null || fail "Missing $tool. Provision the Ubuntu CUDA host before launch."
done
cd -P -- "$(dirname -- "$0")/../.."
bin="$PWD/bin"
scripts="$PWD/packaging/prime"
for path in "$scripts"/{serve,models,voice}.sh "$bin"/{rt-gateway,llama-server}; do
    [[ -f $path && -s $path && -x $path ]] || fail "Missing or non-executable bundle file: $path"
done
[[ -s $scripts/supervisor.py && -x /usr/bin/python3 ]] || fail 'Missing Python supervisor or interpreter.'

private_dir() {
    if [[ ! -e $1 && ! -L $1 ]]; then mkdir -m 700 -- "$1"; fi
    [[ -d $1 && ! -L $1 && -O $1 && $(stat -c %a -- "$1") =~ ^[0-7]?[0-7][0145][0145]$ ]] ||
        fail "Expected an owned directory without group or public write access: $1"
}
private_dir "$HOME/rt"
state=$(realpath -- "$HOME/rt")
for path in "$state" "$bin"; do
    [[ $path != *:* && $path != *';'* && $path != *'$'* && $path != *[[:cntrl:]]* ]] ||
        fail 'Use bundle and runtime paths safe for LD_LIBRARY_PATH.'
done
# Keep a single provisioning/serving process per runtime directory.
exec 9<"$state"
flock -n 9 || fail 'Another instance already owns this runtime directory.'
private_dir "$state/models"
voice="$state/voice"
# Only advertise the bundled combination after models.sh has checked every
# weight. Continue to support custom launches without an identity claim.
bundled=1
for setting in RT_GATEWAY_BIN RT_LLAMA_SERVER RT_GGUF_MODEL RT_CHAT_MODEL \
               RT_WHISPER_MODEL RT_PIPER_PYTHON RT_PIPER_MODEL; do
    if [[ -v $setting ]]; then bundled=0; fi
done
# Reject mixed routing before installing any packages or downloading weights.
[[ -z ${!RT_VISION_*} ]] || fail 'Remove vision upstream overrides before using bootstrap.'
case ${RT_PRIVATE_VISION-0} in
    0) ;;
    1)
        (( bundled )) || fail 'Private vision requires the default bundled models and executables.'
        for setting in RT_PRIME_CHAT_MODEL RT_PRIME_API_KEY_FILE RT_PRIME_TEAM_ID \
                       RT_CHAT_BASE_URL RT_CHAT_API_KEY RT_WORKER_BASE_URL RT_WORKER_API_KEY RT_WORKER_MODEL; do
            [[ ! -v $setting ]] || fail 'Private vision requires the bundled private planner and worker.'
        done
        ;;
    *) fail 'Set RT_PRIVATE_VISION to 0 or 1.' ;;
esac
case ${RT_WHISPER_VARIANT-small.en} in
    small.en|base.en) ;;
    *) fail 'Set RT_WHISPER_VARIANT to small.en or base.en.' ;;
esac
export RT_GATEWAY_STATE_DIR="${RT_GATEWAY_STATE_DIR-$state/tasks}"
export TMPDIR="$state" RT_GATEWAY_TOKEN_FILE="$state/gateway.token"
export RT_LLAMA_SERVER="$bin/llama-server" RT_GATEWAY_BIN="$bin/rt-gateway"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}
export LD_LIBRARY_PATH="$bin:/usr/local/cuda/lib64:/usr/local/nvidia/lib64:/usr/local/nvidia/lib"
clean=(env -i "PATH=$PATH" "HOME=$state" "TMPDIR=$state" LANG=C.UTF-8
       "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
cap=$("${clean[@]}" nvidia-smi --id="${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=compute_cap --format=csv,noheader,nounits) ||
    fail 'No usable NVIDIA device. Check the driver and CUDA_VISIBLE_DEVICES.'
[[ $cap == 9.0 ]] || fail 'This bundle requires a compute capability 9.0 GPU such as H200.'
for path in "$RT_LLAMA_SERVER" "$RT_GATEWAY_BIN"; do
    deps=$("${clean[@]}" ldd "$path") || fail "Cannot inspect $path."
    if [[ $deps == *'not found'* ]]; then
        printf '%s\n' "$deps" >&2
        fail "Unresolved dependencies for $path. Check the archive, CUDA runtime and NVIDIA driver."
    fi
done
[[ $deps == *libcudart.so.12* && $deps == *libcuda.so.1* ]] || fail 'Expected a CUDA 12 gateway binary.'

# Publish a new key without replacing an existing credential. Reuse the
# supervisor's checks on the file descriptor before any large downloads.
"${clean[@]}" "RT_GATEWAY_TOKEN_FILE=$RT_GATEWAY_TOKEN_FILE" python3.10 -I -B - "$scripts" <<'PY'
import os, secrets, sys, tempfile
sys.path.insert(0, sys.argv[1])
from supervisor import ConfigurationError, read_token

path = os.environ["RT_GATEWAY_TOKEN_FILE"]
if not os.path.lexists(path):
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(path)) as file:
        file.write(secrets.token_hex(32).encode("ascii") + b"\n")
        file.flush()
        try:
            os.link(file.name, path)
        except FileExistsError:
            pass
try:
    read_token()
except ConfigurationError as error:
    sys.exit(str(error))
PY

fresh=0
if [[ ! -e $voice && ! -L $voice ]]; then
    "${clean[@]}" python3.10 -I -B -c 'import venv, ensurepip' 2>/dev/null ||
        fail 'Provision python3.10-venv before creating the voice environment.'
    fresh=1
else
    private_dir "$voice"
fi
export RT_PIPER_PYTHON="$voice/bin/python"
nvidia="$voice/lib/python3.10/site-packages/nvidia"
libs="$nvidia/cudnn/lib:$nvidia/cublas/lib:$nvidia/cuda_nvrtc/lib"
printf -v expected 'export RT_PIPER_PYTHON=%q\nexport LD_LIBRARY_PATH=%q"${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"\n' \
    "$RT_PIPER_PYTHON" "$libs"

# Keep the same PID and flock while supervising both installers. Only the
# clean per-role environment reaches curl, pip and the CUDA validation probe.
exec /usr/bin/python3 -I -B - "$scripts" "$bundled" "$fresh" "$expected" "$libs" \
    "${clean[@]}" "RT_WHISPER_VARIANT=${RT_WHISPER_VARIANT-small.en}" "RT_PRIVATE_VISION=${RT_PRIVATE_VISION-0}" <<'PY'
import ctypes, os, shutil, signal, subprocess, sys, tempfile, time
from pathlib import Path

scripts, bundled, fresh, expected, libs, *clean, variant, vision = sys.argv[1:]
sys.path.insert(0, scripts)
from supervisor import shutdown

voice = Path(os.environ["RT_PIPER_PYTHON"]).parent.parent
state = voice.parent
interpreter = voice / "bin/python"
library_path = libs + ":" + os.environ["LD_LIBRARY_PATH"]
probe = """
import ctypes
from pathlib import Path
import onnxruntime as ort
from piper_tts import PiperConfig, PiperVoice

if "CUDAExecutionProvider" not in ort.get_available_providers():
    raise SystemExit("The installed voice environment has no ONNX CUDA provider.")
ctypes.CDLL(str(Path(ort.__file__).parent / "capi/libonnxruntime_providers_cuda.so"))
"""

def validate_voice():
    # Compare exports as data, never execute a cached environment file.
    path = voice / "voice.env"
    if (not os.access(interpreter, os.X_OK) or path.is_symlink() or not path.is_file()
            or path.stat().st_size != len(os.fsencode(expected)) or path.read_bytes() != os.fsencode(expected)):
        sys.exit("Incomplete or mismatched voice installation. Check voice.env and bin/python.")

stopping = 0
def stop(sig, _):
    # Never interrupt Popen between forking and recording the group leader.
    global stopping
    stopping = 128 + sig

for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
    signal.signal(sig, stop)
if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
    sys.exit("Linux installer supervision is unavailable.")

children = {}
def launch(role, command, **kwargs):
    if stopping:
        sys.exit(stopping)
    children[role] = subprocess.Popen(command, env={}, stdin=subprocess.DEVNULL, start_new_session=True, **kwargs)

# A successful verifier writes shell-quoted paths. Give it a private,
# unlinked file so no interrupted invocation can leave a sourceable file.
exports = tempfile.TemporaryFile(dir=state)
reserved = None
checking = ready = False
started = time.monotonic()
try:
    if fresh == "1":
        voice.mkdir(mode=0o700)
        reserved = os.open(voice, os.O_DIRECTORY | os.O_NOFOLLOW)
        print("Provisioning the pinned CUDA voice environment.", file=sys.stderr)
        launch("voice", [*clean, f"RT_VOICE_RESERVED_FD={reserved}", scripts + "/voice.sh", voice],
               pass_fds=(reserved,), stdout=subprocess.DEVNULL)
    else:
        validate_voice()
    ranges = int((Path(scripts) / "transfer.py").is_file())
    launch("models", [*clean, variant, vision, f"RT_MODEL_RANGES={ranges}",
                      scripts + "/models.sh", state / "models"], stdout=exports)
    while children:
        if stopping:
            sys.exit(stopping)
        for role, proc in list(children.items()):
            status = proc.poll()
            if status is None:
                continue
            if status:
                sys.exit(f"Failed to prepare {role} (status {status}).")
            del children[role]
            if role == "voice":
                validate_voice()
            else:
                if role == "voice-CUDA":
                    ready = True
                print(f"Ready: {role} after {time.monotonic() - started:.2f}s.", file=sys.stderr)
        if "voice" not in children and not checking:
            launch("voice-CUDA", [*clean, "LD_LIBRARY_PATH=" + library_path,
                                  interpreter, "-I", "-B", "-c", probe], stdout=subprocess.DEVNULL)
            checking = True
        if children:
            time.sleep(0.025)
finally:
    if children:
        shutdown(children)
    if reserved is not None:
        # Never remove a pre-existing venv or a replacement at the old path.
        if not ready and os.path.samestat(os.fstat(reserved), voice.lstat()):
            shutil.rmtree(voice)
        os.close(reserved)

if stopping:
    sys.exit(stopping)
exports.seek(0)
os.dup2(exports.fileno(), 0)
os.environ["LD_LIBRARY_PATH"] = library_path
os.execv("/bin/bash", ["/bin/bash", "-peuc", """
# Source only the successful verifier's private output, then close it.
source /dev/stdin
exec </dev/null
echo 'Launching inference. Confirm readiness with authenticated /v1/health.' >&2
if [[ $1 == 1 ]]; then
    exec /usr/bin/python3 -I -B "$2/supervisor.py" --verified-weights "${RT_WHISPER_VARIANT-small.en}"
fi
exec "$2/serve.sh"
""", "bootstrap", bundled, scripts])
PY
