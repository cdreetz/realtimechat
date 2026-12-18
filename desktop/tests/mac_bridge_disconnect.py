"""Exercise bridge loss during synthetic speech setup on a Mac, without a GPU.

Use python3 -IB tests/mac_bridge_disconnect.py APP.zip --sha256 DIGEST --clip place.pcm
with the trusted ZIP and fixed recording used by mac_voice_preview.py.
"""
from contextlib import closing
import json
import os
from pathlib import Path
import re
import secrets
import select
import signal
import socket
import subprocess
import sys
import tempfile
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_voice_preview as trial
from mac_voice_preview import acceptance, require


def owners(binaries, root):
    status, data = acceptance.run(["/usr/sbin/lsof", "-nP", "-t", "--", *binaries],
                                  root, timeout=4, capture="owners")
    require(status in (0, 1) and (status == 0) == bool(data), "Cannot check preview processes.")
    result = {}
    for value in set(data.splitlines()):
        require(re.fullmatch(rb"[1-9][0-9]{0,8}", value), "Unexpected PID.")
        pid = int(value)
        path = acceptance.executable_path(pid)
        if path in binaries:
            require(path not in result, "Duplicate preview process.")
            result[path] = pid
    return result


def check_exit(proc, paths, root, report):
    report["stage"] = "watch"
    active = owners(paths, root)
    require(len(active) == 3 and active[paths[0]] == proc.pid, "Expected the signed preview group.")
    with closing(select.kqueue()) as queue:
        changes = [select.kevent(pid, filter=select.KQ_FILTER_PROC, flags=select.KQ_EV_ADD,
                                fflags=select.KQ_NOTE_EXIT) for pid in active.values()]
        queue.control(changes, 0, 0)
        require(proc.poll() is None and all(acceptance.executable_path(pid) == path
                                            for path, pid in active.items()), "Process changed.")
        # End only the bridge we spawned. Do not send a signal to the app,
        # helper, process group or another installation.
        report["stage"] = "disconnect"
        start = monotonic()
        proc.terminate()
        exited = {}
        while len(exited) < len(active):
            left = 7 - (monotonic() - start)
            require(left > 0, "Retirement timed out.")
            events = queue.control(None, len(active), left)
            require(events, "Retirement timed out.")
            for event in events:
                require(event.fflags & select.KQ_NOTE_EXIT and event.ident in active.values(),
                        "Unexpected process event.")
                exited[event.ident] = round((monotonic() - start) * 1000, 2)
        require(proc.wait(timeout=2) == -signal.SIGTERM, "Bridge did not receive SIGTERM.")
        report.update(zip(("bridge_ms", "app_ms", "helper_ms"), (exited[active[p]] for p in paths)))
    report["stage"] = "cleanup"
    require(not owners(paths, root), "Test process remains.")


def run(args, report):
    require(sys.platform == "darwin" and re.fullmatch("[0-9a-f]{64}", args.sha256), "Invalid test host or digest.")
    pcm = trial.recording(args.clip)
    args.via_bridge = True
    args.preview = True  # Prevent the shared extractor from entering its live branch.
    with tempfile.TemporaryDirectory() as temporary, socket.socket() as listener:
        root = Path(temporary).resolve()
        env = dict(HOME=str(root), PATH="/usr/bin:/bin", RT_STATE_DIR=str(root / "tasks"), RT_FORECASTS="0")
        launcher, helper = trial.prepare(args, root, env, report)
        app = root / acceptance.NAME
        bridge = app / "Contents/Helpers/LaunchBridge"
        # Accept a single loopback connection without reading the request,
        # sending any model response or contacting an external service.
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        listener.settimeout(15)
        env.update(RT_REMOTE_MODEL="qwen", RT_REMOTE_PROFILE=trial.PROFILE,
                   RT_REMOTE_API_KEY=secrets.token_hex(32),
                   RT_REMOTE_BASE_URL=f"http://127.0.0.1:{listener.getsockname()[1]}/v1")
        report["stage"] = "voice_start"
        with tempfile.TemporaryFile(dir=root) as fixture:
            fixture.write(pcm)
            fixture.seek(0)
            proc = subprocess.Popen([bridge, "--voice-preview", app], cwd=root, env=env, stdin=fixture,
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        try:
            with listener.accept()[0]:
                check_exit(proc, [bridge, launcher, helper], root, report)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            acceptance.stop_extracted(app, root)
            proc.wait(timeout=3)
            raise


if __name__ == "__main__":
    parser = trial.Options(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--clip", required=True, type=Path)
    row = dict(stage="package", passed=False, live=False)
    try:
        run(parser.parse_args(), row)
        row.update(stage="passed", passed=True)
    except (Exception, KeyboardInterrupt) as error:
        row["error"] = type(error).__name__
    print(json.dumps(row))
    sys.exit(0 if row["passed"] else 1)
