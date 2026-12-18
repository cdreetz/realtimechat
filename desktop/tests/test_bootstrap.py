"""Linux-only bootstrap regressions. No GPU, package installation or network."""
import hashlib
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import tempfile
import time
import unittest


SOURCE = Path(__file__).resolve().parents[1] / "packaging/prime"

# Exercise the real voice.sh, models.sh, token handling and process groups.
# Only replace external tools in a disposable copy. A serial implementation
# cannot pass the rendezvous, regardless of relative process startup speeds.
TOOL = r'''#!/usr/bin/python3 -I
import os
from pathlib import Path
import shutil
import sys
import time

args = sys.argv[1:]
assert "OPENAI_API_KEY" not in os.environ
if args[:3] == ["-I", "-B", "-"]:
    os.execv("/usr/bin/python3", ["/usr/bin/python3", *args])  # token setup
assert "RT_GATEWAY_TOKEN_FILE" not in os.environ
home = Path.home()
state = home.parent if home.name == "voice" else home
mode = (state.parent / "mode").read_text()

def rendezvous(role, peer):
    tmp = state / (role + ".tmp")
    tmp.write_text(str(os.getpid()))
    tmp.rename(state / (role + ".pid"))
    deadline = time.monotonic() + 5
    while not (state / (peer + ".pid")).is_file():
        assert time.monotonic() < deadline, "installers did not overlap"
        time.sleep(.01)
    if mode == "voice-fail" and role == "voice":
        sys.exit(23)
    if mode == "hold" or (mode, role) in (("voice-fail", "models"), ("corrupt", "voice")):
        time.sleep(8)
        sys.exit(99)

if Path(sys.argv[0]).name == "curl":
    assert args[0] == "--disable" and "--fail-early" in args and "--no-buffer" in args
    assert args[args.index("--proto-redir")+1] == "=https"
    assert "--parallel" in args and args[args.index("--parallel-max")+1] == "3"
    assert args[args.index("--write-out")+1] == "%{filename_effective}\n"
    paths = [Path(args[i+1]) for i, arg in enumerate(args) if arg == "--output"]
    for path in paths:
        path.write_bytes(b"bad" if mode == "corrupt" else b"weights")
    rendezvous("models", "voice")
    if mode == "legacy":
        sys.exit(0)  # no transfer notices
    first = paths[0]
    if mode in ("overlap", "replace"):
        # Require a complete read of the first closed file while curl
        # still owns the rest. No assumptions about relative CPU speeds.
        import ctypes, select
        libc = ctypes.CDLL(None)
        events = libc.inotify_init1(os.O_CLOEXEC)
        assert events >= 0
        assert libc.inotify_add_watch(events, os.fsencode(first), 0x10) >= 0  # IN_CLOSE_NOWRITE
    print(first, flush=True)
    if mode in ("overlap", "replace"):
        assert select.select([events], [], [], 4)[0], "hashing waited for curl to finish"
        os.close(events)
        if mode == "replace":
            other = first.with_suffix(".swap")
            other.write_bytes(b"unverified")
            other.replace(first)
    if mode == "corrupt":
        # The SHA failure must kill this transfer immediately.
        time.sleep(8)
        sys.exit(99)
    if mode == "transfer-fail":
        sys.exit(12)
    if mode == "duplicate":
        print(first, flush=True)
    for path in paths[1:]:
        print(path, flush=True)
elif args[:3] == ["-I", "-m", "venv"]:
    assert Path(args[3]) == home
    (home / "bin").mkdir()
    shutil.copy(Path(sys.argv[0]), home / "bin/python")
    rendezvous("voice", "models")
elif args[:3] == ["-I", "-m", "pip"]:
    assert "--isolated" in args and "--only-binary=:all:" in args
elif args[:2] == ["-I", "-"]:
    assert "CUDAExecutionProvider" in sys.stdin.read()
elif args[:3] == ["-I", "-B", "-c"]:
    if "CUDAExecutionProvider" in args[3]:
        if mode == "cuda-fail":
            sys.exit(24)
        with (state / "validated").open("a") as output:
            output.write("v")
    else:
        assert args[3] == "import venv, ensurepip"
else:
    raise AssertionError("Unexpected installer command")
'''

SUPERVISOR = '''
if __name__ == "__main__":
    state = Path.home() / "rt"
    assert os.path.samefile(9, state)
    assert sys.argv[1] == "--verified-weights"
    assert profile_args(sys.argv[2], False, private_vision(sys.argv[2]))
    assert (state / "validated").is_file()
    assert Path(os.environ["RT_WHISPER_MODEL"]).read_bytes() == b"weights"
    (state / "launched").write_text(str(os.getpid()))
'''


class Bootstrap(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        bundle = Path(tmp.name) / "test bundle"
        tools = bundle / "tools"
        scripts = bundle / "packaging/prime"
        self.home = Path(tmp.name) / "test home"
        self.state = self.home / "rt"
        self.voice = self.state / "voice"
        self.boot = scripts / "bootstrap.sh"
        for folder in (self.home, scripts, tools, bundle / "bin"):
            folder.mkdir(parents=True)

        def put(path, text):
            path.write_text(text)
            path.chmod(0o700)

        # Pin the simulated tools even if the test host has real CUDA or pip.
        source = (SOURCE / "bootstrap.sh").read_text()
        source, count = re.subn(r"^export PATH=.*$", "export PATH=" + shlex.quote(str(tools)) +
                                ":/usr/bin:/bin", source, flags=re.M)
        self.assertEqual(count, 1)
        put(self.boot, source)
        for name in ("llama-server", "rt-gateway"):
            put(bundle / "bin" / name, "#!/bin/sh\nexit 1\n")
        put(tools / "nvidia-smi", "#!/bin/sh\necho 9.0\n")
        put(tools / "ldd", "#!/bin/sh\necho libcudart.so.12 libcuda.so.1\n")
        for tool in ("curl", "python3.10"):
            put(tools / tool, TOOL)
        put(scripts / "serve.sh", "#!/bin/sh\nexit 1\n")
        put(scripts / "voice.sh", (SOURCE / "voice.sh").read_text())
        models = (SOURCE / "models.sh").read_text()
        put(scripts / "models.sh", re.sub("[0-9a-f]{64}", hashlib.sha256(b"weights").hexdigest(), models))
        supervisor = (SOURCE / "supervisor.py").read_text().split('if __name__ == "__main__":')[0]
        put(scripts / "supervisor.py", supervisor + SUPERVISOR)

    def start(self, mode="normal", **settings):
        (self.home / "mode").write_text(mode)
        (self.state / "launched").unlink(missing_ok=True)
        env = dict(HOME=str(self.home), PATH="/usr/bin:/bin", OPENAI_API_KEY="synthetic-secret")
        proc = subprocess.Popen(["/bin/bash", self.boot], env=env | settings, start_new_session=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL)
        self.addCleanup(self.cleanup, proc)
        return proc

    @staticmethod
    def cleanup(proc):
        if proc.poll() is None:
            proc.terminate()
            proc.communicate(timeout=8)

    def finish(self, proc, *, success):
        out, err = proc.communicate(timeout=7)
        self.assertFalse(out)
        self.assertNotIn(b"synthetic-secret", err)
        self.assertEqual(proc.returncode == 0, success, err.decode())
        marker = self.state / "launched"
        if success:
            self.assertEqual(marker.read_text(), str(proc.pid))
        else:
            self.assertFalse(marker.exists())
        for pid in self.state.glob("*.pid"):
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid.read_text()), 0)
        self.assertFalse(list(self.state.glob(".models.*")))
        self.assertFalse(list((self.state / "models").glob(".rt-models.*")))
        return err

    def test_packaged_range_downloader_gets_pinned_sizes_and_requires_valid_hashes(self):
        # Keep the installer's environment, asynchronous digest checks and cleanup.
        # test_transfer.py separately exercises the actual downloader with a fake curl.
        self.boot.with_name("transfer.py").write_text(TOOL.split('if Path(sys.argv[0]).name == "curl":')[0] + '''
assert len(args) == 18
assert sorted(map(int, args[1::3])) == [4972, 63531379, 147964211, 836180256, 1834426016, 2497281664]
for name, url in zip(args[::3], args[2::3]):
    assert url.startswith("https://huggingface.co/") and url.endswith("/" + Path(name).stem + "?download=true")
    Path(name).write_bytes(b"bad" if mode == "corrupt" else b"weights")
rendezvous("models", "voice")
for name in args[::3]:
    print(name, flush=True)
if mode == "corrupt":
    time.sleep(8)
''')
        profile = dict(RT_PRIVATE_VISION="1", RT_WHISPER_VARIANT="base.en")
        err = self.finish(self.start("corrupt", **profile), success=False)
        self.assertIn(b"SHA-256 mismatch", err)
        self.assertFalse(list((self.state / "models").iterdir()))
        for pid in self.state.glob("*.pid"):
            pid.unlink()
        report = self.finish(self.start(**profile), success=True)
        self.assertIn(b"/6 checked before range worker exit", report)
        self.assertEqual(len(list((self.state / "models").iterdir())), 6)

    def test_overlap_then_reuse_verified_cache_and_token(self):
        report = self.finish(self.start("overlap", RT_PRIVATE_VISION="1"), success=True)
        self.assertRegex(report, rb"verification tail [0-9.]+s, [1-6]/6 checked before curl exit")
        self.assertEqual(len(list((self.state / "models").iterdir())), 6)
        key = (self.state / "gateway.token").read_bytes()
        self.assertRegex(key, rb"^[0-9a-f]{64}\n$")
        for name in ("voice", "models"):
            (self.state / (name + ".pid")).unlink()
        self.finish(self.start(), success=True)
        self.assertFalse(list(self.state.glob("*.pid")))
        self.assertEqual((self.state / "validated").read_text(), "vv")
        self.assertEqual((self.state / "gateway.token").read_bytes(), key)

    def test_transfer_errors_or_replacement_prevent_batch_publication(self):
        for mode, message in (("replace", b"changed after verification"),
                              ("transfer-fail", b"Model transfer failed"),
                              ("duplicate", b"Unexpected model transfer completion")):
            err = self.finish(self.start(mode), success=False)
            self.assertIn(message, err)
            self.assertFalse(list((self.state / "models").iterdir()))

    def test_missing_transfer_notices_still_require_every_digest(self):
        err = self.finish(self.start("legacy"), success=True)
        self.assertIn(b"0/4 checked before curl exit", err)
        self.assertEqual(len(list((self.state / "models").iterdir())), 4)

    def test_unverified_model_cancels_install_then_retry_succeeds(self):
        err = self.finish(self.start("corrupt"), success=False)
        self.assertIn(b"SHA-256 mismatch", err)
        self.assertFalse(self.voice.exists())
        self.assertFalse(list((self.state / "models").iterdir()))
        self.finish(self.start(), success=True)

    def test_failed_voice_reaps_download_and_removes_partials(self):
        err = self.finish(self.start("voice-fail"), success=False)
        self.assertIn(b"Failed to prepare voice", err)
        self.assertFalse(self.voice.exists())
        self.assertFalse(list((self.state / "models").iterdir()))

    def test_cuda_failure_rolls_back_only_a_new_install(self):
        self.finish(self.start("cuda-fail"), success=False)
        self.assertFalse(self.voice.exists())
        self.finish(self.start(), success=True)
        metadata = self.voice / "voice.env"
        before = metadata.read_bytes()
        self.finish(self.start("cuda-fail"), success=False)
        self.assertEqual(metadata.read_bytes(), before)

    def test_signal_to_bootstrap_pid_reaps_both_process_groups(self):
        for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            for pid in self.state.glob("*.pid"):
                pid.unlink()
            proc = self.start("hold")
            deadline = time.monotonic() + 5
            while len(list(self.state.glob("*.pid"))) != 2:
                self.assertIsNone(proc.poll())
                self.assertLess(time.monotonic(), deadline)
                time.sleep(.01)
            proc.send_signal(sig)
            self.finish(proc, success=False)
            self.assertEqual(proc.returncode, 128 + sig)
            self.assertFalse(self.voice.exists())
        self.finish(self.start(RT_WHISPER_VARIANT="base.en"), success=True)

    def test_invalid_inputs_and_unowned_install_are_never_replaced(self):
        for settings in (dict(RT_WHISPER_VARIANT="unknown"),
                         dict(RT_PRIVATE_VISION="1", RT_CHAT_MODEL="other")):
            self.finish(self.start(**settings), success=False)
        sentinel = self.home / "keep"
        sentinel.mkdir()
        self.voice.symlink_to(sentinel)
        self.finish(self.start(), success=False)
        self.assertTrue(self.voice.is_symlink())
        self.voice.unlink()
        self.voice.mkdir(mode=0o700)
        (self.voice / "keep").write_bytes(b"cached")
        self.finish(self.start(), success=False)
        self.assertEqual((self.voice / "keep").read_bytes(), b"cached")
        self.assertFalse(list(self.state.glob("*.pid")))


if __name__ == "__main__":
    unittest.main()
