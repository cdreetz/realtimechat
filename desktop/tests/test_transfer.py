"""Linux, offline. From desktop run python3 -IB tests/test_transfer.py."""
import json
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time
import unittest


TRANSFER = Path(__file__).resolve().parents[1] / "packaging/prime/transfer.py"
CHUNK = 16 * 1024 * 1024
BASE = "https://huggingface.co/example/fixture/resolve/main/"

# Only this executable is on PATH. Write HTTP bytes to the real CLI's curl
# pipe, including a redirect whose private Location must never reach logs.
CURL = r'''#!/usr/bin/python3 -I
import json, os, signal, sys
from pathlib import Path
from urllib.parse import urlsplit

args = sys.argv[1:]
def option(key):
    return args[args.index(key) + 1]

root = Path(__file__).parent
case, sizes = json.loads((root / "fixture").read_text())
assert args[0] == "--disable" and "--include" in args and "--location" in args
assert option("--proto") == option("--proto-redir") == "=https"
assert not {"OPENAI_API_KEY", "RT_REMOTE_TOKEN", "HTTPS_PROXY"} & os.environ.keys()
url = option("--url")
name = Path(urlsplit(url).path).name
total = sizes[name]
start, end = map(int, option("--range").split("-"))
size = end - start + 1
assert start % (16 << 20) == 0 and end == min(start + (16 << 20), total) - 1
assert int(option("--max-filesize")) == size and size > 0
log = root / (name + "." + str(start))
with log.open("a") as f:
    print(os.getpid(), file=f)
attempt = len(log.read_text().splitlines())
print("PRIVATE_CURL_DIAGNOSTIC", url, file=sys.stderr, flush=True)
if case == "blocked" or (case == "reorder" and name == "large.gguf" and not start):
    signal.alarm(8)
    with (root / "gate").open("rb") as gate:
        assert gate.read(1) == b"!"

span = f"bytes {start}-{end}/{total}"
status = "206"
if case == "offset":
    span = f"bytes {start+1}-{end+1}/{total}"
if case == "wrong-total":
    span = f"bytes {start}-{end}/{total+1}"
if case == "ignored":
    status = "200"
if case == "retry" and attempt == 1:
    sys.exit(56)
body = sys.stdout.buffer
body.write(b"HTTP/1.1 302 Found\r\nLocation: https://cdn.invalid/PRIVATE_REDIRECT\r\n"
           b"Content-Length: 0\r\n\r\n")
body.write(f"HTTP/2 {status}\r\nCoNtEnT-RaNgE: {span}\r\n".encode())
if case == "duplicate":
    body.write(f"Content-Range: {span}\r\n".encode())
body.write(f"content-length: {size}\r\n\r\n".encode())
if case == "truncated":
    size -= 1
if case == "retry" and attempt == 2:
    body.write(b"?" * size)
    body.flush()
    sys.exit(18)  # even a complete body requires a clean curl exit
block = (b"B" if start else b"A") * 65536
while size:
    written = body.write(block[:size])
    size -= written
'''


class Transfer(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stage = self.root / ".rt-models.test"
        self.stage.mkdir(mode=0o700)
        curl = self.root / "curl"
        curl.write_text(CURL)
        curl.chmod(0o700)
        os.mkfifo(self.root / "gate")

    def output(self, name):
        return self.stage / (name + ".part")

    def launch(self, case, sizes, base=BASE):
        (self.root / "fixture").write_text(json.dumps([case, sizes]))
        command = [sys.executable, "-IB", str(TRANSFER)]
        for name, size in sizes.items():
            command.extend([str(self.output(name)), str(size), base + name + "?download=true"])
        env = dict(PATH=str(self.root), OPENAI_API_KEY="PRIVATE_KEY", RT_REMOTE_TOKEN="PRIVATE_TOKEN",
                   HTTPS_PROXY="https://proxy.invalid/PRIVATE_PROXY")
        child = subprocess.Popen(command, env=env, cwd=self.root, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE, start_new_session=True)

        def cleanup():
            if child.stdout.closed and child.stderr.closed:
                return
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            child.communicate(timeout=2)

        self.addCleanup(cleanup)
        return child

    def finish(self, child, success, timeout=6):
        out, err = child.communicate(timeout=timeout)
        for forbidden in (b"PRIVATE_", b"huggingface.co", b"Traceback"):
            self.assertNotIn(forbidden, out + err)
        if success:
            self.assertEqual(child.returncode, 0, err)
        else:
            self.assertNotEqual(child.returncode, 0)
            self.assertEqual(out, b"")
        return out

    def attempts(self, name, start=0):
        return (self.root / f"{name}.{start}").read_text().splitlines()

    def wait_for(self, condition):
        deadline = time.monotonic() + 4
        while not condition():
            self.assertLess(time.monotonic(), deadline, "fixture rendezvous timed out")
            time.sleep(.01)

    def test_tail_written_before_first_chunk_and_other_asset_flushed(self):
        large = self.output("large.gguf")
        small = self.output("voice.json")
        child = self.launch("reorder", {"large.gguf": CHUNK + 31, "voice.json": 71})
        # No timing guess. curl for chunk zero cannot send any bytes until
        # we see *both* the other asset's notice and the placed tail bytes.
        self.assertTrue(select.select([child.stdout], [], [], 4)[0])
        self.assertEqual(os.read(child.stdout.fileno(), 4096), os.fsencode(small) + b"\n")
        self.assertEqual(small.read_bytes(), b"A" * 71)
        self.wait_for(large.exists)
        with large.open("rb") as f:
            self.wait_for(lambda: os.pread(f.fileno(), 31, CHUNK) == b"B" * 31)
            self.assertNotEqual(os.pread(f.fileno(), 1, 0), b"A")
        gate = os.open(self.root / "gate", os.O_RDWR | os.O_NONBLOCK)
        self.addCleanup(os.close, gate)
        os.write(gate, b"!")
        self.assertEqual(self.finish(child, True), os.fsencode(large) + b"\n")
        self.assertEqual(large.stat().st_size, CHUNK + 31)
        with large.open("rb") as f:
            block = b"A" * 65536
            for _ in range(CHUNK // len(block)):
                self.assertTrue(f.read(len(block)) == block)
            self.assertEqual(f.read(), b"B" * 31)
        self.assertEqual(len(self.attempts("large.gguf", CHUNK)), 1)
        self.assertEqual(len(self.attempts("large.gguf")), 1)

    def test_retry_does_not_publish_failed_body_or_duplicate_a_notice(self):
        child = self.launch("retry", {"small.bin": 41})
        path = self.output("small.bin")
        self.assertEqual(self.finish(child, True), os.fsencode(path) + b"\n")
        self.assertEqual(len(self.attempts("small.bin")), 3)
        self.assertEqual(path.read_bytes(), b"A" * 41)

    def test_bad_ranges_and_short_body_never_complete(self):
        for case in ("offset", "wrong-total", "ignored", "duplicate", "truncated"):
            with self.subTest(case=case):
                self.finish(self.launch(case, {case: 37}), False)
                self.assertIn(len(self.attempts(case)), range(1, 4))
                self.assertFalse(self.output(case).exists())

    def test_cancellation_reaps_the_shared_eight_workers_and_discards_partials(self):
        # Nine jobs across eight assets, all waiting at the gate before any
        # response bytes. The large asset must not monopolize the first wave.
        sizes = {"large.gguf": CHUNK + 31, **{f"{i}.bin": 37 for i in range(7)}}
        child = self.launch("blocked", sizes)
        logs = [self.root / f"{name}.0" for name in sizes]
        self.wait_for(lambda: all(p.exists() and p.stat().st_size for p in logs))
        pids = {int(p.read_text()) for p in logs}
        self.assertEqual(len(pids), 8)
        self.assertFalse((self.root / f"large.gguf.{CHUNK}").exists())
        child.terminate()
        self.finish(child, False, timeout=3)
        self.assertFalse(any(self.stage.iterdir()))
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)

    def test_verifier_disappears_while_worker_is_blocked(self):
        child = self.launch("blocked", {"slow.bin": 11})
        log = self.root / "slow.bin.0"
        self.wait_for(lambda: log.exists() and log.stat().st_size)
        child.stdout.close()
        self.assertNotEqual(child.wait(timeout=3), 0)
        self.assertFalse(any(self.stage.iterdir()))
        with self.assertRaises(ProcessLookupError):
            os.kill(int(log.read_text()), 0)

    def test_existing_file_or_symlink_and_untrusted_origin_refused_before_curl(self):
        old = self.output("old")
        old.write_bytes(b"keep")
        link = self.output("link")
        link.symlink_to(old)
        for name, base in (("old", BASE), ("link", BASE), ("unsafe", "https://huggingface.co.invalid/")):
            with self.subTest(name=name):
                self.finish(self.launch("normal", {name: 37}, base), False)
                self.assertFalse((self.root / f"{name}.0").exists())
                self.assertTrue(link.is_symlink())
                self.assertEqual(old.read_bytes(), b"keep")


if __name__ == "__main__":
    unittest.main()
