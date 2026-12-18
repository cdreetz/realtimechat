"""Linux-only acquisition of pinned model ranges. The caller verifies each SHA-256."""
from collections import deque
import ctypes
import heapq
import os
import re
import select
import signal
import subprocess
import sys
import time


CHUNK = 16 << 20
WORKERS = 8
TIMEOUT = 25
OWNER = os.getpid()
LIBC = ctypes.CDLL(None)
stopped = False


def stop(*_):
    global stopped
    stopped = True


def parent_guard():
    # Single-threaded launcher. Also cover a forced kill of this process
    # between fork and registering the new child in the polling loop.
    if LIBC.prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != OWNER:  # PR_SET_PDEATHSIG
        os._exit(125)


class Target:
    def __init__(self, path, size, url):
        directory, name = os.path.split(path)
        if (not directory or len(os.fsencode(path)) > 1024 or not path.isprintable()
                or os.path.realpath(directory) != os.path.abspath(directory)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.part", name)
                or not re.fullmatch(r"[1-9][0-9]{0,9}", size) or int(size) > 8 << 30
                or len(url) > 2048 or not re.fullmatch(r"https://huggingface\.co/[A-Za-z0-9._~/?=&%-]+", url)):
            raise ValueError
        self.path, self.size, self.url = path, int(size), url
        self.left = (self.size + CHUNK - 1) // CHUNK
        self.fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
        self.identity = os.fstat(self.fd)

    def complete(self):
        self.left -= 1
        if not self.left:
            if (os.fstat(self.fd).st_size != self.size
                    or not os.path.samestat(self.identity, os.lstat(self.path))):
                raise ValueError
            os.close(self.fd)
            self.fd = None
            line = os.fsencode(self.path) + b"\n"
            if os.write(1, line) != len(line):
                raise OSError

    def abort(self):
        if self.fd is not None:
            os.close(self.fd)
            try:
                if os.path.samestat(self.identity, os.lstat(self.path)):
                    os.unlink(self.path)
            except FileNotFoundError:
                pass


class Range:
    def __init__(self, target, offset, attempt):
        self.target, self.offset, self.attempt = target, offset, attempt
        self.end = min(offset + CHUNK, target.size)
        self.pos = offset
        self.header = bytearray()
        self.remaining = 65536
        self.deadline = time.monotonic() + TIMEOUT
        self.proc = subprocess.Popen([
            "curl", "--disable", "--silent", "--location", "--globoff", "--proto", "=https",
            "--proto-redir", "=https", "--noproxy", "*", "--max-redirs", "5",
            "--connect-timeout", "5", "--max-time", str(TIMEOUT), "--include",
            "--range", f"{offset}-{self.end - 1}", "--max-filesize", str(self.end - offset),
            "--url", target.url,
        ], env={"PATH": os.environ["PATH"]}, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, preexec_fn=parent_guard)

    def read(self):
        block = os.read(self.proc.stdout.fileno(), 256 << 10)
        if not block:
            return self.pos == self.end and self.proc.wait(timeout=.25) == 0
        if self.header is not None:
            self.header.extend(block)
            while True:
                end = self.header.find(b"\r\n\r\n")
                if end < 0:
                    return None if len(self.header) <= self.remaining else False
                self.remaining -= end + 4
                lines = bytes(self.header[:end]).split(b"\r\n")
                del self.header[:end + 4]
                status = re.fullmatch(rb"HTTP/(?:1\.[01]|2|3) (\d{3})(?: .*)?", lines[0])
                if self.remaining < 0 or not status:
                    return False
                if status[1] in (b"301", b"302", b"303", b"307", b"308"):
                    continue  # Ignore metadata, including ranges, on redirects.
                if status[1] != b"206" or any(b":" not in line for line in lines[1:]):
                    return False
                fields = {}
                for line in lines[1:]:
                    key, value = line.split(b":", 1)
                    fields.setdefault(key.strip().lower(), []).append(value.strip())
                expected = f"bytes {self.offset}-{self.end - 1}/{self.target.size}".encode()
                if (fields.get(b"content-range") != [expected]
                        or fields.get(b"content-length", []) not in ([], [str(self.end - self.offset).encode()])
                        or fields.get(b"content-encoding", []) not in ([], [b"identity"])):
                    return False
                block, self.header = self.header, None
                break
        if self.pos + len(block) > self.end:
            return False
        if block:
            if os.pwrite(self.target.fd, block, self.pos) != len(block):
                raise OSError
            self.pos += len(block)
        return None

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.stdout.close()
        self.proc.wait(timeout=1)


def transfer(targets):
    work = deque((target, offset, 0) for offset in range(0, max(t.size for t in targets), CHUNK)
                 for target in targets if offset < target.size)
    active, retries = {}, []
    poll = select.poll()
    poll.register(1, 0)  # POLLERR when the verifier stops reading, even between completions.
    deadline = time.monotonic() + 300
    try:
        while work or active or retries:
            now = time.monotonic()
            if stopped or now >= deadline:
                raise OSError
            while retries and retries[0][0] <= now:
                work.appendleft(heapq.heappop(retries)[2])
            while work and len(active) < WORKERS and not stopped:
                job = Range(*work.popleft())
                fd = job.proc.stdout.fileno()
                active[fd] = job
                poll.register(fd, select.POLLIN)
            ready = dict(poll.poll(100))
            if 1 in ready or stopped:
                raise OSError
            now = time.monotonic()
            for fd, job in list(active.items()):
                if now < job.deadline:
                    if fd not in ready:
                        continue
                    try:
                        ok = job.read()
                    except subprocess.TimeoutExpired:
                        ok = False
                    if ok is None:
                        continue
                else:
                    ok = False
                poll.unregister(fd)
                job.close()
                del active[fd]
                if ok:
                    job.target.complete()
                elif job.attempt < 2:
                    retry = (job.target, job.offset, job.attempt + 1)
                    heapq.heappush(retries, (now + .2 * (job.attempt + 1), job.proc.pid, retry))
                else:
                    raise OSError
    finally:
        for job in active.values():
            job.close()


def main(args):
    if not 0 < len(args) <= 24 or len(args) % 3:
        raise ValueError
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(sig, stop)
    targets = []
    try:
        for index in range(0, len(args), 3):
            targets.append(Target(*args[index:index + 3]))
        transfer(targets)
    finally:
        for target in targets:
            target.abort()


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Exception:
        sys.exit("Could not transfer the pinned model ranges.")
