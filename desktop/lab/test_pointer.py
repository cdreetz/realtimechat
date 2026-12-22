"""Exercise the foreground Voice Lab bridge with pipes only. No native events."""
from contextlib import ExitStack
from http.client import HTTPConnection
import os
from pathlib import Path
import runpy
import time
import unittest


bridge = runpy.run_path(str(Path(__file__).with_name("connect.py")))


class PointerBridge(unittest.TestCase):
    def setUp(self):
        cleanup = ExitStack()
        self.addCleanup(cleanup.close)
        read, write = os.pipe()
        acks = cleanup.enter_context(os.fdopen(read, "rb"))
        self.ack = cleanup.enter_context(os.fdopen(write, "wb", buffering=0))
        self.commands = []
        self.status = b"posted"
        self.stale = False
        endpoint = bridge["marker_endpoint"](cleanup, 48123, self, acks)
        _, port, self.key = endpoint.split(b".")
        self.port = int(port)

    def write(self, command):
        self.commands.append(command)
        fields = command.split()
        if fields[0] in (b"click", b"status", b"authorize"):
            stamp = b"0" if self.stale else fields[1]
            self.ack.write(stamp + b" " + self.status + b"\n")

    def flush(self):
        pass

    def send(self, body, path="/click", stamp=None, origin="http://127.0.0.1:48123"):
        stamp = stamp or time.time_ns() // 1000
        data = self.key + b" " + str(stamp).encode() + b" " + body
        conn = HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            conn.request("POST", path, body=data, headers={"Content-Type": "text/plain", "Origin": origin})
            reply = conn.getresponse()
            return reply.status, reply.read()
        finally:
            conn.close()

    def test_marker_and_click_are_distinct(self):
        self.assertEqual(self.send(b"1000 0", path="/mark"), (204, b""))
        self.assertEqual(self.commands, [b"1000 0\n"])
        stamp = time.time_ns() // 1000
        self.assertEqual(self.send(b"1000 0", stamp=stamp), (200, b"posted"))
        self.assertEqual(self.commands[-1], f"click {stamp} 1000 0\n".encode())
        self.assertEqual(self.send(b"1000 0", stamp=stamp), (200, b"click_expired"))
        self.assertEqual(len(self.commands), 2)
        self.status = b"accessibility_denied"
        self.assertEqual(self.send(b"status"), (200, self.status))
        self.assertEqual(self.send(b"authorize"), (200, self.status))
        self.stale = True
        self.assertEqual(self.send(b"100 50"), (200, b"helper_unavailable"))

    def test_rejects_invalid_requests_before_pipe(self):
        for command in (b"-1 0", b"1001 50", b"hide", b"1 2\n3 4"):
            self.assertEqual(self.send(command)[0], 403)
        self.assertEqual(self.send(b"status", path="/mark")[0], 403)
        self.assertEqual(self.send(b"authorize", path="/mark")[0], 403)
        self.assertEqual(self.send(b"1 2", origin="http://127.0.0.1:48124")[0], 403)
        self.assertEqual(self.send(b"1 2", stamp=time.time_ns() // 1000 - 400_000),
                         (200, b"click_expired"))
        self.key = b"0" * 64
        self.assertEqual(self.send(b"1 2")[0], 403)
        self.assertEqual(self.commands, [])


if __name__ == "__main__":
    unittest.main()
