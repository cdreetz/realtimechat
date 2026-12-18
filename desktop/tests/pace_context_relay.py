"""One authenticated, single-utterance loopback relay for pace_context.

No HTTP forwarding. Only the exact transcription WebSocket can reach the
selected ASR server. The helper never receives the real gateway secret.
"""
import asyncio
from email.parser import BytesHeaderParser
import json
from pathlib import Path
import re
import secrets
from time import monotonic

from websockets.frames import OP_BINARY, OP_CLOSE, OP_PING, OP_PONG, OP_TEXT
from websockets.legacy.framing import Frame
from websockets.utils import accept_key

import asr_mid as mid


ASR = "/v1/realtime?intent=transcription"
MODEL = "loopback"
UPDATE = {"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
    "format": {"type": "audio/pcm", "rate": 24000},
    "transcription": {"model": "asr"}, "turn_detection": None}}}}
COMMIT = {"type": "input_audio_buffer.commit", "segment": 1}
SSE = (b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n"
       b'data: {"choices":[{"delta":{"content":"OK."},"finish_reason":"stop"}]}\n\n'
       b'data: [DONE]\n\n')


def require(valid):
    if not valid:
        raise ValueError("invalid test boundary")


def verify_settings(settings, port, wide, digest):
    require(settings.get(b"RT_GATEWAY_PORT", b"9041") == str(port).encode()
            and settings.get(b"RT_ASR_PARTIAL_CONTEXT") == (b"wide" if wide else None)
            and digest == mid.MODEL)


def listener(pid, port):
    """Bind the selected PID to its actual IPv4 loopback listener."""
    proc = Path("/proc") / str(pid)
    rows = (proc / "net/tcp").read_text().splitlines()[1:]
    inodes = [row.split()[9] for row in rows if row.split()[1] == f"0100007F:{port:04X}"
              and row.split()[3] == "0A"]
    require(len(inodes) == 1)
    for path in (proc / "fd").iterdir():
        try:
            if str(path.readlink()) == "socket:[" + inodes[0] + "]":
                return inodes[0]
        except FileNotFoundError:
            continue
    raise ValueError("listener changed")


def identity(pid, port, wide):
    proc = Path("/proc") / str(pid)
    inode = listener(pid, port)
    selected = {b"RT_GATEWAY_PORT", b"RT_WHISPER_MODEL", b"RT_ASR_PARTIAL_CONTEXT"}
    settings = {}
    for entry in (proc / "environ").read_bytes().split(b"\x00"):
        name, _, value = entry.partition(b"=")
        if name in selected:
            require(name not in settings)
            settings[name] = value
    path = Path(settings[b"RT_WHISPER_MODEL"].decode())
    if not path.is_absolute():
        path = proc / "cwd" / path
    verify_settings(settings, port, wide, mid.file_hash(path))
    return inode, mid.file_hash(proc / "exe")


async def headers(stream):
    head = await stream.readuntil(b"\r\n\r\n")
    line, rest = head.split(b"\r\n", 1)
    return line.decode("ascii"), BytesHeaderParser().parsebytes(rest)


class Relay:
    def __init__(self, port, token):
        require(re.fullmatch(r"[!-~]{16,4096}", token))
        self.port, self.token = port, token
        self.key = secrets.token_hex(24)
        self.handlers = set()
        self.rejected = False
        self.opened = self.configured = False
        self.planner_calls = 0
        self.pcm = bytearray()
        self.first_pcm = self.commit = self.final = None
        self.partials = []

    def observe(self, frame, upstream, now):
        require(frame.fin)
        if frame.opcode in (OP_PING, OP_PONG, OP_CLOSE):
            return
        if upstream and frame.opcode == OP_BINARY:
            require(self.configured and self.commit is None and frame.data and len(frame.data) % 960 == 0
                    and len(self.pcm) + len(frame.data) <= 12 * 48000)
            self.first_pcm = self.first_pcm or now
            self.pcm.extend(frame.data)
            return
        require(frame.opcode == OP_TEXT)
        event = json.loads(frame.data)
        if upstream:
            if not self.configured:
                require(event == UPDATE)
                self.configured = True
            else:
                require(event == COMMIT and self.pcm and self.commit is None)
                self.commit = now
        else:
            require(self.pcm and self.final is None and event.get("type") == "transcript"
                    and event.get("segment") == 1 and type(event.get("final")) is bool
                    and isinstance(event.get("text"), str))
            if event["final"]:
                require(self.commit is not None)
                self.final = now, event["text"]
            else:
                self.partials.append((now, event["text"]))

    async def pump(self, reader, writer, upstream):
        while True:
            frame = await Frame.read(reader.readexactly, mask=upstream, max_size=32768)
            self.observe(frame, upstream, monotonic())
            frame.write(writer.write, mask=upstream)
            await writer.drain()
            if frame.opcode == OP_CLOSE:
                return

    async def bridge(self, reader, writer, key):
        # Never follow redirects or forward an arbitrary header or URL.
        require(re.fullmatch(r"[A-Za-z0-9+/]{22}==", key))
        source, dest = await asyncio.open_connection("127.0.0.1", self.port)
        jobs = []
        try:
            dest.write((f"GET {ASR} HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
                        f"Authorization: Bearer {self.token}\r\nUpgrade: websocket\r\n"
                        f"Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: {key}\r\n\r\n").encode())
            await dest.drain()
            line, reply = await headers(source)
            accepted = accept_key(key)
            require(line.startswith("HTTP/1.1 101 ") and reply["Sec-WebSocket-Accept"] == accepted
                    and "Sec-WebSocket-Extensions" not in reply)
            writer.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                          f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accepted}\r\n\r\n").encode())
            await writer.drain()
            jobs = [asyncio.create_task(self.pump(reader, dest, True)),
                    asyncio.create_task(self.pump(source, writer, False))]
            await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
        finally:
            dest.close()
            for job in jobs:
                job.cancel()
            for result in await asyncio.gather(*jobs, return_exceptions=True):
                if isinstance(result, Exception) and not isinstance(result, (ConnectionError, asyncio.IncompleteReadError)):
                    self.rejected = True

    async def serve(self, reader, writer):
        task = asyncio.current_task()
        self.handlers.add(task)
        try:
            request, fields = await headers(reader)
            require(fields.get_all("Authorization") == ["Bearer " + self.key])
            if request == "POST /v1/chat/completions HTTP/1.1":
                n = int(fields["Content-Length"])
                require(0 < n <= 131072)
                body = json.loads(await reader.readexactly(n))
                require(body["model"] == MODEL and body["stream"] is True)
                self.planner_calls += 1
                writer.write(SSE)
                await writer.drain()
                return
            require(request == f"GET {ASR} HTTP/1.1" and not self.opened
                    and fields["Upgrade"].lower() == "websocket")
            self.opened = True
            await self.bridge(reader, writer, fields["Sec-WebSocket-Key"])
        except (ConnectionError, asyncio.IncompleteReadError):
            pass  # A speculative request or ASR input may be cancelled.
        except Exception:
            self.rejected = True
        finally:
            writer.close()
            self.handlers.discard(task)

    async def finish(self):
        tasks = list(self.handlers)
        if tasks:
            await asyncio.wait_for(asyncio.gather(*tasks), 2)
        require(not self.rejected and self.configured and self.pcm)
