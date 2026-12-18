"""Private-server client acceptance. Real preview helper, synthetic loopback peers only.

From desktop/: python3 tests/remote.py target/release/realtime-desktop
"""
import asyncio
from collections import Counter
from email.parser import BytesHeaderParser
import json
import math
from pathlib import Path
import struct
import sys
import tempfile

import websockets
from websockets.frames import OP_BINARY, OP_CLOSE, OP_PING, OP_PONG, OP_TEXT
from websockets.legacy.framing import Frame
from websockets.utils import accept_key


TOKEN = "private-loopback-test-token"
AMBIENT = "unrelated-ambient-test-token"
MODEL = "fixture/chat-v2:fast"
OBJECTIVE = "Prepare a background-only note."
QUESTION = "What color is snow?"
SECOND = "What color is grass?"
TONE = struct.pack("<480h", *(int(5000 * math.sin(2 * math.pi * i / 60)) for i in range(480)))
QUIET = bytes(960)


def clean(raw):
    assert TOKEN.encode() not in raw and AMBIENT.encode() not in raw, "credential outside authorization"


class Peer:
    """One speech socket. Queue inbound packets so the test controls completion order."""

    def __init__(self, writer):
        self.writer = writer
        self.inbox = asyncio.Queue()
        self.closed = asyncio.Event()
        self.ping = asyncio.Event()
        self.audio = asyncio.Event()
        self.blackhole = False

    async def read(self, reader):
        try:
            while True:
                frame = await Frame.read(reader.readexactly, mask=True, max_size=32768)
                if frame.opcode == OP_CLOSE:
                    return
                if frame.opcode == OP_PING:
                    assert frame.fin and len(frame.data) == 8
                    if not self.blackhole:
                        Frame(True, OP_PONG, frame.data).write(self.writer.write, mask=False)
                        await self.writer.drain()
                    self.ping.set()
                    continue
                assert frame.fin and frame.opcode in (OP_BINARY, OP_TEXT)
                clean(frame.data)
                if frame.opcode == OP_BINARY:
                    self.audio.set()
                self.inbox.put_nowait(frame.data if frame.opcode == OP_BINARY else json.loads(frame.data))
        finally:
            self.closed.set()

    async def send(self, data):
        binary = isinstance(data, bytes)
        body = data if binary else json.dumps(data).encode()
        frame = Frame(True, OP_BINARY if binary else OP_TEXT, body)
        frame.write(self.writer.write, mask=False)
        await self.writer.drain()

    async def next(self):
        return await asyncio.wait_for(self.inbox.get(), 3)

    async def commit(self, segment):
        parts = []
        while isinstance(frame := await self.next(), bytes):
            assert frame and len(frame) % len(TONE) == 0
            parts.append(frame)
        assert frame == {"type": "input_audio_buffer.commit", "segment": segment}
        samples = b"".join(parts)
        assert TONE * 6 in samples and samples.endswith(QUIET * 20), "wrong PCM or early commit"
        return samples

    async def transcript(self, text, final=False, segment=1):
        await self.send({"type": "transcript", "text": text, "final": final, "segment": segment})


class Gateway:
    """HTTP and both upgraded speech channels share one origin and credential."""

    def __init__(self):
        self.asr = asyncio.Queue()
        self.asr_attempts = 0
        self.deny_asr = False
        self.voice = asyncio.Queue()
        self.finish_stream = asyncio.Event()
        self.calls = Counter()
        self.failures = []
        self.peers = []

    async def serve(self, reader, writer):
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
            line, rest = raw.split(b"\r\n", 1)
            method, path, _ = line.decode().split()
            headers = BytesHeaderParser().parsebytes(rest)
            assert headers.get_all("Authorization") == ["Bearer " + TOKEN], "incorrect server credential"
            assert raw.count(TOKEN.encode()) == 1 and AMBIENT.encode() not in raw
            assert "Origin" not in headers
            if method == "POST":
                assert path == "/v1/chat/completions"
                data = await reader.readexactly(int(headers["Content-Length"]))
                clean(data)
                await self.chat(writer, json.loads(data))
            else:
                assert method == "GET" and headers["Upgrade"].lower() == "websocket"
                queue = {"/v1/realtime?intent=transcription": self.asr,
                         "/v1/realtime?model=voice": self.voice}[path]
                if queue is self.asr:
                    self.asr_attempts += 1
                    if self.deny_asr:
                        writer.write(b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n")
                        await writer.drain()
                        return
                key = accept_key(headers["Sec-WebSocket-Key"])
                writer.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                              "Connection: Upgrade\r\nSec-WebSocket-Accept: " + key + "\r\n\r\n").encode())
                await writer.drain()
                peer = Peer(writer)
                self.peers.append(peer)
                queue.put_nowait(peer)
                await peer.read(reader)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass  # Superseded audio sockets may be reset without a close frame.
        except Exception as error:
            self.failures.append(error)
        finally:
            writer.close()

    async def chat(self, writer, body):
        assert body["model"] == MODEL
        messages = body["messages"]
        if body["stream"]:
            assert OBJECTIVE not in str(messages) and "tools" not in body
            question = messages[-1]["content"]
            self.calls[question] += 1
            color, finish = {QUESTION: ("Snow ", "is white."), SECOND: ("Grass ", "is green.")}[question]
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            for text, reason in ((color, None), (finish, "stop")):
                choice = {"delta": {"content": text}, "finish_reason": reason}
                writer.write(("data: " + json.dumps({"choices": [choice]}) + "\n\n").encode())
                await writer.drain()
                if not reason and question == QUESTION:
                    # A buffering client would deadlock waiting for the final.
                    await self.finish_stream.wait()
            writer.write(b"data: [DONE]\n\n")
        else:
            assert "tools" not in body and QUESTION not in str(messages)
            assert messages[1]["content"] == OBJECTIVE and len(messages) in (2, 4)
            review = len(messages) == 4
            if review:
                assert messages[2]["content"] == "Private draft"
            self.calls["review" if review else "draft"] += 1
            text = "Reviewed result" if review else "Private draft"
            data = json.dumps({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}).encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n\r\n" + data)
        await writer.drain()

    async def recognizer(self):
        peer = await asyncio.wait_for(self.asr.get(), 3)
        update = await peer.next()
        assert update["type"] == "session.update" and update["session"]["type"] == "transcription"
        settings = update["session"]["audio"]["input"]
        assert settings["turn_detection"] is None and settings["transcription"]["model"] == "asr"
        assert settings["format"] == {"type": "audio/pcm", "rate": 24000}
        return peer

    async def speaker(self, expected):
        peer = await asyncio.wait_for(self.voice.get(), 3)
        assert await peer.next() == {"type": "speak", "text": expected}
        return peer


class Panel:
    def __init__(self, ws, gateway):
        self.ws, self.gateway = ws, gateway

    async def send(self, **event):
        await self.ws.send(json.dumps(event))

    async def receive(self):
        raw = await asyncio.wait_for(self.ws.recv(), 4)
        clean(raw if isinstance(raw, bytes) else raw.encode())
        return {"type": "pcm", "data": raw} if isinstance(raw, bytes) else json.loads(raw)

    async def expect(self, kind, **fields):
        while True:
            event = await self.receive()
            if event["type"] == kind and fields.items() <= event.items():
                return event
            if event["type"] == kind == "reply" and not event["final"] and fields.get("final"):
                assert "text" not in fields or fields["text"].startswith(event["text"])
                continue
            # Never skip an unexpected transcript, reply, action, PCM or mic
            # transition while waiting for an unrelated event.
            assert event["type"] in ("metric", "preview", "state", "tasks", "clear_audio"), (
                "unexpected " + event["type"] + " while waiting for " + kind)

    async def start(self):
        await self.send(type="mic", enabled=True)
        await self.expect("mic", enabled=True)
        return await self.gateway.recognizer()

    async def onset(self, peer):
        peer.audio.clear()
        for _ in range(6):
            await self.ws.send(TONE)
        await self.expect("state", state="hearing")
        # The controller can report hearing before its speech worker sends
        # any PCM. A real ASR cannot produce a hypothesis before that packet.
        await asyncio.wait_for(peer.audio.wait(), 2)

    async def commit(self, peer, segment=1):
        for _ in range(30):
            await self.ws.send(QUIET)
        return await peer.commit(segment)

    async def stop(self, *peers):
        await self.send(type="stop")
        await self.stopped(*peers)

    async def stopped(self, *peers, spoken_stop=None):
        event = await self.expect("mic", enabled=False)
        if spoken_stop is None:
            assert "reason" not in event and "phrase" not in event
        else:
            assert event["reason"] == "spoken_stop" and event["phrase"] == spoken_stop
        await self.expect("clear_audio")
        await self.expect("state", state="idle")
        for peer in peers:
            await asyncio.wait_for(peer.closed.wait(), 2)


async def streaming(ui, gateway):
    await ui.send(type="tts", enabled=True)
    asr = await ui.start()
    await ui.onset(asr)
    # Two replacements, then an entirely different final. Concatenating
    # deltas would send a corrupted prompt to the planner.
    for partial in ("Who", "When"):
        await asr.transcript(partial)
        await ui.expect("transcript", text=partial, final=False)
    await ui.commit(asr)
    await asr.transcript(QUESTION, True)
    await ui.expect("transcript", text=QUESTION, final=True)
    await ui.expect("reply", text="Snow ", final=False)
    # Both worker passes must finish even though the foreground is mid-SSE.
    await ui.send(type="task", op="submit", objective=OBJECTIVE)
    while True:
        items = (await ui.expect("tasks"))["items"]
        if not items:
            continue
        assert len(items) == 1 and items[0]["objective"] == OBJECTIVE
        if items[0]["status"] == "done":
            assert items[0]["output"] == "Reviewed result"
            break
        assert items[0]["status"] in ("queued", "running")
    gateway.finish_stream.set()
    await ui.expect("reply", text="Snow is white.", final=True)
    voice = await gateway.speaker("Snow is white.")
    await voice.send(b"\x10\x00" * 480)
    await ui.expect("pcm", data=b"\x10\x00" * 480)
    # Leave the voice reply open. Stop must cancel both provider sockets.
    await ui.stop(asr, voice)

    await ui.send(type="text", text=SECOND, final=True)
    await ui.expect("transcript", text=SECOND, final=True)
    await ui.expect("reply", text="Grass is green.", final=True)
    voice = await gateway.speaker("Grass is green.")
    for marker in (b"\x20\x00", b"\x30\x00"):
        await voice.send(marker * 480)
        await ui.expect("pcm", data=marker * 480)
    await voice.send({"type": "done"})
    await ui.send(type="tts", enabled=False)
    await asyncio.wait_for(voice.closed.wait(), 2)


async def spoken_stop(ui):
    # All three finals interrupt the foreground. Only a spoken Stop may
    # shut down the microphone. Reuse one socket until that happens.
    peer = await ui.start()
    for segment, text in enumerate(("", "Work in the background on " + OBJECTIVE), 1):
        await ui.onset(peer)
        await ui.commit(peer, segment)
        await peer.transcript(text, True, segment)
        await ui.expect("transcript", text=text, final=True)
        await ui.expect("state", state="listening")
    while True:
        items = (await ui.expect("tasks"))["items"]
        assert len(items) == 2 and items[-1]["objective"] == OBJECTIVE
        if items[-1]["status"] == "done":
            assert items[-1]["output"] == "Reviewed result"
            break
        assert items[-1]["status"] in ("queued", "running")

    await ui.onset(peer)
    await ui.commit(peer, 3)
    await peer.transcript("Stop!", True, 3)
    await ui.expect("transcript", text="Stop!", final=True)
    await ui.stopped(peer, spoken_stop="stop")

    # An earlier recognition of exactly the same phrase must still stop
    # before the VAD has committed, without waiting for any more audio.
    peer = await ui.start()
    await ui.onset(peer)
    await peer.transcript("Stop!")
    await ui.expect("transcript", text="Stop!", final=False)
    await ui.stopped(peer, spoken_stop="stop")


async def replacements(ui, gateway):
    old = await ui.start()
    await ui.onset(old)
    await ui.commit(old)
    # A new onset supersedes a final that has not arrived. The old response
    # must not be able to command the new turn, even after it committed.
    for _ in range(6):
        await ui.ws.send(TONE)
    await ui.expect("mic", enabled=True)
    await ui.expect("state", state="hearing")
    fresh = await gateway.recognizer()
    await ui.commit(fresh)
    try:
        await old.transcript("Open notes", True)
    except ConnectionError:
        pass
    await asyncio.wait_for(old.closed.wait(), 2)
    for segment in (1, 2):
        if segment == 2:
            await ui.onset(fresh)
            await fresh.transcript("Open notes", segment=segment)
            await ui.expect("transcript", text="Open notes", final=False)
            await ui.commit(fresh, segment)
            # A delayed connector would settle Notes against the previous
            # partial. After commit only the corrected final can act.
            await fresh.transcript("Open notes and", segment=segment)
        await fresh.transcript("Open calculator", True, segment)
        await ui.expect("transcript", text="Open calculator", final=True)
        for status in ("running", "done"):
            await ui.expect("action", status=status, early=False,
                            action={"kind": "open_app", "app": "calculator"})
        await ui.expect("reply", final=True)

    # A stale final arriving when another commit is outstanding would pass
    # a check that merely tests for the existence of a pending boundary.
    await ui.onset(fresh)
    await ui.commit(fresh, 3)
    await fresh.transcript("Open calculator", True, 2)
    await ui.expect("mic", enabled=False)
    mismatch = "Mismatched remote speech segment."
    await ui.expect("error", message=mismatch)
    await asyncio.wait_for(fresh.closed.wait(), 2)

    for packet, hint in [
        ({"type": "transcript", "text": "Open notes", "final": False}, mismatch),
        ({"type": "transcript", "segment": 2, "text": "Open notes", "final": False}, mismatch),
        ({"type": "transcript", "segment": "1", "text": "Open notes", "final": True}, mismatch),
        ({"type": "transcript", "segment": 1, "text": "Open notes", "final": True}, "Unexpected remote completion."),
        ({"type": "transcript", "segment": 1, "text": "Open notes", "final": "false"}, "Missing speech boundary."),
        ({"type": "transcript", "segment": 1, "final": False}, "Missing transcript."),
        ({"type": "transcript", "segment": 1, "text": "x" * 16385, "final": False}, "Speech segment too long."),
        ({"type": "error", "error": {"code": TOKEN, "message": AMBIENT}}, "Realtime API error (unknown)"),
    ]:
        asr = await ui.start()
        await ui.onset(asr)
        await asr.send(packet)
        await ui.expect("mic", enabled=False)
        assert hint in (await ui.expect("error"))["message"]
        await asyncio.wait_for(asr.closed.wait(), 2)

    # A malformed voice packet must not become playback, even when the
    # desktop action itself completed successfully in preview.
    await ui.send(type="tts", enabled=True)
    await ui.send(type="text", text="Open calculator", final=True)
    await ui.expect("transcript", text="Open calculator", final=True)
    for status in ("running", "done"):
        await ui.expect("action", status=status, action={"kind": "open_app", "app": "calculator"})
    await ui.expect("reply", text="Preview only. No desktop changes.", final=True)
    voice = await gateway.speaker("Preview only.")
    await voice.send(b"\x01")
    await ui.expect("error", message="Remote voice reply interrupted.")
    await ui.stop(voice)


async def launch(binary, env, *flags):
    return await asyncio.create_subprocess_exec(
        binary, "--launcher", *flags, env=env, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)


async def rejection_checks(binary, env):
    async def reject(*flags, **changes):
        options = {key: value for key, value in {**env, **changes}.items() if value is not None}
        proc = await launch(binary, options, *flags)
        try:
            out, err = await asyncio.wait_for(proc.communicate(b""), 3)
            clean(out + err)
            assert proc.returncode != 0 and not out and err, ("accepted configuration", flags, list(changes))
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()

    await reject("--api")
    for key in ("RT_REMOTE_API_KEY", "RT_REMOTE_MODEL", "RT_REMOTE_BASE_URL"):
        await reject(**{key: None})
    await reject(RT_REMOTE_API_KEY="short")
    await reject(RT_REMOTE_MODEL="model?token=1")
    await reject(RT_REMOTE_BASE_URL=env["RT_REMOTE_BASE_URL"] + "?secret=" + TOKEN)
    for name in ("RT_WHISPER_MODEL", "RT_CHAT_API_KEY", "RT_CHAT_BASE_URL", "RT_CHAT_MODEL",
                 "RT_WORKER_API_KEY", "RT_WORKER_MODEL", "RT_WORKER_BASE_URL", "RT_WARM_PLANNER",
                 "RT_PIPER_PYTHON", "RT_PIPER_MODEL", "RT_ASR_MODEL", "RT_VOICE_MODEL",
                 "RT_LLAMA_SERVER", "RT_GGUF_MODEL"):
        await reject(**{name: ""})


async def acceptance(ui, gateway):
    await streaming(ui, gateway)
    await spoken_stop(ui)
    await replacements(ui, gateway)
    assert gateway.calls == Counter({QUESTION: 1, SECOND: 1, "draft": 2, "review": 2})


async def run(binary, home, exercise=acceptance, gateway=None):
    gateway = gateway or Gateway()
    server = await asyncio.start_server(gateway.serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    env = dict(HOME=str(home), RT_STATE_DIR=str(home / "state"), OPENAI_API_KEY=AMBIENT,
               RT_REMOTE_BASE_URL=f"http://127.0.0.1:{port}/v1/", RT_REMOTE_MODEL=MODEL,
               RT_REMOTE_API_KEY=TOKEN, TOKIO_WORKER_THREADS="2")
    app = None
    try:
        await rejection_checks(binary, env)
        assert not gateway.calls and not gateway.peers
        app = await launch(binary, env)
        link = await asyncio.wait_for(app.stdout.readline(), 4)
        clean(link)
        origin, _, secret = link.decode().strip().partition("/#token=")
        assert origin.startswith("http://127.0.0.1:") and secret
        async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin,
                                      open_timeout=3, close_timeout=1) as ws:
            ui = Panel(ws, gateway)
            await ui.send(type="auth", token=secret)
            await ui.expect("ready", remote=True, live=False, agent=True, model=MODEL, tasks=True,
                            local_asr=False, voice=True, tts=True)
            await exercise(ui, gateway)
            assert gateway.voice.empty() and gateway.asr.empty()
            assert all(peer.closed.is_set() for peer in gateway.peers)
        out, err = await asyncio.wait_for(app.communicate(b""), 4)
        clean(out + err)
        assert app.returncode == 0
        for path in (home / "state").rglob("*"):
            if path.is_file():
                clean(path.read_bytes())
    finally:
        gateway.finish_stream.set()
        server.close()
        await server.wait_closed()
        if app is not None and app.returncode is None:
            app.kill()
            await app.wait()
        if gateway.failures:
            raise gateway.failures[0]


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop")
        asyncio.run(asyncio.wait_for(run(binary.resolve(), Path(temp)), 25))
    print("Remote preview passed speech, streaming, background review, Stop, malformed events and isolation")
