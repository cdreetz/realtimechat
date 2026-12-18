"""Private speech preflight against a real preview helper and synthetic loopback peers.

From desktop/ run python3 tests/speech_prepare.py [path/to/realtime-desktop].
"""
import asyncio
from contextlib import asynccontextmanager
from email.parser import BytesHeaderParser
import inspect
import json
from pathlib import Path
import re
import sys
import tempfile
from time import monotonic

import websockets
from websockets.frames import OP_CLOSE, OP_PING, OP_PONG, OP_TEXT
from websockets.legacy.framing import Frame
from websockets.utils import accept_key

from remote import Gateway, MODEL, Panel, QUIET, TOKEN, TONE, clean, launch
from speech_recovery import Controller, PREVIEW, STALE


class DelayedGateway(Gateway):
    def __init__(self):
        super().__init__()
        self.delay = 0
        self.accepted = asyncio.Event()
        self.release = asyncio.Event()
        self.release.set()
        self.connections = 0
        self.inject_partial = False
        self.disconnected = asyncio.Event()

    async def serve(self, reader, writer):
        self.connections += 1
        inject, self.inject_partial = self.inject_partial, False
        self.accepted.set()
        await self.release.wait()
        if self.delay:
            await asyncio.sleep(self.delay)
        if inject:
            try:
                await self.unsolicited(reader, writer)
            except Exception as error:
                self.failures.append(error)
            finally:
                writer.close()
                self.disconnected.set()
            return
        await super().serve(reader, writer)

    async def unsolicited(self, reader, writer):
        assert await reader.readline() == b"GET /v1/realtime?intent=transcription HTTP/1.1\r\n"
        headers = BytesHeaderParser().parsebytes(await reader.readuntil(b"\r\n\r\n"))
        assert headers.get_all("Authorization") == ["Bearer " + TOKEN], "incorrect credential"
        self.asr_attempts += 1
        key = accept_key(headers["Sec-WebSocket-Key"])
        packet = bytearray(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                            "Connection: Upgrade\r\nSec-WebSocket-Accept: " + key + "\r\n\r\n").encode())
        # One write. A control frame must not hide the queued application frame.
        partial = dict(type="transcript", segment=1, text="Open notes and open files", final=False)
        Frame(True, OP_PING, b"probe").write(packet.extend, mask=False)
        Frame(True, OP_TEXT, json.dumps(partial).encode()).write(packet.extend, mask=False)
        writer.write(packet)
        await writer.drain()
        try:
            while True:
                frame = await Frame.read(reader.readexactly, mask=True, max_size=32768)
                if frame.opcode == OP_CLOSE:
                    return
                assert frame.opcode == OP_PONG and frame.data == b"probe", (
                    "Helper sent session.update or PCM despite preloaded speech")
        except (ConnectionError, asyncio.IncompleteReadError):
            pass  # Dropping the offending transport without a close handshake is valid.


@asynccontextmanager
async def controller(origin, secret, gateway):
    options = {"proxy": None} if "proxy" in inspect.signature(websockets.connect).parameters else {}
    async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin,
                                  open_timeout=3, close_timeout=1, **options) as ws:
        ui = Controller(Panel(ws, gateway))
        await ui.send(type="auth", token=secret)
        ready = await ui.expect("ready", remote=True, live=False, voice=True, model=MODEL)
        assert ready.get("mic_prepare") is True
        await ui.send(type="tts", enabled=False)
        await ui.barrier()
        yield ui


async def silent(ui):
    # No acknowledgement, mic transition, state change or preview on preflight.
    ui.serial += 1
    await ui.send(type="heartbeat", id=ui.serial)
    assert await ui.receive() == {"type": "heartbeat", "id": ui.serial}


def unused(peer):
    assert peer.inbox.empty() and not peer.audio.is_set(), "ASR received data before grant"


async def prepare(ui, ident):
    await ui.send(type="mic_prepare", id=ident)
    peer = await asyncio.wait_for(ui.gateway.asr.get(), 3)
    # Even unsolicited PCM from the controller must be discarded, never buffered.
    await ui.frames(STALE, 8)
    await silent(ui)
    assert not peer.closed.is_set()
    unused(peer)
    return peer


async def revoked(peer, timeout=2):
    await asyncio.wait_for(peer.closed.wait(), timeout)
    unused(peer)


async def stale_grant(ui, ident):
    await ui.send(type="mic_start", id=ident)
    await ui.frames(STALE, 8)
    await silent(ui)


async def claim(ui, ident, peer):
    unused(peer)
    await ui.send(type="mic_start", id=ident)
    await ui.expect("mic", enabled=True)
    # The first update must arrive on the actual socket opened before permission.
    update = await peer.next()
    assert update["type"] == "session.update" and update["session"]["type"] == "transcription"
    assert not peer.audio.is_set()


async def overlap(ui, gateway):
    gateway.delay = 0.20
    permission = 0.30
    timings = {"handshake_delay_ms": 200, "permission_delay_ms": 300}
    for mode in ("legacy", "prepared"):
        begin = monotonic()
        if mode == "prepared":
            peer = await prepare(ui, 1)
        await asyncio.sleep(max(0, begin + permission - monotonic()))
        await silent(ui)
        grant = monotonic()
        if mode == "legacy":
            assert gateway.connections == 0
            peer = await ui.start()
            assert monotonic() - grant >= gateway.delay * 0.95
        else:
            assert gateway.connections == 2
            await claim(ui, 1, peer)
        # Verify overlap by transport identity and ordering, without a flaky
        # maximum scheduling latency for the shared CI host.
        timings[mode + "_grant_to_update_ms"] = round((monotonic() - grant) * 1000, 2)
        await ui.fresh(peer)
        await ui.stop(peer)
    gateway.delay = 0
    await stale_grant(ui, 1)

    # Grant while the HTTP upgrade is still blocked. Only one dial may finish.
    gateway.release.clear()
    gateway.accepted.clear()
    await ui.send(type="mic_prepare", id=2)
    await asyncio.wait_for(gateway.accepted.wait(), 2)
    await silent(ui)
    await ui.send(type="mic_start", id=2)
    await ui.expect("mic", enabled=True)
    gateway.release.set()
    peer = await gateway.recognizer()
    await ui.fresh(peer)
    await ui.stop(peer)
    assert gateway.connections == gateway.asr_attempts == 3
    return timings


async def revocations(ui):
    peer = await prepare(ui, 3)
    await ui.send(type="mic_cancel", id=3)
    await silent(ui)
    await revoked(peer)
    await ui.send(type="mic_prepare", id=3)  # Replaying a revoked request cannot re-arm it.
    await stale_grant(ui, 3)

    peer = await prepare(ui, 4)
    await ui.stop(peer)
    unused(peer)
    await stale_grant(ui, 4)

    peer = await prepare(ui, 5)
    await ui.send(type="text", text="Open calculator", final=True)
    await ui.expect("transcript", text="Open calculator", final=True)
    await ui.action("calculator", early=False)
    await ui.expect("reply", text=PREVIEW, final=True)
    await ui.barrier()
    await revoked(peer)
    await stale_grant(ui, 5)

    old = await prepare(ui, 6)
    peer = await prepare(ui, 7)
    await revoked(old)
    await ui.send(type="mic_cancel", id=6)
    await stale_grant(ui, 6)
    await claim(ui, 7, peer)
    await ui.send(type="mic_start", id=7)
    await ui.fresh(peer)
    await ui.stop(peer)

    # A provider cannot queue work before a grant, even on an approved origin.
    peer = await prepare(ui, 8)
    await peer.transcript("Open calculator", True)
    await revoked(peer)
    await silent(ui)
    await ui.send(type="mic_start", id=8)
    await ui.expect("mic", enabled=True)
    await ui.expect("mic", enabled=False)
    await ui.expect("error", message="Unexpected speech before microphone activation.")
    await ui.barrier()


async def expiry(ui, gateway):
    begin = monotonic()
    old = await prepare(ui, 9)
    await revoked(old, timeout=5)
    lifetime = monotonic() - begin
    assert 3.7 <= lifetime <= 5.2, "Unclaimed socket should expire after four seconds"
    await silent(ui)
    assert gateway.connections == 10
    await ui.send(type="mic_start", id=9)
    await ui.expect("mic", enabled=True)
    peer = await gateway.recognizer()
    assert peer is not old and gateway.connections == 11
    await ui.fresh(peer)
    await ui.stop(peer)
    return round(lifetime * 1000, 2)


async def delayed_partial(ui, gateway):
    # Hold the upgrade until the helper has granted the mic and queued audio.
    # The peer's first partial then races that audio at transport activation.
    before = gateway.connections
    gateway.release.clear()
    gateway.accepted.clear()
    gateway.inject_partial = True
    await ui.send(type="mic_prepare", id=2)
    await asyncio.wait_for(gateway.accepted.wait(), 2)
    await silent(ui)
    await ui.send(type="mic_start", id=2)
    await ui.expect("mic", enabled=True)
    await ui.frames(STALE, 8)
    await ui.expect("state", state="hearing")
    await ui.barrier()
    gateway.release.set()
    await ui.expect("mic", enabled=False)
    await ui.expect("error", message="Unexpected speech before microphone activation.")
    await asyncio.wait_for(gateway.disconnected.wait(), 2)
    await stale_grant(ui, 2)
    assert gateway.connections == gateway.asr_attempts == before + 1


async def preflight_disconnects(ui, gateway):
    before = gateway.connections
    denied = await prepare(ui, 3)
    Frame(True, OP_CLOSE, (1008).to_bytes(2, "big")).write(denied.writer.write, mask=False)
    await denied.writer.drain()
    await revoked(denied)
    await silent(ui)
    await ui.send(type="mic_start", id=3)
    await ui.expect("mic", enabled=True)
    await ui.expect("mic", enabled=False)
    await ui.expect("error", message="Private speech session rejected.")
    await stale_grant(ui, 3)
    assert gateway.connections == gateway.asr_attempts == before + 1

    broken = await prepare(ui, 4)
    # Half-close TCP so the read loop observes the *helper's* disconnect.
    broken.writer.write_eof()
    await revoked(broken)
    await silent(ui)
    assert gateway.connections == before + 2
    await ui.send(type="mic_start", id=4)
    await ui.expect("mic", enabled=True)
    fresh = await gateway.recognizer()
    await ui.fresh(fresh)
    await ui.stop(fresh)
    assert gateway.connections == gateway.asr_attempts == before + 3


async def expect_pcm(peer, expected):
    offset = 0
    while offset < len(expected):
        chunk = await peer.next()
        assert isinstance(chunk, bytes) and chunk and expected.startswith(chunk, offset)
        offset += len(chunk)


async def continued_speech(ui, ident):
    peer = await prepare(ui, ident)
    await claim(ui, ident, peer)
    # Exercise a real intra-turn VAD split. A new utterance before the
    # previous final would deliberately replace the entire ASR socket.
    # Advance 14 seconds of audio in batches smaller than the mic queue.
    for _ in range(7):
        await ui.frames(TONE, 100)
        await expect_pcm(peer, TONE * 100)
    await ui.expect("state", state="hearing")
    await ui.frames(QUIET, 8)  # 160 ms pause, short of an endpoint
    await ui.frames(TONE, 25)
    await ui.barrier()
    await expect_pcm(peer, QUIET * 8)
    assert await peer.next() == {"type": "input_audio_buffer.commit", "segment": 1}
    peer.audio.clear()
    assert peer.inbox.empty(), "Second segment left before the first final"
    return peer


async def segment_boundary(ui, gateway):
    before = gateway.connections
    peer = await continued_speech(ui, 5)
    packet = bytearray()
    first = dict(type="transcript", segment=1, text="Open", final=True)
    rogue = dict(type="transcript", segment=2, text="notes and open files", final=False)
    Frame(True, OP_TEXT, json.dumps(first).encode()).write(packet.extend, mask=False)
    # Harmless unsolicited Pongs exercise the buffered control-frame path.
    # Every frame, including the illegal partial, precedes segment 2 audio.
    for _ in range(6):
        Frame(True, OP_PONG, b"").write(packet.extend, mask=False)
    Frame(True, OP_TEXT, json.dumps(rogue).encode()).write(packet.extend, mask=False)
    peer.writer.write(packet)
    await peer.writer.drain()
    await ui.expect("transcript", text="Open", final=False)
    await ui.expect("mic", enabled=False)
    # Both the reader and the pre-send check can detect this violation.
    assert (await ui.expect("error"))["message"] in {
        "Unexpected remote speech event.", "Unexpected speech before microphone activation."
    }
    await asyncio.wait_for(peer.closed.wait(), 2)
    assert peer.inbox.empty() and not peer.audio.is_set(), "Sent PCM despite unsolicited partial"
    await stale_grant(ui, 5)

    # On a fresh grant the same split is valid once the server actually
    # receives segment 2 PCM. Only the true endpoint completes the turn.
    peer = await continued_speech(ui, 6)
    await peer.transcript("Open", True, segment=1)
    await ui.expect("transcript", text="Open", final=False)
    await expect_pcm(peer, TONE * 25)
    await peer.transcript("calculator", segment=2)
    await ui.expect("transcript", text="Open calculator", final=False)
    await ui.frames(TONE, 6)
    await ui.commit(peer, segment=2)
    await peer.transcript("calculator", True, segment=2)
    await ui.expect("transcript", text="Open calculator", final=True)
    await ui.action("calculator", early=False)
    await ui.expect("reply", text=PREVIEW, final=True)
    await ui.stop(peer)
    assert gateway.connections == gateway.asr_attempts == before + 2


async def exercise(link, gateway):
    match = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{40})\n", link)
    assert match, "Unexpected launcher response"
    origin, secret = (part.decode() for part in match.groups())
    async with controller(origin, secret, gateway) as ui:
        timings = await overlap(ui, gateway)
        await revocations(ui)
        timings["unclaimed_lifetime_ms"] = await expiry(ui, gateway)
        old = await prepare(ui, 10)
    await revoked(old)
    async with controller(origin, secret, gateway) as ui:
        await stale_grant(ui, 10)
        peer = await prepare(ui, 1)
        await claim(ui, 1, peer)
        await ui.fresh(peer)
        await ui.stop(peer)
        assert gateway.connections == gateway.asr_attempts == 13
        await delayed_partial(ui, gateway)
        await preflight_disconnects(ui, gateway)
        await segment_boundary(ui, gateway)
    assert not gateway.calls and gateway.voice.empty() and gateway.asr.empty()
    assert all(peer.closed.is_set() for peer in gateway.peers)
    return timings


async def run(binary, home):
    gateway = DelayedGateway()
    async with await asyncio.start_server(gateway.serve, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        env = dict(HOME=str(home), RT_STATE_DIR=str(home / "state"), RT_REMOTE_API_KEY=TOKEN,
                   RT_REMOTE_BASE_URL=f"http://127.0.0.1:{port}/v1/", RT_REMOTE_MODEL=MODEL,
                   TOKIO_WORKER_THREADS="2")
        app = await launch(binary, env)
        try:
            link = await asyncio.wait_for(app.stdout.readline(), 4)
            clean(link)
            timings = await exercise(link, gateway)
            out, err = await asyncio.wait_for(app.communicate(b""), 4)
            clean(out + err)
            assert app.returncode == 0
            return timings
        finally:
            gateway.release.set()
            gateway.finish_stream.set()
            if app.returncode is None:
                app.kill()
                await app.wait()
            if gateway.failures:
                raise gateway.failures[0]


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        sys.exit("Enable assertions and supply at most one helper path.")
    binary = Path(sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop")
    with tempfile.TemporaryDirectory() as temp:
        result = asyncio.run(asyncio.wait_for(run(binary.resolve(), Path(temp)), 25))
    print("Private mic preflight passed", json.dumps(result, sort_keys=True))
