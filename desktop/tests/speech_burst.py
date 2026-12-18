"""Verify ordered voice output through the launcher, with no models or credentials."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile

import websockets

# Stand in for the isolated Piper interpreter. Send the requested phrase back
# as opaque even-sized bytes so the client can verify every word and its order.
WORKER = r"""
import struct, sys, time
src, dst = sys.stdin.buffer, sys.stdout.buffer
dst.write(b'RTPIPER1')
dst.flush()
while size := src.read(4):
    text = src.read(int.from_bytes(size, 'little'))
    time.sleep(0.025)
    data = text + b' ' * (len(text) % 2)
    dst.write(struct.pack('<I', len(data)) + data + bytes(4))
    dst.flush()
"""
QUESTIONS = {
    "What are the sample phrases for the first round?":
        " ".join(f"Phrase {i}." for i in range(48)),
    "What are the sample phrases for the second round?":
        " ".join(f"Cancelled {i}." for i in range(48)),
    "What is the final example?": "Fresh speech.",
}


async def run(binary, home):
    model = home / "test.onnx"
    model.touch()
    model.with_suffix(".onnx.json").write_text("{}")
    worker = home / "test-interpreter"
    worker.write_text(f"#!{sys.executable} -I\n" + WORKER)
    worker.chmod(0o700)
    requests = asyncio.Queue()

    async def planner(reader, writer):
        try:
            headers = (await reader.readuntil(b"\r\n\r\n")).lower().splitlines()
            length = next(int(h.split(b":")[1]) for h in headers if h.startswith(b"content-length:"))
            request = json.loads(await reader.readexactly(length))
            question = request["messages"][-1]["content"]
            text = QUESTIONS[question]
            payload = {"choices": [{"delta": {"content": text}, "finish_reason": "stop"}]}
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            writer.write(("data: " + json.dumps(payload) + "\n\ndata: [DONE]\n\n").encode())
            await writer.drain()
            await requests.put(question)
        finally:
            writer.close()

    server = await asyncio.start_server(planner, "127.0.0.1", 0)
    endpoint = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
    env = dict(HOME=str(home), RT_CHAT_BASE_URL=endpoint, RT_PIPER_PYTHON=str(worker),
               RT_PIPER_MODEL=str(model))
    app = await asyncio.create_subprocess_exec(
        str(binary), "--launcher", env=env,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        link = (await app.stdout.readline()).decode().strip()
        origin, _, token = link.partition("/#token=")
        assert origin.startswith("http://127.0.0.1:") and token
        async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin) as ws:
            async def send(**event):
                await ws.send(json.dumps(event))

            async def receive():
                message = await ws.recv()
                if isinstance(message, bytes):
                    return {"type": "pcm", "text": message.decode().strip()}
                event = json.loads(message)
                assert event["type"] not in ("action", "error"), event
                return event

            await send(type="auth", token=token)
            ready = await receive()
            assert ready["type"] == "ready" and ready["tts"] and ready["agent"] and not ready["live"]
            await send(type="tts", enabled=True)
            for i, (question, expected) in enumerate(QUESTIONS.items()):
                if i == 0:
                    await send(type="text", text=question, final=False)
                    assert await requests.get() == question
                    # Allow the whole streamed answer to arrive before the final.
                    while True:
                        try:
                            item = await asyncio.wait_for(receive(), 0.1)
                            assert item["type"] not in ("reply", "pcm"), "uncommitted speech"
                        except asyncio.TimeoutError:
                            break
                await send(type="text", text=question, final=True)
                if i:
                    assert await requests.get() == question, "unexpected planner retry"
                spoken = ""
                finished = False
                while not finished or spoken != expected:
                    item = await receive()
                    if item["type"] == "reply" and item["final"]:
                        assert item["text"] == expected
                        finished = True
                    if item["type"] == "pcm":
                        spoken = (spoken + " " + item["text"]).strip()
                        assert expected.startswith(spoken), "stale, missing or reordered speech"
                    if i == 1 and finished and spoken:
                        assert spoken != expected, "test did not interrupt the queue"
                        break
                await send(type="stop")
                while (await receive())["type"] != "clear_audio":
                    pass
                while True:
                    item = await receive()
                    assert item["type"] != "pcm", "speech after Stop"
                    if item.get("state") == "idle":
                        break
            assert requests.empty()
        app.stdin.close()
        assert await asyncio.wait_for(app.wait(), 5) == 0
        print("Passed 48 committed phrases, mid-queue Stop and clean next turn")
    finally:
        server.close()
        await server.wait_closed()
        if app.returncode is None:
            app.kill()
            await app.wait()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        exe = Path(sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop")
        asyncio.run(asyncio.wait_for(run(exe.resolve(), Path(directory)), 15))
