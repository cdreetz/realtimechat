"""Run only through desktop.sh on an isolated X11 test host."""
import asyncio
import json
import os
import subprocess
import sys
from time import monotonic

import websockets

from continuous_voice import audio

PROMPT = "Open my favorite application."
MARKER = "Checking now."


def packet(delta, reason=None):
    choice = {"delta": delta, "finish_reason": reason}
    return ("data: " + json.dumps({"choices": [choice]}) + "\n\n").encode()


def windows():
    return subprocess.check_output(["xwininfo", "-root", "-tree"], timeout=3).lower()


def editor_present(tree):
    return b"xedit" in tree or b"gedit" in tree


async def test(binary):
    if os.getenv("RT_HOST_TEST") != "1" or not os.getenv("RT_WHISPER_MODEL"):
        raise RuntimeError("Use the isolated desktop.sh harness with a local Whisper model")
    first, second = audio(PROMPT), audio("Open the calculator.")
    release = asyncio.Event()
    late = asyncio.Event()
    positive = False
    errors = []

    async def planner(reader, writer):
        held = False
        try:
            lines = (await reader.readuntil(b"\r\n\r\n")).lower().splitlines()
            size = next(int(h.split(b":")[1]) for h in lines if h.startswith(b"content-length:"))
            request = json.loads(await reader.readexactly(size))
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            if request["messages"][-1]["role"] == "tool" or (release.is_set() and not positive):
                writer.write(packet({"content": "Finished."}, "stop"))
            elif any(t["function"]["name"] == "open_app" for t in request.get("tools", [])):
                writer.write(packet({"content": MARKER}))
                await writer.drain()
                held = not positive
                if held:
                    await release.wait()
                call = dict(index=0, function=dict(name="open_app", arguments='{"app":"editor"}'))
                writer.write(packet({"tool_calls": [call]}, "tool_calls"))
                if held:
                    late.set()
            else:
                writer.write(packet({"content": "No desktop tools."}, "stop"))
            writer.write(b"data: [DONE]\n\n")
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass  # Revised hypotheses and interruption can close the socket.
        except Exception as exc:
            errors.append(exc)
        finally:
            writer.close()

    fake = await asyncio.start_server(planner, "127.0.0.1", 0)
    env = {k: os.environ[k] for k in ("PATH", "HOME", "DISPLAY", "XDG_RUNTIME_DIR", "XDG_SESSION_TYPE",
           "DBUS_SESSION_BUS_ADDRESS", "XAUTHORITY", "RT_WHISPER_MODEL") if k in os.environ}
    env["RT_CHAT_BASE_URL"] = f"http://127.0.0.1:{fake.sockets[0].getsockname()[1]}/v1"
    app = await asyncio.create_subprocess_exec(
        binary, "--launcher", "--live", env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        origin, _, token = (await app.stdout.readline()).decode().strip().partition("/#token=")
        assert origin.startswith("http://127.0.0.1:") and token
        async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin) as ws:
            async def send(**event):
                await ws.send(json.dumps(event))

            async def play(frames, start):
                for i, frame in enumerate(frames + [bytes(960)] * 32):
                    await asyncio.sleep(max(0, start + i * 0.02 - monotonic()))
                    await ws.send(frame)

            async def until(kind, **fields):
                while True:
                    event = json.loads(await asyncio.wait_for(ws.recv(), 6))
                    assert not errors, errors
                    assert event["type"] != "error", event
                    if event["type"] == "transcript" and event["final"]:
                        print("Recognized", event["text"], flush=True)
                    if event["type"] == "action":
                        assert event["status"] in ("running", "done"), event
                        assert event["action"] == {"kind": "open_app", "app": expected}, event
                        if event["status"] == "done":
                            actions.append(expected)
                    if event["type"] == kind and fields.items() <= event.items():
                        return event

            actions = []
            expected = None
            await send(type="auth", token=token)
            await until("ready", live=True, local_asr=True, agent=True)
            await send(type="mic", enabled=True)
            await until("mic", enabled=True)
            await play(first, monotonic())
            await until("transcript", final=True)
            reply = await until("reply")
            assert not reply["final"] and reply["text"] == MARKER, reply
            start = monotonic()
            playing = asyncio.create_task(play(second, start))
            try:
                await until("clear_audio")
                elapsed = (monotonic() - start) * 1000
                release.set()
                expected = "calculator"
                await asyncio.wait_for(late.wait(), 2)
                await until("reply", final=True)
                await playing
            finally:
                playing.cancel()
                await asyncio.gather(playing, return_exceptions=True)
            await send(type="mic", enabled=False)
            await until("mic", enabled=False)
            assert actions == ["calculator"], actions
            observed = windows()
            assert b"xcalc" in observed and not editor_present(observed)
            # Positive control, release the identical tool without interruption.
            positive = True
            expected = "editor"
            await send(type="text", text=PROMPT, final=True)
            await until("reply", final=True)
            assert actions == ["calculator", "editor"] and editor_present(windows()), actions
            print(f"Voice barge-in to clear {elapsed:.1f} ms. Only Calculator opened. Uninterrupted control opened Editor.")
        app.stdin.close()
        assert await asyncio.wait_for(app.wait(), 5) == 0
    finally:
        release.set()
        fake.close()
        await fake.wait_closed()
        if app.returncode is None:
            app.kill()
            await app.wait()


if __name__ == "__main__":
    asyncio.run(asyncio.wait_for(test(sys.argv[1]), 30))
