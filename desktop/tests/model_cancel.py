"""Stop real speculative and streaming requests against a dedicated single-slot llama-server.

Start the server separately on loopback. The default port is 8121, alias qwen.
Poll occupancy independently of app clear. With telemetry, delay the next question
until the slot is observed idle, so its work cannot be mistaken for cancelled work.
The idle bound alone cannot establish why decoding stopped.
"""
import argparse
import asyncio
import http.client
import json
import logging
import os
from pathlib import Path
import re
import tempfile
from time import monotonic

import websockets


LONG = ("What are all the whole numbers from 1 to 120 in order? "
        "Answer in one comma-separated sentence, writing out every number with no omissions.")
SHORT = "What is the capital of France? Reply with just the city name."
POLL = .010


class Check(Exception):
    """Only fixed messages may enter the report."""


def require(value, reason):
    if not value:
        raise Check(reason)


def ms(start, end):
    return round((end - start) * 1000, 2) if end is not None else None


def read_http(port, path):
    # No proxies, redirects or shell environment. Never log slot contents.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        if response.status != 200:
            return None
        data = response.read(1024 * 1024 + 1)
        require(len(data) <= 1024 * 1024, "oversized telemetry")
        return data
    finally:
        conn.close()


async def occupancy(port, source):
    data = await asyncio.to_thread(read_http, port, source)
    if data is None:
        return None
    if source == "/slots":
        try:
            slots = json.loads(data)
        except ValueError:
            return None
        if not isinstance(slots, list):
            return None
        require(len(slots) == 1, "requires a dedicated single slot")
        active = slots[0].get("is_processing")
        return active if type(active) is bool else None
    match = re.search(rb"(?m)^llamacpp:requests_processing(?:\{[^}]*\})?\s+([0-9.]+)", data)
    if match:
        active = float(match[1])
        require(active in (0, 1), "unexpected active request count")
        return bool(active)
    return None


async def discover(port):
    require(await asyncio.to_thread(read_http, port, "/health"), "model server unavailable")
    for source in ("/slots", "/metrics"):
        active = await occupancy(port, source)
        if active is not None:
            require(not active, "model server already busy")
            return source
    return None


async def wait_busy(port, source):
    # A planner-start metric alone does not establish server admission.
    if not source:
        await asyncio.sleep(.2)
        return
    while True:
        active = await occupancy(port, source)
        require(active is not None, "lost occupancy probe")
        if active:
            return
        await asyncio.sleep(POLL)


async def wait_idle(port, source, stop):
    if not source:
        return None, None
    last_busy = stop
    while True:
        before = monotonic()
        active = await occupancy(port, source)
        require(active is not None, "lost occupancy probe")
        if not active:
            return last_busy, monotonic()
        last_busy = before
        await asyncio.sleep(POLL)


class Panel:
    def __init__(self, ws):
        self.ws = ws
        self.text = ""

    async def send(self, **event):
        await self.ws.send(json.dumps(event))

    async def receive(self):
        while True:
            raw = await self.ws.recv()
            require(isinstance(raw, str), "unexpected audio")
            event = json.loads(raw)
            kind = event["type"]
            require(kind not in ("error", "action", "preview"), "unexpected error or action")
            if kind == "tasks":
                require(not event["items"], "unexpected background work")
            elif kind == "state" and event["state"] != "idle":
                continue
            elif kind == "metric" and event["label"] == "First transcript":
                continue
            elif kind != "mic":
                return event

    async def expect(self, kind, **fields):
        event = await self.receive()
        require(event["type"] == kind and fields.items() <= event.items(),
                "unexpected or stale event while awaiting " + kind)
        return monotonic()

    async def begin(self, question, final):
        await self.send(type="text", text=question, final=final)
        await self.expect("clear_audio")
        await self.expect("transcript", text=question, final=final)
        return await self.expect("metric", label="Model start")

    def reply(self, event):
        require(event["type"] == "reply" and event["text"]
                and event["text"].startswith(self.text), "stale or noncumulative reply")
        self.text = event["text"]
        return event["final"]

    async def commit_partial(self):
        # The matching final must reuse this very generation. A second
        # Model start here or a token before final fails the event checks.
        await self.send(type="text", text=LONG, final=True)
        await self.expect("transcript", text=LONG, final=True)
        await self.expect("metric", label="First token")
        while len(self.text) < 24:
            require(not self.reply(await self.receive()), "stream ended before interruption")

    async def clear(self, streaming):
        while True:
            event = await self.receive()
            if event["type"] == "clear_audio":
                break
            # Already-buffered updates may arrive until the Stop barrier.
            require(streaming and not self.reply(event), "completion or leak before clear")
        cleared = monotonic()
        await self.expect("state", state="idle")
        self.text = ""
        return cleared

    async def fresh(self):
        sent = monotonic()
        await self.begin(SHORT, True)
        token = await self.expect("metric", label="First token")
        while not self.reply(await self.receive()):
            pass
        final = monotonic()
        require(re.fullmatch(r"[\W_]*(?:the capital of france is\s+)?paris[\W_]*",
                             self.text.casefold()), "incorrect or contaminated fresh answer")
        await self.expect("state", state="idle")
        try:
            await asyncio.wait_for(self.receive(), .25)
        except asyncio.TimeoutError:
            return sent, token, final
        raise Check("late event after fresh reply")


async def trial(panel, port, streaming):
    source = await discover(port)
    started = await panel.begin(LONG, False)
    await asyncio.wait_for(wait_busy(port, source), 5)
    if streaming:
        await panel.commit_partial()
    elif source:
        # Exercise a real interval of hidden work while the ASR hypothesis
        # remains uncommitted. The application must emit no reply at all.
        await asyncio.sleep(.12)
    if source:
        require(await occupancy(port, source), "no active server work before Stop")
    stop = monotonic()
    await panel.send(type="stop")
    cleared, (lower, upper) = await asyncio.gather(
        asyncio.wait_for(panel.clear(streaming), 3),
        asyncio.wait_for(wait_idle(port, source, stop), 26))
    sent, token, final = await panel.fresh()
    return dict(case="streaming" if streaming else "speculative",
                telemetry=source or "unknown", active_before_stop=True if source else None,
                model_start_to_stop_ms=ms(started, stop), stop_to_clear_ms=ms(stop, cleared),
                stop_to_idle_lower_ms=ms(stop, lower), stop_to_idle_upper_ms=ms(stop, upper),
                stop_to_next_send_ms=ms(stop, sent), stop_to_next_token_ms=ms(stop, token),
                fresh_to_token_ms=ms(sent, token), fresh_to_final_ms=ms(sent, final))


async def launch(args, home, streaming):
    env = {"HOME": home, "RT_STATE_DIR": str(Path(home) / "tasks"),
           "RT_CHAT_BASE_URL": f"http://127.0.0.1:{args.port}/v1", "RT_CHAT_MODEL": "qwen"}
    app = await asyncio.create_subprocess_exec(
        str(Path(args.binary).resolve()), "--launcher", env=env,
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL)
    try:
        link = (await asyncio.wait_for(app.stdout.readline(), 5)).decode().strip()
        origin, _, token = link.partition("/#token=")
        require(re.fullmatch(r"http://127\.0\.0\.1:\d+", origin) and token, "invalid launcher")
        async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                      open_timeout=4, close_timeout=1) as ws:
            panel = Panel(ws)
            await panel.send(type="auth", token=token)
            await panel.expect("ready", live=False, agent=True, voice=False, tts=False)
            result = await asyncio.wait_for(trial(panel, args.port, streaming), 60)
        app.stdin.close()
        require(await asyncio.wait_for(app.wait(), 5) == 0, "launcher failed to stop")
        return result
    finally:
        if app.returncode is None:
            app.kill()
            await app.wait()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", default=8121, type=int)
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    args = parser.parse_args()
    require(1 <= args.port <= 65535, "invalid port")
    for streaming in (False, True):
        with tempfile.TemporaryDirectory() as home:
            result = await launch(args, home, streaming)
            print(json.dumps(dict(status="passed", **result)), flush=True)


if __name__ == "__main__":
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    logging.disable(logging.CRITICAL)
    try:
        asyncio.run(main())
    except Exception as exc:
        reason = str(exc) if isinstance(exc, Check) else type(exc).__name__
        print(json.dumps(dict(status="failed", reason=reason)), flush=True)
        raise SystemExit(1)
