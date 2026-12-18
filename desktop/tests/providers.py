"""Opt-in billable real model test with synthetic data only. Defaults to preview.

The typed launch uses one planner request. The helper reports the host result
locally, with no planner follow-up. The isolated X11 harness checks the window.
"""
import argparse
import asyncio
import json
import os
import math
import statistics
import subprocess
import tempfile
import time

import websockets


class Probe:
    def __init__(self, ws, sample=None):
        self.sample = sample
        self.ws = ws
        self.started = time.monotonic()
        self.items = []
        self.pcm = 0
        self.events = []

    async def send(self, **data):
        await self.ws.send(json.dumps(data))

    async def receive(self):
        raw = await asyncio.wait_for(self.ws.recv(), 100)
        if isinstance(raw, bytes):
            assert len(raw) % 2 == 0
            if not self.pcm:
                self.first_pcm = time.monotonic() - self.started
                print(f"{self.first_pcm:.3f}s first playback PCM", flush=True)
            self.pcm += len(raw)
            return {}
        item = json.loads(raw)
        elapsed = time.monotonic() - self.started
        self.events.append((elapsed, item))
        kind = item["type"]
        assert kind != "error", item
        if kind == "inference":
            assert "failed" not in (item["foreground"], item["background"]), item
        if kind == "tasks":
            self.items = item["items"]
            print(f"{elapsed:.3f}s tasks", [(i["id"], i["status"]) for i in self.items], flush=True)
            for i in self.items:
                assert i["status"] not in ("failed", "interrupted"), i["output"]
        elif kind in ("metric", "action") or item.get("final"):
            print(f"{elapsed:.3f}s", item, flush=True)
        return item

    async def wait(self, predicate):
        while True:
            item = await self.receive()
            if predicate(item):
                return item

    async def speak(self):
        if self.sample is not None:
            pcm = self.sample
        else:
            audio = subprocess.check_output(["espeak-ng", "-s", "145", "-v", "en-us", "--stdout",
                                             "What is two plus two?"])
            pcm = subprocess.check_output(["sox", "-t", "wav", "-", "-t", "raw", "-r", "24000",
                                           "-c", "1", "-b", "16", "-e", "signed-integer", "-L", "-"], input=audio)
        pcm += bytes((-len(pcm)) % 960 + 960*40)
        await self.send(type="mic", enabled=True)
        began = time.monotonic()
        for off in range(0, len(pcm), 960):
            await asyncio.sleep(max(0, began + off / 48000 - time.monotonic()))
            await self.ws.send(pcm[off:off+960])

    async def run(self, live, overlap_ms):
        await self.send(type="text", text="Work in the background on giving a two word greeting.", final=True)
        await self.send(type="task", op="submit", objective="Give one example of a prime number. Answer briefly.")
        await self.wait(lambda _: len(self.items) == 2)
        assert any(item["status"] == "running" for item in self.items)
        await self.send(type="tts", enabled=True)
        audio = asyncio.create_task(self.speak())
        reply = await self.wait(lambda x: x.get("type") == "reply" and x["final"])
        assert "four" in reply["text"].lower() or "4" in reply["text"], reply
        # Keep receiving during the fixture's trailing silence. Waiting for
        # the sender here used to inflate first PCM by hundreds of ms.
        while self.pcm < 12000:
            await self.receive()
        await audio
        await self.send(type="stop")
        await self.wait(lambda x: x.get("type") == "clear_audio")
        await self.send(type="tts", enabled=False)
        self.pcm = 0
        # Starting with "Use" bypasses the native grammar. Require one model
        # request, even when it starts speculatively on a matching partial.
        marker = len(self.events)
        request = "Use the open_app tool to launch the calculator."
        if overlap_ms:
            await self.send(type="text", text=request, final=False)
            async def read_before_commit():
                while True:
                    item = await self.receive()
                    assert item.get("type") not in {"action", "reply"}, "uncommitted output"
            try:
                await asyncio.wait_for(read_before_commit(), overlap_ms / 1000)
            except asyncio.TimeoutError:
                pass
        await self.send(type="text", text=request, final=True)
        expected = {"kind": "open_app", "app": "calculator"}
        running = completed = summary = detail = None
        committed = False
        while True:
            event = await self.receive()
            kind = event.get("type")
            if kind == "transcript" and event["final"]:
                assert not committed and event["text"] == request
                committed = True
            elif kind == "action":
                assert committed and not event["early"] and completed is None, "Unexpected launch timing or extra action"
                assert event["action"] == expected, "Unexpected launch target or operation"
                if running is None:
                    assert event["status"] == "running" and type(event["id"]) is int
                    running = event["id"]
                else:
                    assert event["status"] == "done" and event["id"] == running
                    completed = self.events[-1][0]
                    detail = event["detail"]
                    if live:
                        assert detail in ("Opened Calculator", "Focused Calculator")
                    else:
                        assert detail == "Preview only. No desktop changes."
            elif kind == "reply":
                assert completed is not None and summary is None and event["text"] == detail, "Untrusted launch narration"
                if event["final"]:
                    summary = self.events[-1][0]
            elif kind == "state" and event["state"] == "idle" and summary is not None:
                break
        if live:
            # Verify the new X11 window independently of both the model and Rust host.
            windows = subprocess.check_output(["xwininfo", "-root", "-tree"], text=True)
            assert "xcalc" in windows.lower()
        while not all(i["status"] == "done" for i in self.items):
            event = await self.receive()
            assert event.get("type") not in ("reply", "action"), "Unexpected output after launch summary"
        calls = [e["action"] for _, e in self.events if e.get("status") == "done"]
        assert calls == [expected], "Expected exactly one completed launch"
        assert not self.pcm, "late speech crossed a stop"
        assert all(i["output"].strip() for i in self.items)
        plans = [when for when, item in self.events[marker:] if item.get("label") == "Model start"]
        assert len(plans) == 1, "Expected one planner request for a single launch"
        stamps = {item["label"]: when for when, item in self.events if item.get("type") == "metric"
                  and item["label"] in ("First audio", "First action")}
        final, tool_start = [when for when, item in self.events if item["type"] == "transcript"
                              and item["final"] and not item["text"].startswith("Work in the background")]
        assert stamps["First action"] >= tool_start, "uncommitted model action"
        if overlap_ms:
            assert final < plans[0] < tool_start, "no speculative model request"
        else:
            assert tool_start <= plans[0] <= stamps["First action"]
        token = next(when for when, item in self.events if item.get("label") == "First token")
        spoken = next(when for when, item in self.events if item["type"] == "reply" and item["final"])
        # Retain the historical model_to_action_ms field. Its origin is
        # the final typed transcript, even when planning began earlier.
        metrics = {"final_to_token_ms": (token-final)*1000, "final_to_pcm_ms": (self.first_pcm-final)*1000,
                   "final_to_reply_ms": (spoken-final)*1000,
                   "model_to_action_ms": (stamps["First action"]-tool_start)*1000}
        metrics["host_done_to_summary_ms" if live else "preview_done_to_summary_ms"] = (summary-completed)*1000
        return metrics


async def run_app(args, state, restore):
    env = {**os.environ, "RT_STATE_DIR": state}
    command = [args.binary, "--launcher"]
    if args.api:
        command.append("--api")
    if args.isolated_x11:
        if not os.environ.get("RT_HOST_TEST") == "1" or args.api:
            raise RuntimeError("Use the isolated providers.sh harness for real window testing")
        command.append("--live")
    start = time.monotonic()
    proc = await asyncio.create_subprocess_exec(*command, stdin=asyncio.subprocess.PIPE,
                                                stdout=asyncio.subprocess.PIPE, env=env)
    try:
        url = (await asyncio.wait_for(proc.stdout.readline(), 20)).decode().strip()
        origin, _, token = url.partition("/#token=")
        assert origin.startswith("http://127.0.0.1:") and token, "no launcher URL"
        async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin) as ws:
            test = Probe(ws, getattr(args, "sample", None))
            await test.send(type="auth", token=token)
            ready = await test.receive()
            launch_ms = (time.monotonic() - start) * 1000
            assert ready["voice"] and ready["agent"] and ready["tasks"] and ready["tts"] and ready["live"] == args.isolated_x11
            await test.wait(lambda x: x.get("type") == "tasks")
            metrics = None
            if env.get("RT_REMOTE_BASE_URL"):
                assert ready["remote"] and not ready["local_asr"]
            if restore:
                assert len(test.items) == 2 and all(i["status"] == "done" for i in test.items)
                for item in test.items:
                    await test.send(type="task", op="forget", id=item["id"])
                await test.wait(lambda _: not test.items)
            else:
                startup = {"launcher_ready_ms": launch_ms}
                if env.get("RT_LLAMA_SERVER"):
                    def warmed(item):
                        return (item.get("type") == "inference" and item["foreground"] == "ready"
                                and item["background"] in ("standby", "ready"))
                    if not any(warmed(event) for _, event in test.events):
                        await test.wait(warmed)
                    startup["inference_ready_ms"] = (time.monotonic() - start) * 1000
                    print("Managed startup", startup, flush=True)
                metrics = await test.run(args.isolated_x11, args.overlap_ms)
                metrics.update(startup)
            proc.stdin.close()
            assert await asyncio.wait_for(proc.wait(), 5) == 0, "EOF failed to terminate app"
            return metrics
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", action="store_true", help="use configured OpenAI speech and chat")
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    parser.add_argument("--isolated-x11", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--repeat", type=int, default=1, choices=range(1, 51))
    parser.add_argument("--overlap-ms", type=int, default=0, help="time between a stable partial and matching final tool request")
    args = parser.parse_args()
    if args.overlap_ms and not 150 <= args.overlap_ms <= 5000:
        parser.error("Use 150–5000 ms of overlap.")
    results = []
    for _ in range(args.repeat):
        with tempfile.TemporaryDirectory() as state:
            metrics = await asyncio.wait_for(run_app(args, state, False), 210)
            await asyncio.wait_for(run_app(args, state, True), 25)
            results.append(metrics)
            print("TRIAL", json.dumps(metrics), flush=True)
    for label in results[0]:
        times = sorted(row[label] for row in results)
        print(label, "median", round(statistics.median(times),1), "p95", round(times[math.ceil(0.95*len(times))-1],1))
    print("Passed live speech, agent, tool, worker, restart and launcher checks")


if __name__ == "__main__":
    asyncio.run(main())
