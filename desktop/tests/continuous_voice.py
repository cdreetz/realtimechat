"""Paced synthetic speech in one preview session on an isolated local Linux model host."""
import argparse
import asyncio
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile
from time import monotonic

import websockets


FRAME = 960
SILENCE = bytes(FRAME)
PROMPTS = {
    "two": "What is two plus two?",
    "three": "What is three plus three?",
    "follow": "What is one more than that?",
    "story": "Tell me a long story about a dog.",
}
WORDS = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()
NUMBER = re.compile(r"\b(?:[0-9]{1,4}|" + "|".join(WORDS) + r")\b")


class Check(Exception):
    """Only controlled messages may enter the report."""


def require(condition, reason):
    if not condition:
        raise Check(reason)


def report(**fields):
    print(json.dumps(fields, separators=(",", ":")), flush=True)


def local_env(home):
    # Explicit positive allowlist. No inherited API keys, proxy, task store
    # or desktop session. Both HTTP clients must use literal loopback IPs.
    env = {"HOME": home, "RT_STATE_DIR": str(Path(home) / "tasks")}
    for key in ("RT_WHISPER_MODEL", "RT_PIPER_PYTHON", "RT_PIPER_MODEL"):
        path = Path(os.getenv(key, ""))
        require(path.is_absolute() and path.is_file(), "set an absolute path for " + key)
        env[key] = str(path)
    for kind in ("CHAT", "WORKER"):
        base = f"RT_{kind}_BASE_URL"
        model = f"RT_{kind}_MODEL"
        address = os.getenv(base, "").rstrip("/")
        match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/v1", address)
        require(match and int(match[1]) <= 65535, "expected http://127.0.0.1:PORT/v1 for " + base)
        env[base] = address
        env[model] = os.getenv(model, os.getenv("RT_CHAT_MODEL", "qwen"))
        require(re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", env[model]), "expected local alias for " + model)
    require(env["RT_CHAT_BASE_URL"] != env["RT_WORKER_BASE_URL"], "use distinct loopback model servers")
    return env


def audio(text):
    wave = subprocess.check_output(["espeak-ng", "-s", "145", "-v", "en-us", "--stdout", text],
                                   stderr=subprocess.DEVNULL, timeout=5)
    pcm = subprocess.check_output(["sox", "-D", "-t", "wav", "-", "-t", "raw", "-r", "24000",
                                   "-c", "1", "-b", "16", "-e", "signed-integer", "-L", "-"],
                                  input=wave, stderr=subprocess.DEVNULL, timeout=5)
    require(FRAME <= len(pcm) <= 6 * 48000, "unexpected synthetic speech duration")
    pcm += bytes(-len(pcm) % FRAME)
    return [pcm[i:i + FRAME] for i in range(0, len(pcm), FRAME)]


def rss(pid):
    # Only the service and its one Piper subprocess belong to this test.
    # The pre-existing llama.cpp daemons have independent process lifetimes.
    root = Path("/proc") / str(pid)
    children = set()
    for path in root.glob("task/*/children"):
        try:
            children.update(path.read_text().split())
        except FileNotFoundError:
            pass  # A completed short-lived task may vanish during enumeration.
    require(len(children) == 1, "expected a single Piper process")
    page_kib = os.sysconf("SC_PAGE_SIZE") // 1024

    def mib(process):
        pages = int((Path("/proc") / str(process) / "statm").read_text().split()[1])
        return round(pages * page_kib / 1024, 2)

    return mib(pid), mib(children.pop())


def ms(start, end):
    return round((end - start) * 1000, 2) if start and end else None


@dataclass
class Turn:
    number: int
    prompt: str
    expected: int
    interrupt: str = ""
    started: float = 0
    onset: float = 0
    transcript: float = 0
    final: float = 0
    planning: bool = False
    token: float = 0
    finished: float = 0
    playback: bool = False
    pcm: float = 0
    size: int = 0
    heard: str = ""
    answer: str = ""
    overlap: bool = False

    def ready(self):
        if not (self.final and self.planning and self.token and self.answer):
            return False
        if self.interrupt == "token":
            return True
        if self.interrupt == "pcm":
            return self.pcm != 0
        return self.finished and self.size >= 9600

    def row(self, cleared):
        hit = None
        diagnostics = {}
        if self.expected:
            # Only bounded numeric tokens from synthetic math replies, never
            # model-generated sentences or background worker output.
            tokens = NUMBER.findall(self.answer.lower())
            numbers = [int(t) if t.isdecimal() else WORDS.index(t) for t in tokens]
            diagnostics["answer_numbers"] = numbers[:12]
            hit = bool(numbers) and self.expected == numbers[-1]
        return dict(turn=self.number, prompt=self.prompt, heard=self.heard, expected=self.expected or None,
                    hit=hit, **diagnostics, worker_overlap=self.overlap, interrupt=self.interrupt or None,
                    interrupted_stream=bool(self.interrupt and not self.finished),
                    first_transcript_ms=ms(self.started, self.transcript),
                    final_ms=ms(self.started, self.final), final_to_token_ms=ms(self.final, self.token),
                    final_to_pcm_ms=ms(self.final, self.pcm), final_to_reply_ms=ms(self.final, self.finished),
                    onset_to_clear_ms=ms(self.started, self.onset),
                    audio_ms=round(self.size / 48, 1),
                    pcm_remaining_ms=round(max(0, self.size / 48 - (cleared - self.pcm) * 1000), 1))


class Probe:
    def __init__(self, ws, pid):
        self.ws, self.pid = ws, pid
        self.active = self.pending = None
        self.rows, self.memory = [], []
        self.jobs = {}
        self.mic = self.stopping = self.stopped = False

    async def send(self, **message):
        await self.ws.send(json.dumps(message))

    def finish(self, when):
        if self.active:
            turn = self.active
            require(turn.ready(), "unplanned interruption or incomplete reply")
            row = turn.row(when)
            self.rows.append(row)
            report(**row)
            self.active = None

    def update(self, raw):
        now = monotonic()
        turn = self.active
        if isinstance(raw, bytes):
            require(turn and turn.playback and turn.token, "stale PCM after clear")
            require(raw and len(raw) % 2 == 0, "invalid PCM packet")
            turn.pcm = turn.pcm or now
            turn.size += len(raw)
            return
        event = json.loads(raw)
        kind = event["type"]
        if kind == "error":
            # Never log server-provided error text, paths or credentials.
            message = event["message"].lower()
            category = next((key for key in ["model", "voice", "speech", "task", "planner", "mic", "worker"]
                             if key in message), "server")
            raise Check(category + " error")
        if kind == "action":
            raise Check("unexpected desktop action in conversational preview")
        if kind == "mic":
            require(event["enabled"] != self.mic and (event["enabled"] or self.stopping),
                    "unexpected microphone restart or loss")
            self.mic = event["enabled"]
        elif kind == "tasks":
            self.jobs = {item["id"]: item["status"] for item in event["items"]}
            for job in event["items"]:
                require(job["status"] in {"queued", "running", "done"}, "background job failed")
                require(job["status"] != "done" or job["output"].strip(), "empty worker reply")
            if turn and "running" in self.jobs.values():
                turn.overlap = True
        elif kind == "clear_audio":
            self.finish(now)
            if self.stopping:
                self.stopped = True
                return
            require(self.pending is not None, "unexpected speech boundary")
            self.active, self.pending = self.pending, None
            self.active.onset = now
            self.active.overlap = "running" in self.jobs.values()
        elif kind == "transcript":
            require(turn and not turn.final, "stale transcript")
            if event["text"].strip():
                turn.transcript = turn.transcript or now
                turn.heard = " ".join(event["text"].split())[:100]
            if event["final"]:
                require(event["text"].strip(), "empty final transcript")
                turn.final = now
        elif kind == "metric":
            require(turn, "metric outside a spoken turn")
            if event["label"] == "Model start":
                turn.planning = True
            elif event["label"] == "First token":
                require(turn.final and not turn.token, "stale or duplicate first token")
                turn.token = now
            elif event["label"] == "First audio":
                require(turn.token and not turn.playback, "stale or duplicate speech marker")
                turn.playback = True
        elif kind == "reply":
            require(turn and turn.token and not turn.finished, "unexpected model reply")
            turn.answer = event["text"].strip()
            if event["final"]:
                turn.finished = now
                require(turn.answer, "empty model reply")

    async def listen(self):
        while True:
            self.update(await self.ws.recv())

    async def drive(self, fixtures, turns):
        await self.send(type="tts", enabled=True)
        await self.send(type="mic", enabled=True)
        deadline = monotonic() + 3
        while not self.mic:
            require(monotonic() < deadline, "microphone handshake timeout")
            await asyncio.sleep(0.01)

        tick = monotonic()
        for i in range(turns):
            block, index = divmod(i, 5)
            first, value = ("three", 6) if block % 2 else ("two", 4)
            plan = [(first, value, ""), ("follow", value + 1, ""), ("two", 4, ""),
                    ("story", 0, "pcm" if block % 2 else "token"), ("two", 4, "")]
            turn = Turn(i + 1, *plan[index])
            if not index:
                await self.send(type="task", op="submit",
                                objective=f"Give the square of {block + 2} in one short sentence.")
            self.pending = turn
            frames = fixtures[turn.prompt]
            offset = 0
            while not turn.ready() or offset < len(frames):
                await asyncio.sleep(max(0, tick - monotonic()))
                now = monotonic()
                require(now - tick < 0.25, "test input scheduling overrun")
                tick = max(tick + 0.02, now)
                turn.started = turn.started or now
                require(now - turn.started < 14, "spoken turn timeout")
                await self.ws.send(frames[offset] if offset < len(frames) else SILENCE)
                offset += 1
            if not turn.interrupt:
                self.memory.append(rss(self.pid))

        deadline = monotonic() + 12
        while len(self.jobs) != turns // 5 or any(v != "done" for v in self.jobs.values()):
            require(monotonic() < deadline, "worker completion timeout")
            await asyncio.sleep(0.02)
        self.stopping = True
        await self.send(type="stop")
        deadline = monotonic() + 3
        while not self.stopped or self.mic:
            require(monotonic() < deadline, "stop timeout")
            await asyncio.sleep(0.01)

    async def run(self, fixtures, turns):
        tasks = [asyncio.create_task(self.listen()), asyncio.create_task(self.drive(fixtures, turns))]
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


def distribution(rows, key):
    samples = sorted(row[key] for row in rows if row[key] is not None)
    if not samples:
        return {"n": 0}
    return {"n": len(samples), "median": round(median(samples), 2),
            "p95": samples[math.ceil(0.95 * len(samples)) - 1], "max": samples[-1]}


def summarize(probe, turns, started):
    rows = probe.rows
    require(len(rows) == turns, "incomplete session")
    ordinary = [row for row in rows if not row["interrupt"]]
    interruptions = [row for row in rows if row["interrupt"]]
    direct = [row for row in ordinary if row["prompt"] != "follow"]
    context = [row for row in ordinary if row["prompt"] == "follow"]
    totals = [a + b for a, b in probe.memory]
    # Four completed turns per block. Skip first allocation peaks, compare
    # entire blocks rather than individual allocator high-water samples.
    warm = median(totals[4:8])
    tail = median(totals[-4:])
    growth = round(tail - warm, 2)
    completed = sum(row["interrupted_stream"] for row in interruptions)
    overlap = sum(row["worker_overlap"] for row in rows)
    answered = sum(row["hit"] for row in direct)
    followed = sum(row["hit"] for row in context)
    report(summary=True, turns=turns, seconds=round(monotonic() - started, 2),
           arithmetic=[answered, len(direct)], context=[followed, len(context)],
           interrupted_streams=[completed, len(interruptions)],
           interrupted_with_pending_pcm=sum(row["pcm_remaining_ms"] > 0 for row in interruptions),
           workers=len(probe.jobs), worker_overlap_turns=overlap,
           first_transcript_ms=distribution(rows, "first_transcript_ms"),
           final_to_token_ms=distribution(ordinary, "final_to_token_ms"),
           final_to_pcm_ms=distribution(ordinary, "final_to_pcm_ms"),
           final_to_reply_ms=distribution(ordinary, "final_to_reply_ms"),
           recovery_pcm_ms=distribution(rows[4::5], "final_to_pcm_ms"),
           recovery_clear_ms=distribution(rows[4::5], "onset_to_clear_ms"),
           rss_mib={"warm": round(warm, 2), "tail": round(tail, 2), "growth": growth,
                    "peak": round(max(totals), 2), "app_peak": max(a for a, _ in probe.memory),
                    "piper_peak": max(b for _, b in probe.memory)})
    require(completed == len(interruptions), "a requested interruption missed the streaming reply")
    require(overlap, "no concurrent worker observed during speech")
    require(answered == len(direct), "an arithmetic answer missed the expected result")
    require(followed == len(context), "a follow-up missed the expected result")
    require(growth <= 96, "service and Piper RSS grew by more than 96 MiB")


async def session(args):
    require(Path("/proc/self/statm").is_file(), "use a Linux host with /proc")
    with tempfile.TemporaryDirectory() as home:
        env = local_env(home)
        fixtures = {name: audio(prompt) for name, prompt in PROMPTS.items()}
        app = await asyncio.create_subprocess_exec(
            str(Path(args.binary).resolve()), "--launcher", env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        probe = None
        try:
            line = (await asyncio.wait_for(app.stdout.readline(), 20)).decode().strip()
            origin, _, token = line.partition("/#token=")
            require(re.fullmatch(r"http://127\.0\.0\.1:[0-9]{2,5}", origin) and token,
                    "no local launcher session")
            # New websockets clients otherwise honor machine proxy settings.
            os.environ["no_proxy"] = os.environ["NO_PROXY"] = "*"
            async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                          open_timeout=5, close_timeout=2) as ws:
                probe = Probe(ws, app.pid)
                await probe.send(type="auth", token=token)
                ready = json.loads(await asyncio.wait_for(ws.recv(), 5))
                require(ready.get("type") == "ready" and ready["live"] is False
                        and all(ready[key] for key in ("local_asr", "voice", "agent", "tts", "tasks")),
                        "expected preview, local recognition, planner, Piper and workers")
                started = monotonic()
                await asyncio.wait_for(probe.run(fixtures, args.turns), 20 + 6 * args.turns)
                summarize(probe, args.turns, started)
        except Exception as error:
            if probe:
                turn = probe.pending or probe.active
                if turn:
                    report(failed_turn=turn.number, prompt=turn.prompt, heard=turn.heard,
                           final=bool(turn.final), token=bool(turn.token), pcm_bytes=turn.size)
            if isinstance(error, Check):
                raise
            raise Check(type(error).__name__) from None
        finally:
            app.stdin.close()
            try:
                await asyncio.wait_for(app.wait(), 5)
            except asyncio.TimeoutError:
                app.kill()
                await app.wait()
                raise Check("launcher did not stop on EOF") from None
        require(app.returncode == 0, "launcher failed to exit cleanly")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    parser.add_argument("--turns", type=int, choices=range(20, 61, 5), default=20)
    try:
        asyncio.run(session(parser.parse_args()))
    except Exception as error:
        report(status="failed", reason=str(error) if isinstance(error, Check) else type(error).__name__)
        raise SystemExit(1) from None
    report(status="passed")
