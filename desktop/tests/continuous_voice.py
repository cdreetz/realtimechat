"""Paced synthetic speech in one preview session on an isolated local Linux model host."""
import argparse
import asyncio
from dataclasses import dataclass, field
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


def local_env(home, workers=True, managed=False, remote=False):
    # Explicit positive allowlist. No inherited API keys, proxy, task store
    # or desktop session. Managed inference must not mix in provider URLs.
    env = {"HOME": home, "RT_STATE_DIR": str(Path(home) / "tasks")}
    if remote:
        require(not managed, "choose either --remote or --managed")
        for key in ("RT_REMOTE_BASE_URL", "RT_REMOTE_API_KEY", "RT_REMOTE_MODEL"):
            require(os.environ.get(key), "missing " + key)
            env[key] = os.environ[key]
        match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/v1/?", env["RT_REMOTE_BASE_URL"])
        require(match and int(match[1]) <= 65535, "use a loopback gateway or tunnel")
        return env
    files = ("RT_WHISPER_MODEL", "RT_PIPER_PYTHON", "RT_PIPER_MODEL")
    if managed:
        for key in ("RT_CHAT_BASE_URL", "RT_WORKER_BASE_URL"):
            require(key not in os.environ, "unset " + key + " for --managed")
        files += ("RT_LLAMA_SERVER", "RT_GGUF_MODEL")
    for key in files:
        path = Path(os.getenv(key, ""))
        require(path.is_absolute() and path.is_file(), "set an absolute path for " + key)
        env[key] = str(path)
    if managed:
        require(os.access(env["RT_LLAMA_SERVER"], os.X_OK), "RT_LLAMA_SERVER must be executable")
        return env
    for kind in (("CHAT", "WORKER") if workers else ("CHAT",)):
        base = f"RT_{kind}_BASE_URL"
        model = f"RT_{kind}_MODEL"
        address = os.getenv(base, "").rstrip("/")
        match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/v1", address)
        require(match and int(match[1]) <= 65535, "expected http://127.0.0.1:PORT/v1 for " + base)
        env[base] = address
        env[model] = os.getenv(model, os.getenv("RT_CHAT_MODEL", "qwen"))
        require(re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", env[model]), "expected local alias for " + model)
    if workers:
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


def child_pids(root):
    children = set()
    for path in root.glob("task/*/children"):
        try:
            children.update(path.read_text().split())
        except FileNotFoundError:
            pass  # A completed short-lived task may vanish during enumeration.
    return children


def rss(pid, managed=False, proc=Path("/proc"), standby=False, remote=False):
    # Traverse only descendants of our preview launcher. RSS can include
    # shared pages. Keep both managed servers outside the app + Piper gate.
    children = child_pids(proc / str(pid))
    page_kib = os.sysconf("SC_PAGE_SIZE") // 1024

    def mib(process):
        pages = int((proc / str(process) / "statm").read_text().split()[1])
        return round(pages * page_kib / 1024, 2)

    if remote:
        require(not children, "remote client unexpectedly started a local process")
        return mib(pid), 0
    if not managed:
        require(len(children) == 1, "expected a single Piper process")
        return mib(pid), mib(children.pop())

    piper, servers, monitors = [], {}, 0
    for child in children:
        # Never log argv. Only inspect known launcher signatures and roles.
        argv = (proc / child / "cmdline").read_bytes().rstrip(b"\0").split(b"\0")
        if argv[1:2] == [b"--local-model-child"]:
            role = argv[-1]
            require(role in (b"fg", b"bg") and role not in servers, "invalid model monitor role")
            owned = child_pids(proc / child)
            require(len(owned) == 1, "expected one server per model monitor")
            servers[role] = mib(owned.pop())
            monitors += mib(child)
        elif len(argv) >= 5 and argv[1:4] == [b"-I", b"-u", b"-c"] and b"RTPIPER1" in argv[4]:
            piper.append(child)
        else:
            raise Check("unknown preview subprocess")
    expected = {b"fg"} if standby else {b"fg", b"bg"}
    require(len(piper) == 1 and set(servers) == expected, "unexpected managed process tree")
    return mib(pid), mib(piper[0]), servers[b"fg"], servers.get(b"bg", 0), round(monitors, 2)


def ms(start, end):
    return round((end - start) * 1000, 2) if start and end else None


class WorkerClock:
    """Union of observed running intervals, independent of audio boundaries."""

    def __init__(self):
        self.since = None
        self.intervals = []

    def update(self, now, running):
        if running and self.since is None:
            self.since = now
        elif not running and self.since is not None:
            self.intervals.append((self.since, now))
            self.since = None

    def overlap_ms(self, start, end):
        if not start or not end:
            return None
        total = sum(max(0, min(end, right) - max(start, left))
                    for left, right in self.intervals)
        if self.since is not None:
            total += max(0, end - max(start, self.since))
        return round(total * 1000, 3)


@dataclass
class Turn:
    number: int
    prompt: str
    expected: int
    interrupt: str = ""
    started: float = 0
    fixture_end: float = 0
    onset: float = 0
    transcript: float = 0
    final: float = 0
    starts: list = field(default_factory=list)
    speculative: int = 0
    token: float = 0
    finished: float = 0
    playback: bool = False
    pcm: float = 0
    size: int = 0
    heard: str = ""
    answer: str = ""
    memory: tuple = ()

    def ready(self):
        if not (self.final and self.starts and self.token and self.answer):
            return False
        if self.interrupt == "token":
            return True
        if self.interrupt == "pcm":
            return self.pcm != 0
        return self.finished and self.size >= 9600

    def row(self, cleared, workers):
        require(self.fixture_end >= self.started > 0, "missing fixture boundary")
        # This harness rejects tools, so a successful turn has exactly one
        # winning request. A pre-final winner implies reuse in the engine.
        # The wire protocol cannot reveal provider prompt-cache behavior.
        attempts = len(self.starts)
        require(0 < attempts <= 3 and self.speculative <= 2
                and attempts - self.speculative in (0, 1), "unexpected planner attempts")
        reused = attempts == self.speculative
        last = self.starts[-1]
        # During a token interruption PCM can arrive after the next input
        # started, before clear_audio. The harness did not wait for that PCM.
        waited_pcm = self.pcm if self.pcm <= self.fixture_end else 0
        windows = {
            "fixture": workers.overlap_ms(self.started, self.fixture_end),
            "final_to_token": workers.overlap_ms(self.final, self.token),
            "final_to_pcm": workers.overlap_ms(self.final, waited_pcm),
            "token_to_pcm": workers.overlap_ms(self.token, waited_pcm),
        }
        memory = dict(zip(("app", "piper"), self.memory)) if self.memory else None
        if len(self.memory) > 2:
            memory["managed"] = dict(zip(("foreground", "background", "monitors"), self.memory[2:]))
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
                    hit=hit, **diagnostics, worker_overlap=windows["fixture"] > 0,
                    worker_overlap_ms=windows, fixture_ms=ms(self.started, self.fixture_end),
                    planner_starts_ms=[ms(self.started, t) for t in self.starts],
                    planner_attempts=attempts, speculative_attempts=self.speculative,
                    plan_reused=reused, reuse_lead_ms=ms(last, self.final) if reused else None,
                    last_start_to_token_ms=ms(last, self.token),
                    token_to_pcm_ms=ms(self.token, self.pcm), rss_mib=memory,
                    interrupt=self.interrupt or None,
                    interrupted_stream=bool(self.interrupt and not self.finished),
                    first_transcript_ms=ms(self.started, self.transcript),
                    final_ms=ms(self.started, self.final), final_to_token_ms=ms(self.final, self.token),
                    final_to_pcm_ms=ms(self.final, self.pcm), final_to_reply_ms=ms(self.final, self.finished),
                    onset_to_clear_ms=ms(self.started, self.onset),
                    audio_ms=round(self.size / 48, 1),
                    pcm_remaining_ms=round(max(0, self.size / 48 - (cleared - self.pcm) * 1000), 1))


class Probe:
    def __init__(self, ws, pid, workers=True, managed=False, remote=False):
        self.ws, self.pid = ws, pid
        self.active = self.pending = None
        self.rows = []
        self.workers = workers
        self.managed = managed
        self.remote = remote
        self.model_ready = {}
        self.standby = False
        self.submitted = 0
        self.warming = 0
        self.startup = None
        self.worker_clock = WorkerClock()
        self.jobs = {}
        self.mic = self.stopping = self.stopped = False
        self.reply_before_first_pcm = {"ordinary": 0, "story": 0}

    async def send(self, **message):
        await self.ws.send(json.dumps(message))

    async def wait_models(self, launched):
        panel = monotonic()
        # The server may send the initial task snapshot before model status.
        # Use the normal receiver so errors and unexpected jobs are not lost.
        while "foreground" not in self.model_ready or not (self.standby or "background" in self.model_ready):
            self.update(await self.ws.recv())
        ready = None if self.standby else max(self.model_ready.values())
        self.startup = dict(launch_to_panel=ms(launched, panel),
                            launch_to_foreground=ms(launched, self.model_ready["foreground"]),
                            launch_to_background=ms(launched, self.model_ready.get("background")),
                            launch_to_both=ms(launched, ready), panel_to_both=ms(panel, ready),
                            observed_warming=ms(self.warming, self.model_ready["foreground"]))

    def finish(self, when):
        if self.active:
            turn = self.active
            require(turn.ready(), "unplanned interruption or incomplete reply")
            row = turn.row(when, self.worker_clock)
            self.rows.append(row)
            report(**row)
            self.active = None

    def update(self, raw):
        now = monotonic()
        turn = self.active
        if isinstance(raw, bytes):
            require(turn and turn.playback and turn.token, "stale PCM after clear")
            require(raw and len(raw) % 2 == 0, "invalid PCM packet")
            # Count only observed pairs, in wire order. A First audio marker
            # is not a packet and rounded timestamps can compare equal.
            if not turn.pcm and turn.finished:
                self.reply_before_first_pcm["story" if turn.interrupt else "ordinary"] += 1
            turn.pcm = turn.pcm or now
            turn.size += len(raw)
            return
        event = json.loads(raw)
        kind = event["type"]
        if kind == "inference":
            require(self.managed, "unexpected managed inference status")
            for role in ("foreground", "background"):
                phase = event.get(role)
                require(phase in ("loading", "warming", "ready", "restarting", "failed")
                        or (role == "background" and phase == "standby"),
                        "invalid managed inference status")
                require(phase != "failed", "managed " + role + " failed")
                require(role not in self.model_ready or phase == "ready",
                        "managed " + role + " degraded after readiness")
                if role == "foreground" and phase == "warming":
                    self.warming = self.warming or now
                if role == "background":
                    if self.standby and phase != "standby":
                        require(self.submitted, "worker started before submission")
                    self.standby = phase == "standby"
                    if phase == "ready" and role not in self.model_ready and self.submitted:
                        self.startup["first_submit_to_background"] = ms(self.submitted, now)
                if phase == "ready":
                    self.model_ready.setdefault(role, now)
            return
        if kind == "error":
            # Never log server-provided error text, paths or credentials.
            message = event["message"].lower()
            # A forwarded HTTP failure, a transport timeout and an invalid
            # stream require different diagnoses. Keep diagnostics finite.
            for prefix, category in (
                ("planner http 429 ", "planner throttled"),
                ("planner http 502 ", "planner upstream failure"),
                ("planner http 503 ", "planner unavailable"),
                ("planner connection failed or timed out.", "planner connection failure"),
                ("lost planner stream.", "planner stream lost"),
                ("incomplete planner stream.", "planner incomplete stream"),
                ("planner reported a stream error.", "planner stream error"),
            ):
                if message.startswith(prefix):
                    raise Check(category)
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
            require(self.workers or not self.jobs, "unexpected worker in no-worker run")
            for job in event["items"]:
                require(job["status"] in {"queued", "running", "done"}, "background job failed")
                require(job["status"] != "done" or job["output"].strip(), "empty worker reply")
            self.worker_clock.update(now, "running" in self.jobs.values())
        elif kind == "clear_audio":
            self.finish(now)
            if self.stopping:
                self.stopped = True
                return
            require(self.pending is not None, "unexpected speech boundary")
            self.active, self.pending = self.pending, None
            self.active.onset = now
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
                require(not turn.token and len(turn.starts) < 3, "unexpected planner attempt")
                turn.starts.append(now)
                turn.speculative += int(not turn.final)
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
        require(not self.managed or self.startup is not None, "managed inference not ready")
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
            if self.workers and not index:
                self.submitted = self.submitted or monotonic()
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
            # The previous turn stays active for stale-audio checks until
            # clear_audio, even after a new worker or input has started.
            # End its overlap window before submitting anything for the next.
            turn.fixture_end = monotonic()
            if not turn.interrupt:
                turn.memory = rss(self.pid, self.managed, standby=self.standby, remote=self.remote)

        deadline = monotonic() + 12
        expected = turns // 5 if self.workers else 0
        while len(self.jobs) != expected or any(v != "done" for v in self.jobs.values()):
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


def memory_summary(rows):
    require(len(rows) >= 8 and all(row["rss_mib"] for row in rows), "missing RSS samples")
    app = [row["rss_mib"]["app"] for row in rows]
    piper = [row["rss_mib"]["piper"] for row in rows]

    def blocks(samples):
        # Four completed turns per block. Skip first-use allocation peaks.
        warm, tail = median(samples[4:8]), median(samples[-4:])
        return dict(warm=round(warm, 2), tail=round(tail, 2), growth=round(tail - warm, 2),
                    peak=round(max(samples), 2))

    summary = dict(**blocks([a + b for a, b in zip(app, piper)]), app_peak=max(app),
                   piper_peak=max(piper), app=blocks(app), piper=blocks(piper))
    if any("managed" in row["rss_mib"] for row in rows):
        require(all("managed" in row["rss_mib"] for row in rows), "missing managed RSS samples")
        summary["managed"] = {role: blocks([row["rss_mib"]["managed"][role] for row in rows])
                              for role in ("foreground", "background", "monitors")}
    return summary


def interruption_outcomes(interruptions):
    # Four disjoint states at clear_audio. Remaining PCM is the existing
    # normal-speed estimate, not a measurement of a hardware playback queue.
    # Separate a drained estimate from a turn that never delivered PCM.
    finished = [row for row in interruptions if not row["interrupted_stream"]]
    audible = [row for row in finished if row["final_to_pcm_ms"] is not None]
    pending = sum(row["pcm_remaining_ms"] > 0 for row in audible)
    return dict(before_text_finished=len(interruptions) - len(finished),
                finished_with_pending_pcm=pending,
                finished_with_pcm_drained=len(audible) - pending,
                finished_without_observed_pcm=len(finished) - len(audible))


def summarize(probe, turns, started):
    rows = probe.rows
    require(len(rows) == turns, "incomplete session")
    ordinary = [row for row in rows if not row["interrupt"]]
    interruptions = [row for row in rows if row["interrupt"]]
    direct = [row for row in ordinary if row["prompt"] != "follow"]
    context = [row for row in ordinary if row["prompt"] == "follow"]
    memory = memory_summary(ordinary)
    completed = sum(row["interrupted_stream"] for row in interruptions)
    overlap = sum(row["worker_overlap"] for row in rows)
    waits = {key: sum(row["worker_overlap_ms"][key] > 0 for row in ordinary)
             for key in ("final_to_token", "final_to_pcm", "token_to_pcm")}
    attempts = sum(row["planner_attempts"] for row in ordinary)
    reused = sum(row["plan_reused"] for row in ordinary)
    speculative = sum(row["speculative_attempts"] for row in ordinary)
    answered = sum(row["hit"] for row in direct)
    followed = sum(row["hit"] for row in context)
    startup = {"managed_startup_ms": probe.startup} if probe.managed else {}
    report(summary=True, turns=turns, seconds=round(monotonic() - started, 2), **startup,
           remote=probe.remote,
           arithmetic=[answered, len(direct)], context=[followed, len(context)],
           interrupted_streams=[completed, len(interruptions)],
           interrupted_with_pending_pcm=sum(row["pcm_remaining_ms"] > 0 for row in interruptions),
           interruption_outcomes=interruption_outcomes(interruptions),
           reply_before_first_pcm=probe.reply_before_first_pcm,
           workers_enabled=probe.workers, workers=len(probe.jobs), worker_overlap_turns=overlap,
           worker_wait_turns=waits,
           planner=dict(turns=len(ordinary), attempts=attempts, speculative=speculative,
                        reused=reused, discarded=speculative - reused,
                        reuse_lead_ms=distribution(ordinary, "reuse_lead_ms"),
                        last_start_to_token_ms=distribution(ordinary, "last_start_to_token_ms")),
           first_transcript_ms=distribution(rows, "first_transcript_ms"),
           final_to_token_ms=distribution(ordinary, "final_to_token_ms"),
           final_to_pcm_ms=distribution(ordinary, "final_to_pcm_ms"),
           token_to_pcm_ms=distribution(ordinary, "token_to_pcm_ms"),
           final_to_reply_ms=distribution(ordinary, "final_to_reply_ms"),
           recovery_pcm_ms=distribution(rows[4::5], "final_to_pcm_ms"),
           recovery_clear_ms=distribution(rows[4::5], "onset_to_clear_ms"),
           rss_mib=memory)
    require(completed == len(interruptions), "a requested interruption missed the streaming reply")
    if probe.workers:
        require(not probe.managed or "background" in probe.model_ready, "worker model never ready")
        require(overlap, "no concurrent worker observed during speech")
    else:
        require(not probe.jobs and not overlap, "unexpected background work")
    require(answered == len(direct), "an arithmetic answer missed the expected result")
    require(followed == len(context), "a follow-up missed the expected result")
    require(memory["growth"] <= 96, "service and Piper RSS grew by more than 96 MiB")


async def session(args):
    require(Path("/proc/self/statm").is_file(), "use a Linux host with /proc")
    with tempfile.TemporaryDirectory() as home:
        # piper_retention.py also calls this helper in external-server mode.
        managed = getattr(args, "managed", False)
        remote = getattr(args, "remote", False)
        env = local_env(home, workers=not args.no_workers, managed=managed, remote=remote)
        fixtures = {name: audio(prompt) for name, prompt in PROMPTS.items()}
        launched = monotonic()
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
                probe = Probe(ws, app.pid, workers=not args.no_workers, managed=managed, remote=remote)
                await probe.send(type="auth", token=token)
                ready = json.loads(await asyncio.wait_for(ws.recv(), 5))
                require(ready.get("type") == "ready" and ready["live"] is False
                        and ready.get("remote", False) is remote and ready["local_asr"] is not remote
                        and all(ready[key] for key in ("voice", "agent", "tts"))
                        and (args.no_workers or ready["tasks"]), "missing preview capabilities")
                if managed:
                    try:
                        await asyncio.wait_for(probe.wait_models(launched), 95)
                    except asyncio.TimeoutError:
                        raise Check("managed inference readiness timeout") from None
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
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    parser.add_argument("--turns", type=int, choices=range(20, 61, 5), default=20)
    parser.add_argument("--managed", action="store_true",
                        help="use RT_LLAMA_SERVER + RT_GGUF_MODEL and wait for the foreground planner")
    parser.add_argument("--remote", action="store_true",
                        help="use only RT_REMOTE_* against a private loopback inference gateway")
    parser.add_argument("--no-workers", action="store_true",
                        help="omit task submissions and reject any observed worker jobs")
    try:
        asyncio.run(session(parser.parse_args()))
    except Exception as error:
        report(status="failed", reason=str(error) if isinstance(error, Check) else type(error).__name__)
        raise SystemExit(1) from None
    report(status="passed")
