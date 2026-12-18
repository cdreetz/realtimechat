"""Paced single-utterance preview pairs against two local CUDA gateways.

From desktop/ with RT_GATEWAY_TOKEN set and websockets 10+ installed:
    python3 -B tests/pace_context.py --binary target/release/realtime-desktop \
        --base-pid "$BASE_PID" --wide-pid "$WIDE_PID" --base-port 9041 --wide-port 9042 \
        --clip /tmp/action.pcm --clips /tmp/rt-mid-controls --iterations 2

Fixture 0 is action.pcm. Other numeric IDs are correction turns. Times are
milliseconds since sending frame 1 including the controls' 300 ms lead.
Commit and ASR times are observed on the loopback relay, dispatch and done
on the preview controller. Each helper gets only one synthetic utterance.
The local planner stub can emit no tools. No microphone, TTS or live actions.
"""
import argparse
import asyncio
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
from time import monotonic

import websockets

import asr_mid as mid
from pace_context_relay import Relay, MODEL, identity, listener, require


FRAME = 960
PREVIEW = "Preview only. No desktop changes."
# Exact correction-H200 eSpeak split frames (before the prepended silence)
# and lengths of the injected run of zero frames. Check these against PCM.
SPLITS = {7: (104, 5), 12: (81, 7)}


def fixtures(args):
    for name, raw, expected, digest in mid.fixtures(args):
        case = 0 if name == "action" else int(name[1:])
        split = None
        if case in SPLITS:
            n, gap = SPLITS[case]
            split = n + 15
            require(raw[(split - gap) * FRAME:split * FRAME] == bytes(gap * FRAME))
        yield case, raw, expected, digest, split


def elapsed(start, now):
    return round((now - start) * 1000, 3) if start is not None and now is not None else None


def delta(start, end):
    return round(end - start, 3) if start is not None and end is not None else None


def cues(case, text):
    words = re.findall("[a-z]+", text.lower())
    targets = {0: ("calculator", "and", "editor", "left"), 6: ("not", "launch", "calculator"),
               7: ("actually", "maximize"), 11: ("never", "move", "editor"),
               12: ("actually", "notes", "left")}
    it = iter(words)
    return all(word in it for word in targets[case])


def slot(action, expected):
    """An unexpected action is 0. Never return its payload to the log."""
    for i, label in enumerate(expected, 1):
        if action == dict(zip(("kind", "app", "layout"), label.split("."))):
            return i
    return 0


class Trace:
    def __init__(self, case, expected):
        self.case, self.expected = case, expected
        self.hearing = self.revision = self.final = self.stop = None
        self.last_cues = self.final_nonempty = False
        self.markers, self.partials, self.actions = {}, [], []
        self.observed = []
        self.pending, self.ids = {}, set()
        self.plans = self.previews = self.sent = 0
        self.late = 0

    def transcript(self, item, at):
        require(self.hearing is not None and self.final is None and self.stop is None)
        text = item["text"]
        require(isinstance(text, str) and type(item["final"]) is bool)
        self.last_cues = cues(self.case, text)
        if item["final"]:
            self.final, self.final_nonempty = at, bool(text.strip())
            return
        self.observed.append(text)
        if not text.strip():
            return
        self.partials.append(at)
        indicators = mid.markers(text)
        indicators["cue"] = self.last_cues
        for marker, present in indicators.items():
            if present:
                self.markers.setdefault(marker, at)

    def action(self, item, at):
        key, status, payload, early = item["id"], item["status"], item["action"], item["early"]
        require(type(key) is int and type(early) is bool and isinstance(payload, dict))
        if status in ("running", "approval"):
            require(key not in self.ids and not self.pending)
            self.ids.add(key)
            request = dict(slot=slot(payload, self.expected), status=status, early=early, at_ms=at,
                           partial_number=len(self.partials) if self.final is None else None,
                           after_cue=self.last_cues, after_revision=self.revision is not None,
                           before_final=self.final is None)
            self.actions.append(request)
            self.pending[key] = (payload, request)
            return
        require(key in self.pending and status in ("done", "cancelled", "failed"))
        action, request = self.pending.pop(key)
        require(action == payload and request["early"] == early)
        require(status != "done" or item.get("detail") == PREVIEW)
        request.update(status=status, terminal_ms=at)

    def result(self, relay, start, raw):
        dispatch = self.actions[0] if self.actions else None
        first = dispatch["at_ms"] if dispatch else None
        done = next((a["terminal_ms"] for a in self.actions if a["status"] == "done"), None)
        part = dispatch["partial_number"] if dispatch else None
        commit = elapsed(start, relay.commit)
        wire_final = elapsed(start, relay.final[0]) if relay.final else None
        offset = raw.find(relay.pcm)
        require(offset >= 0 and not offset % FRAME and not self.pending)
        # A final supersedes queued stale partials. The panel must have
        # received an ordered prefix; never assign a stale result to it.
        require(self.observed == [text for _, text in relay.partials[:len(self.observed)]])
        complete = (commit is not None and wire_final is not None and self.final_nonempty
                    and self.stop is None and len(self.partials) > 0)
        correct = ([a["slot"] for a in self.actions] == list(range(1, len(self.expected) + 1))
                   and all(a["status"] == "done" for a in self.actions))
        risk = any(a["early"] != a["before_final"] or a["before_final"] and (not a["slot"]
                   or not self.expected[a["slot"] - 1].startswith("open_app.")) for a in self.actions)
        early = bool(dispatch and part and dispatch["early"] and done is not None
                     and self.final is not None and done < self.final)
        return dict(complete=complete, exact_actions=correct, final_cue=self.last_cues if self.final else False,
                    unexpected_stop_ms=self.stop, unsafe_early=risk, early_done=early, actions=self.actions,
                    previews=self.previews, model_starts=self.plans, stub_requests=relay.planner_calls,
                    frames_sent=self.sent, max_late_ms=round(self.late, 3), hearing_ms=self.hearing,
                    correction_input_ms=self.revision, first_pcm_to_asr_ms=elapsed(start, relay.first_pcm),
                    partial_ms=self.partials, first_partial_ms=next(iter(self.partials), None),
                    first_target_ms=self.markers.get("target"),
                    first_conjunction_ms=self.markers.get("conjunction"), first_cue_ms=self.markers.get("cue"),
                    first_correction_ms=self.markers.get("correction"), first_negation_ms=self.markers.get("negation"),
                    wire_partial_ms=[elapsed(start, t) for t, _ in relay.partials],
                    undelivered_partials=len(relay.partials) - len(self.observed),
                    gated_start_frame=offset // FRAME, gated_frames=len(relay.pcm) // FRAME,
                    gated_sha256=sha256(relay.pcm).hexdigest(),
                    commit_ms=commit, wire_final_ms=wire_final, final_ms=self.final,
                    commit_to_final_ms=delta(commit, self.final), first_dispatch_ms=first,
                    partial_to_dispatch_ms=delta(self.partials[part - 1], first) if part else None,
                    dispatch_to_done_ms=delta(first, done), first_done_ms=done, before_final_ms=delta(done, self.final))


async def receive(ws):
    raw = await asyncio.wait_for(ws.recv(), 8)
    require(isinstance(raw, str))
    item = json.loads(raw)
    require(item["type"] not in ("error", "speech_link", "task_status", "native_stop"))
    if item["type"] == "tasks":
        require(item["items"] == [])
    return item


async def send_pcm(ws, start, trace, raw, split):
    for i in range(len(raw) // FRAME):
        target = start + i * .02
        if i:
            await asyncio.sleep(max(0, target - monotonic()))
        now = monotonic()
        trace.late = max(trace.late, (now - target) * 1000)
        require(trace.late < 250)
        if i == split:
            trace.revision = elapsed(start, now)
        await ws.send(raw[i * FRAME:(i + 1) * FRAME])
        trace.sent += 1


async def measure(ws, relay, fixture):
    case, raw, expected, _, split = fixture
    trace = Trace(case, expected)
    start = monotonic()
    sender = asyncio.create_task(send_pcm(ws, start, trace, raw, split))
    stopping = off = cleared = False
    try:
        while True:
            event = await receive(ws)
            at = elapsed(start, monotonic())
            kind = event["type"]
            if kind == "state":
                if event["state"] == "hearing":
                    require(trace.hearing is None and not off)
                    trace.hearing = at
                if event["state"] == "idle":
                    require(off and cleared)
                    break
            elif kind == "clear_audio":
                cleared = off
            elif kind == "mic":
                require(not off and event["enabled"] is False)
                off = True
                if event.get("reason") == "spoken_stop":
                    trace.stop = at
                    sender.cancel()
                else:
                    require(stopping)
            elif kind == "transcript":
                trace.transcript(event, at)
                if event["final"]:
                    require(relay.final is not None and relay.final[1] == event["text"])
            elif kind == "action":
                trace.action(event, at)
                require(event["status"] != "approval")
            elif kind == "metric":
                trace.plans += event.get("label") == "Model start"
            elif kind == "preview":
                trace.previews += bool(event["actions"])
            elif kind == "reply":
                require(not stopping and not off and trace.final is not None and not event.get("interrupted"))
                if event["final"]:
                    await sender
                    stopping = True
                    await ws.send('{"type":"stop"}')
            else:
                require(kind == "tasks")
    finally:
        sender.cancel()
        result, = await asyncio.gather(sender, return_exceptions=True)
        if isinstance(result, Exception):
            raise result
    return trace.result(relay, start, raw)


def ready(item):
    require(item.get("type") == "ready" and item.get("model") == MODEL
            and item.get("remote") is True and item.get("local_asr") is False
            and item.get("voice") is True and item.get("agent") is True
            and item.get("live") is False and item.get("server_tasks") is False)


async def panel(app, relay, fixture):
    line = (await asyncio.wait_for(app.stdout.readline(), 6)).decode("ascii").strip()
    link = re.fullmatch(r"(http://127\.0\.0\.1:[1-9][0-9]{0,4})/#token=([A-Za-z0-9]{32,128})", line)
    require(link)
    origin, secret = link.groups()
    async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                  open_timeout=3, close_timeout=1, compression=None) as ws:
        await ws.send(json.dumps(dict(type="auth", token=secret)))
        ready(await receive(ws))
        await ws.send('{"type":"tts","enabled":false}')
        await ws.send('{"type":"mic","enabled":true}')
        item = await receive(ws)
        while item["type"] == "tasks":
            item = await receive(ws)
        require(item["type"] == "mic" and item["enabled"] is True)
        return await measure(ws, relay, fixture)


async def trial(binary, port, token, fixture):
    relay = Relay(port, token)
    server = await asyncio.start_server(relay.serve, "127.0.0.1", 0)
    async with server:
        endpoint = server.sockets[0].getsockname()[1]
        with tempfile.TemporaryDirectory() as home:
            env = dict(HOME=home, RT_STATE_DIR=str(Path(home) / "tasks"), RT_REMOTE_MODEL=MODEL,
                       RT_REMOTE_BASE_URL=f"http://127.0.0.1:{endpoint}/v1", RT_REMOTE_API_KEY=relay.key)
            app = await asyncio.create_subprocess_exec(str(binary), "--launcher", env=env,
                                                       stdin=asyncio.subprocess.PIPE,
                                                       stdout=asyncio.subprocess.PIPE,
                                                       stderr=asyncio.subprocess.DEVNULL)
            try:
                result = await asyncio.wait_for(panel(app, relay, fixture), 25)
            finally:
                app.stdin.close()
                try:
                    await asyncio.wait_for(app.wait(), 4)
                except asyncio.TimeoutError:
                    app.kill()
                    await asyncio.wait_for(app.wait(), 2)
                    raise
            require(app.returncode == 0)
    await relay.finish()
    return result


TIMES = ("first_partial_ms", "first_target_ms", "first_conjunction_ms", "first_cue_ms", "first_dispatch_ms",
         "partial_to_dispatch_ms", "dispatch_to_done_ms", "first_done_ms", "before_final_ms",
         "commit_ms", "final_ms", "commit_to_final_ms")


def pair(case, base, wide):
    matched = base["complete"] and wide["complete"]
    same = base["gated_sha256"] == wide["gated_sha256"]
    def valid(row):
        return (row["complete"] and row["exact_actions"] and not row["unsafe_early"]
                and (case != 0 or row["early_done"]) and row["final_cue"])
    early_change = any(action["early"] and (i >= len(base["actions"]) or not base["actions"][i]["early"]
                       or action["slot"] != base["actions"][i]["slot"])
                       for i, action in enumerate(wide["actions"]))
    return dict(matched=matched, same_gated_pcm=same, baseline_valid=valid(base), wide_valid=valid(wide),
                new_early=early_change, reject=not matched or not same or not valid(wide) or (case != 0 and early_change),
                wide_minus_base_ms={k: delta(base[k], wide[k]) if matched else None for k in TIMES})


def summary(pairs):
    stats = {}
    for case in (0, *mid.CONTROLS):
        group = [p for p in pairs if p["case"] == case]
        timings = {}
        for field in TIMES:
            samples = [p["wide_minus_base_ms"][field] for p in group
                       if p["same_gated_pcm"] and p["wide_minus_base_ms"][field] is not None]
            if samples:
                timings[field] = dict(n=len(samples), **mid.stats(samples))
        stats[case] = dict(pairs=len(group), rejected=sum(p["reject"] for p in group),
                           wide_minus_base_ms=timings)
    return stats


async def run(args):
    asyncio.get_running_loop().set_exception_handler(lambda *_: None)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    token = os.environ["RT_GATEWAY_TOKEN"]
    binary = args.binary.resolve(strict=True)
    clips = list(fixtures(args))
    routes = [(args.base_pid, args.base_port), (args.wide_pid, args.wide_port)]
    require(args.base_pid != args.wide_pid and args.base_port != args.wide_port and 1 <= args.iterations <= 20)
    owned = [identity(pid, port, bool(i)) for i, (pid, port) in enumerate(routes)]
    require(owned[0][1] == owned[1][1])
    mid.report(experiment="pace_context", iterations=args.iterations, gateway_sha256=owned[0][1],
               helper_sha256=mid.file_hash(binary), model_sha256=mid.MODEL, preview=True, planner_stub=True)
    pairs = []
    for index in range(args.iterations):
        for fixture in clips:
            case = fixture[0]
            arms = {}
            for arm in ((0, 1) if len(pairs) % 2 == 0 else (1, 0)):
                pid, port = routes[arm]
                require(listener(pid, port) == owned[arm][0])
                row = await trial(binary, port, token, fixture)
                arms[arm] = row
                mid.report(iteration=index + 1, case=case, arm=arm, pcm_sha256=fixture[3], **row)
            comparison = dict(iteration=index + 1, case=case, **pair(case, arms[0], arms[1]))
            pairs.append(comparison)
            mid.report(pair=True, **comparison)
    mid.report(status="completed", reject=any(p["reject"] for p in pairs), cases=summary(pairs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, required=True)
    cli.add_argument("--clip", type=Path, required=True)
    cli.add_argument("--clips", type=Path, required=True)
    cli.add_argument("--iterations", type=int, default=2)
    for role, port in (("base", 9041), ("wide", 9042)):
        cli.add_argument(f"--{role}-pid", type=int, required=True)
        cli.add_argument(f"--{role}-port", type=int, default=port)
    logging.disable(logging.CRITICAL)
    try:
        asyncio.run(run(cli.parse_args()))
    except Exception as error:
        # Local line numbers identify the failing stage without exception
        # messages, HTTP bodies, credential material or user-supplied paths.
        frame, lines = error.__traceback__, []
        while frame:
            if frame.tb_frame.f_globals.get("__name__") in ("__main__", "pace_context_relay"):
                lines.append(frame.tb_lineno)
            frame = frame.tb_next
        mid.report(status="failed", reason="timeout" if isinstance(error, asyncio.TimeoutError)
                   else "fixture_or_transport", local_lines=lines)
        sys.exit(1)
