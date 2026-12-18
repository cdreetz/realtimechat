"""Replay held-out conversation text through three independent preview sessions.

Start an isolated llama-server on loopback with alias qwen. No audio, provider
keys, teacher-forced answers or live actions. Each session retains its own real
model replies across the six pairs and two interrupted partials. The server can
retain prompt caches across sessions. Sampling and older history can affect
results even when the current pair's words match.
"""
import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
import re
import tempfile

import websockets

from heldout_voice import CASES, LABELS, answer_ok
from model_cancel import Check, Panel, ms, require
from score_voice import distribution, words


TRIALS = dict(enumerate(CASES[:14], 1))
REFERENCE = {i: case.text.replace("|", " ") for i, case in TRIALS.items()}
QUESTIONS = [i for i, case in TRIALS.items() if case.kind == "question"]
FOLLOW = [i for i, case in TRIALS.items() if case.kind == "follow"]
VOICES = ("espeak", "piper")


def emit(**fields):
    print(json.dumps(fields, separators=(",", ":")), flush=True)


def review_hint(i, passed, labels, negated):
    """Flag possible lexical false negatives for review. Never change a grade."""
    target = TRIALS[i].target
    if passed or target not in labels:
        return None
    if negated:
        return "target_with_negation"
    if i in FOLLOW and labels == {target, TRIALS[i - 1].target}:
        return "target_and_previous_label"
    return "target_with_other_labels"


def recordings(voice):
    path = Path(__file__).resolve().parents[1] / "docs" / f"held-final-{voice}.jsonl"
    with path.open(encoding="utf-8") as stream:
        header = json.loads(next(stream))
        require(header["voice"] == voice and header["fixtures"] == len(CASES), "wrong corpus")
        prompts, saved, hints = {}, {}, {}
        for i, case in TRIALS.items():
            row = json.loads(next(stream))
            require(row["turn"] == i and row["kind"] == case.kind
                    and row["reference"] == REFERENCE[i], "misaligned corpus")
            require(row["actions"] == row["expected"] == [], "unexpected recorded action")
            if case.kind == "restart":
                require(not row["heard"] and row["hit"] is True, "invalid recorded restart")
                prompts[i] = row["partials"][-1][1]
            else:
                require(len(row["heard"]) == 1 and row["expected_answer"] == case.target
                        and type(row["answer_hit"]) is bool, "missing transcript or grade")
                prompts[i] = row["heard"][0]
                saved[i] = row["answer_hit"]
                hint = review_hint(i, saved[i], set(row["answer_labels"]), row["answer_negated"])
                if hint:
                    hints[i] = hint
            require(isinstance(prompts[i], str) and 0 < len(prompts[i]) <= 256 and words(prompts[i]),
                    "invalid recorded prompt")
    return prompts, saved, hints


async def interrupt(panel, prompt):
    # Match the two uncommitted speech turns. Stop keeps completed history.
    await panel.send(type="text", text=prompt, final=False)
    await panel.send(type="stop")
    await panel.expect("clear_audio")
    await panel.expect("transcript", text=prompt, final=False)
    await panel.clear(streaming=False)


async def dialog(panel, prompts):
    grades, hints, times = {}, {}, []
    for i, case in TRIALS.items():
        if case.kind == "restart":
            await interrupt(panel, prompts[i])
            continue
        panel.text = ""
        start = await panel.begin(prompts[i], True)
        token = await panel.expect("metric", label="First token")
        while not panel.reply(await panel.receive()):
            pass
        await panel.expect("state", state="idle")
        times.append(ms(start, token))
        grades[i] = answer_ok(panel.text, case.target)
        domain = next(group for group in LABELS if case.target in group)
        tokens = set(words(panel.text))
        hint = review_hint(i, grades[i], tokens & domain,
                           bool(tokens & {"not", "never", "no", "isn", "wasn"}))
        if hint:
            hints[i] = hint
    # A final Stop is also an event barrier against late output.
    await panel.send(type="stop")
    await panel.clear(streaming=False)
    return grades, hints, times


async def session(args, home, prompts):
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
            result = await dialog(panel, prompts)
        app.stdin.close()
        require(await asyncio.wait_for(app.wait(), 5) == 0, "launcher failed to stop")
        return result
    finally:
        if app.returncode is None:
            app.kill()
            await app.wait()


def scores(grades):
    # Same frozen follow-up rule as heldout_voice.Harness.finish.
    return dict(question=[sum(grades[i] for i in QUESTIONS), len(QUESTIONS)],
                follow_answer=[sum(grades[i] for i in FOLLOW), len(FOLLOW)],
                follow_pair=[sum(grades[i] and grades[i - 1] for i in FOLLOW), len(FOLLOW)],
                missed_answers=[i for i in grades if not grades[i]],
                blocked_by_previous=[i for i in FOLLOW if grades[i] and not grades[i - 1]])


def compare(voice, clean, replay, corpus):
    prompts, saved, hints = corpus
    changed = {i for i in replay if words(prompts[i]) != words(REFERENCE[i])}
    emit(comparison=voice, changed_words=sorted(changed),
         follow_with_previous_or_current_words_changed=[i for i in FOLLOW if {i, i - 1} & changed],
         clean_hit_replay_miss=[i for i in FOLLOW if clean[i] and not replay[i]],
         both_miss=[i for i in FOLLOW if not clean[i] and not replay[i]],
         clean_miss_replay_hit=[i for i in FOLLOW if not clean[i] and replay[i]],
         recorded=scores(saved), recorded_review_hints=hints,
         recorded_vs_replay_grade_diff=[i for i in replay if replay[i] != saved[i]])


async def run(args):
    require(1 <= args.port <= 65535, "invalid port")
    require(len(QUESTIONS) == len(FOLLOW) == 6 and FOLLOW == [i + 1 for i in QUESTIONS],
            "unexpected question order")
    data = {voice: recordings(voice) for voice in VOICES}
    grades = {}
    for name in ("clean", *VOICES):
        # Only the reference or the ASR output goes to the launcher.
        prompts = REFERENCE if name == "clean" else data[name][0]
        with tempfile.TemporaryDirectory() as home:
            results, hints, times = await asyncio.wait_for(session(args, home, prompts), 120)
        grades[name] = results
        emit(condition=name, scores=scores(results), review_hints=hints,
             model_start_to_token_ms=distribution(times), restarts=2, actions=0)
    for voice in VOICES:
        compare(voice, grades["clean"], grades[voice], data[voice])
    emit(status="completed", all_answers_passed=all(all(g.values()) for g in grades.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    parser.add_argument("--port", type=int, default=8121)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    logging.disable(logging.CRITICAL)
    try:
        asyncio.run(run(parser.parse_args()))
    except Exception as exc:
        emit(status="failed", reason=str(exc) if isinstance(exc, Check) else type(exc).__name__)
        raise SystemExit(1) from None
