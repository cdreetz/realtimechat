"""Paired Qwen prompt diagnostic. From desktop/ on a private Linux host:

    python3 tests/private_prompt_ab.py > /tmp/private-prompt.jsonl
    python3 tests/private_prompt_ab.py --port 8121 > /tmp/local-prompt.jsonl

Default uses the private RT_REMOTE_* gateway on 127.0.0.1:9041. --port
instead selects a dedicated unauthenticated loopback llama-server, alias
qwen, using the same weights, template and reasoning settings. No launcher,
tools, ambient provider credentials, audio or hosted requests. Each arm
gets 108 original turns (three repeats) + 24 unrelated control turns.

The clock covers direct HTTP send through streamed content, not speech or
launcher latency. Only the prompt changes. Sampling and the shared llama
prefix cache can still affect repeats. Scores are linked within each arm
using that arm's own real answers. No reference answers enter history.
"""
import argparse
import ast
from dataclasses import dataclass
from hashlib import sha256
import http.client
import json
import math
import os
from pathlib import Path
import re
import signal
from statistics import median
from time import monotonic

from corrected_voice import CASES
from heldout_voice import LABELS, answer_ok
from score_voice import words


ROOT = Path(__file__).resolve().parents[1]
TAIL = ("Answer directly without restating the question. Give just the answer for a simple fact, "
        "otherwise one or two short spoken sentences. This reply has no tools. Realtime Desktop can "
        "check supported windows and arrange apps in live control. Preview simulates actions. "
        "Never invent screen contents or claim you took an action.")
SYSTEM = {
    "base": ("Use the speaker's latest correction. Resolve follow-ups from the most recent exchange "
             "unless asked about earlier context. " + TAIL),
    "candidate": ("Read the entire spoken turn as one request, even across sentence breaks. "
                  "When the speaker corrects a detail, replace the old detail and keep the rest. "
                  "For a follow-up, use the latest relevant facts and apply the new request to them. "
                  "Check the result silently. " + TAIL),
}

# Grader vocabulary is separate from the prompt. These additional pairs
# test unrelated recall, reasoning and facts outside the correction suite.
CONTROLS = (
    ("The scarf is blue and the hat is red. What color is the hat?", "red"),
    ("What color was the scarf?", "blue"),
    ("What shape has three straight sides?", "triangle"),
    ("What is the longest side of a right-angled one called?", "hypotenuse"),
    ("I brought a pear. Sorry, it was an apple. Which fruit did I bring?", "apple"),
    ("What drink is traditionally made by fermenting that fruit?", "cider"),
    ("Which animal makes honey?", "bee"),
    ("What is its colony's home commonly called?", "hive"),
)
CONTROL_DOMAINS = [
    set(group.split()) for group in (
        "red blue orange yellow green purple black white",
        "triangle square rectangle pentagon circle",
        "hypotenuse base leg",
        "pear apple orange banana peach",
        "cider wine beer",
        "bee wasp hornet ant",
        "hive nest den burrow",
    )
]
ALIASES = {"bees": "bee", "beehive": "hive"}


class Invalid(Exception):
    """Only fixed, nonsensitive diagnostics."""


def require(ok, reason):
    if not ok:
        raise Invalid(reason)


def emit(**fields):
    print(json.dumps(fields, separators=(",", ":")), flush=True)


@dataclass(frozen=True)
class Turn:
    number: int
    kind: str
    text: str
    target: str


def corpus():
    # Read the fixed ASR strings only. No hosted or launcher test is invoked.
    source = (ROOT / "tests/private_corrections.py").read_text()
    literal, = [n.value for n in ast.parse(source).body if isinstance(n, ast.Assign)
                and any(isinstance(k, ast.Name) and k.id == "ESPEAK" for k in n.targets)]
    heard = ast.literal_eval(literal)
    require(list(heard) == [1, 2, 4, 5, 9, 10], "unexpected correction fixture order")
    data = {}
    for profile in ("clean", "punctuation", "espeak"):
        turns = []
        for number, value in heard.items():
            case = CASES[number - 1]
            require(case.target and not case.actions and case.kind == ("question", "follow")[len(turns) % 2],
                    "invalid correction fixture")
            text = case.text.replace("|", " ")
            if profile == "espeak" or (profile == "punctuation" and number != 2):
                if profile == "punctuation":
                    require(words(value) == words(text), "punctuation arm changed words")
                text = value
            turns.append(Turn(number, case.kind, text, case.target))
        data[profile] = tuple(turns)
    data["control"] = tuple(Turn(i + 1, ("question", "follow")[i % 2], text, target)
                            for i, (text, target) in enumerate(CONTROLS))
    return data


def schedule(data):
    for repeat in range(1, 4):
        for profile_index, (profile, turns) in enumerate(data.items()):
            sessions = [turns[i:i + 2] for i in range(0, len(turns), 2)]
            if profile != "control":
                sessions.insert(0, turns)
            # Index before reversing to alternate each session's starting arm.
            sessions = list(enumerate(sessions))
            if repeat % 2 == 0:
                sessions.reverse()
            for k, session in sessions:
                first = (repeat + profile_index + k) % 2
                order = ("candidate", "base") if first else ("base", "candidate")
                yield repeat, profile, session, order


def grade(turn, text, control):
    tokens = set(words(text))
    negated = bool(tokens & {"not", "never", "no", "isn", "wasn"})
    if control:
        tokens = {ALIASES.get(w, w) for w in tokens}
        domain = next(group for group in CONTROL_DOMAINS if turn.target in group)
        hit = tokens & domain == {turn.target} and not negated
    else:
        domain = next(group for group in LABELS if turn.target in group)
        hit = answer_ok(text, turn.target)
    # Preserve misses containing the target and an alternative for review.
    return hit, not hit and turn.target in tokens and len(tokens & domain) > 1


def request_body(system, history, text):
    # The six fixed questions never trigger conversational_context's
    # short-reference truncation past the first two exchanges. Guard drift.
    if len(history) > 4:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        require(len(tokens) > 12 or not set(tokens) & {"that", "it", "this", "those", "these", "them"},
                "review history handling for changed fixtures")
    return {"model": "qwen", "stream": True, "max_completion_tokens": 768,
            "messages": [{"role": "system", "content": system}, *history,
                         {"role": "user", "content": text}]}


def decode(stream, start):
    content, first, total, finished = "", None, 0, False
    while True:
        line = stream.readline(65537)
        total += len(line)
        require(line.endswith(b"\n") and len(line) <= 65536 and total <= 4 * 1024 * 1024,
                "truncated or oversized planner stream")
        line = line.strip()
        if not line or line.startswith(b":"):
            continue
        require(line.startswith(b"data:"), "unexpected stream format")
        payload = line[5:].strip()
        if payload == b"[DONE]":
            require(finished and first is not None and content.strip(), "incomplete streamed answer")
            return content, round(1000 * (first - start), 3), round(1000 * (monotonic() - start), 3)
        event = json.loads(payload)
        require(event.get("error") is None, "planner reported an error")
        choices = event["choices"]
        if not choices and finished and isinstance(event.get("usage"), dict):
            continue
        require(len(choices) == 1 and not finished, "unexpected planner event")
        choice = choices[0]
        delta = choice.get("delta", {})
        require(choice.get("index", 0) == 0 and choice.get("error") is None
                and isinstance(delta, dict) and delta.get("error") is None
                and delta.get("role") in (None, "assistant") and delta.get("tool_calls") in (None, [])
                and delta.get("function_call") is None
                and choice.get("finish_reason") in (None, "stop"), "unexpected action or finish")
        piece = delta.get("content")
        require(piece is None or isinstance(piece, str), "invalid content")
        if piece:
            first = first or monotonic()
            content += piece
            require(len(content) <= 16384, "oversized reply")
        finished = choice.get("finish_reason") == "stop"


def connection(port):
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if port is None:
        require(os.getenv("RT_REMOTE_BASE_URL", "").rstrip("/") == "http://127.0.0.1:9041/v1"
                and os.getenv("RT_REMOTE_MODEL") == "qwen", "expected private loopback Qwen gateway")
        key = os.getenv("RT_REMOTE_API_KEY", "")
        require(re.fullmatch(r"[!-~]{16,4096}", key), "missing or invalid gateway credential")
        headers["Authorization"] = "Bearer " + key
        port = 9041
    require(1 <= port <= 65535, "invalid loopback port")
    return http.client.HTTPConnection("127.0.0.1", port, timeout=15), headers


def session(ask, turns, arm, control):
    history, rows = [], []
    for turn in turns:
        body = request_body(SYSTEM[arm], history, turn.text)
        reply, first, complete = ask(body)
        direct, mixed = grade(turn, reply, control)
        linked = direct and (turn.kind == "question" or rows[-1]["hit"])
        rows.append(dict(answer_hit=direct, hit=linked, mixed=mixed, first_ms=first,
                         complete_ms=complete, chars=len(reply)))
        history.extend([{"role": "user", "content": turn.text[:2048]},
                        {"role": "assistant", "content": reply[:2048]}])
    return rows


def summarize(rows, scope):
    def stats(arm):
        first = sorted(r[arm]["first_ms"] for r in rows)
        return dict(hits=sum(r[arm]["hit"] for r in rows),
                    questions=sum(r[arm]["hit"] for r in rows if r["kind"] == "question"),
                    follow_direct=sum(r[arm]["answer_hit"] for r in rows if r["kind"] == "follow"),
                    follow_linked=sum(r[arm]["hit"] for r in rows if r["kind"] == "follow"),
                    mixed=sum(r[arm]["mixed"] for r in rows),
                    median_first_ms=round(median(first), 3), p95_first_ms=first[math.ceil(.95 * len(rows)) - 1],
                    median_complete_ms=round(median(r[arm]["complete_ms"] for r in rows), 3))
    return dict(summary=True, scope=scope, n=len(rows), base=stats("base"), candidate=stats("candidate"),
                gains=sum(r["candidate"]["hit"] and not r["base"]["hit"] for r in rows),
                losses=sum(r["base"]["hit"] and not r["candidate"]["hit"] for r in rows),
                median_delta_ms=round(median(r["candidate"]["first_ms"] - r["base"]["first_ms"]
                                             for r in rows), 3))


def run(port):
    model = ROOT / "crates/app/src/model.rs"
    if model.exists():
        require(SYSTEM["base"] in model.read_text(), "shipped conversation prompt changed")
    corpus_data = corpus()
    conn, headers = connection(port)
    deadline = monotonic() + 480

    def ask(body):
        remaining = deadline - monotonic()
        require(remaining > 0, "overall timeout")
        signal.setitimer(signal.ITIMER_REAL, min(20, remaining))
        try:
            encoded = json.dumps(body, separators=(",", ":")).encode()
            start = monotonic()
            conn.request("POST", "/v1/chat/completions", body=encoded, headers=headers)
            with conn.getresponse() as response:
                require(response.status == 200, "private planner HTTP error")
                result = decode(response, start)
                require(not response.read(1024).strip(), "unexpected bytes after stream")
                return result
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)

    rows = []
    emit(text_only=True, gateway=port is None, requests_per_arm=132,
         sha256={k: sha256(v.encode()).hexdigest() for k, v in SYSTEM.items()})
    try:
        for repeat, profile, turns, order in schedule(corpus_data):
            arms = {a: session(ask, turns, a, profile == "control") for a in order}
            for i, turn in enumerate(turns):
                row = dict(profile=profile, repeat=repeat, isolated=len(turns) == 2,
                           turn=turn.number, kind=turn.kind, first_arm=order[0],
                           base=arms["base"][i], candidate=arms["candidate"][i])
                rows.append(row)
                emit(**row)
    finally:
        conn.close()
    main = [r for r in rows if r["profile"] != "control"]
    require(len(main) == 108 and len(rows) == 132, "incomplete pairs")
    for profile in ("clean", "punctuation", "espeak"):
        for isolated in (False, True):
            group = [r for r in main if r["profile"] == profile and r["isolated"] == isolated]
            emit(**summarize(group, f"{profile}-{'pairs' if isolated else 'continuous'}"))
    for arm in SYSTEM:
        emit(**summarize([r for r in main if r["first_arm"] == arm], f"main-{arm}-first"))
    emit(**summarize(main, "main"))
    emit(**summarize([r for r in rows if r["profile"] == "control"], "controls"))
    emit(status="completed", paired=132, actions=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, help="Isolated unauthenticated loopback llama-server")
    options = parser.parse_args()
    try:
        def timeout(*_):
            raise Invalid("request deadline")

        signal.signal(signal.SIGALRM, timeout)
        run(options.port)
    except Exception as exc:
        emit(status="incomplete", reason=str(exc) if isinstance(exc, Invalid) else type(exc).__name__)
        raise SystemExit(2) from None
