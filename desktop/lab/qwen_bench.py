"""Sequential, loopback-only vLLM measurement. Never forwards or executes calls."""
import argparse
import http.client
import json
import re
from pathlib import Path
from statistics import median
from time import monotonic

from desktop_fixture import desktop

BASE = json.loads(Path(__file__).with_name("qwen-fixture.json").read_text())


def payload(case, index, effort, seed, max_tokens=None):
    # Keep the exact tools and system prompt from a synthetic Voice Lab session.
    # Repeating the screen request is intentional. Other prompts or images vary.
    day = 1 + index % 28
    if case == "text":
        content = f"Write a 300 word story about {day} astronauts exploring the moon."
    elif case == "chat":
        content = f"What is {day} plus 13? Say just the number."
    elif case == "screen":
        content = "Take a screenshot now."
    else:
        content = [
            {"type": "text", "text": "Click the screenshot filename in the bottom right."},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + desktop(day)}},
        ]
    body = dict(BASE, messages=[BASE["messages"][0], {"role": "user", "content": content}],
                reasoning_effort=effort, stream_options={"include_usage": True})
    if case == "text":
        body["max_completion_tokens"] = 128
    elif max_tokens is not None:
        body["max_completion_tokens"] = max_tokens
    if seed is not None:
        body["seed"] = seed
    return json.dumps(body)


def measure(conn, headers, case, index, effort, seed, max_tokens=None):
    data = payload(case, index, effort, seed, max_tokens)
    cap = json.loads(data)["max_completion_tokens"]
    start = monotonic()
    conn.request("POST", "/v1/chat/completions", data, headers)
    stream = conn.getresponse()
    if stream.status != 200:
        raise RuntimeError(f"HTTP {stream.status}: {stream.read(250)!r}")
    first = generated = finished = finish_reason = usage = None
    content = ""
    calls = {}
    for line in stream:
        if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
            continue
        obj = json.loads(line[6:])
        if "error" in obj:
            raise RuntimeError(obj["error"])
        usage = obj.get("usage") or usage
        for choice in obj["choices"]:
            d = choice.get("delta") or {}
            content += d.get("content") or ""
            if generated is None and any(d.get(k) for k in ("content", "tool_calls", "reasoning", "reasoning_content")):
                generated = monotonic()
            if first is None and (d.get("content") or d.get("tool_calls")):
                first = monotonic()
            for part in d.get("tool_calls") or []:
                fn = part.get("function", {})
                name, args = calls.get(part["index"], ("", ""))
                calls[part["index"]] = name + (fn.get("name") or ""), args + (fn.get("arguments") or "")
            if choice.get("finish_reason"):
                finished = monotonic()
                finish_reason = choice["finish_reason"]
    if not (finished and usage):
        raise RuntimeError(f"Missing stream result. First={bool(first)}, finish={bool(finished)}, usage={usage}")
    count = usage["completion_tokens"]
    valid = case == "text" and not calls and count >= 32
    if case == "chat":
        valid = not calls and re.findall(r"\d+", content) == [str(14 + index % 28)]
    if case in ("screen", "click") and len(calls) == 1 and 0 in calls:
        name, args = calls[0]
        try:
            values = json.loads(args or "{}")
            if case == "screen":
                valid = name == "view_window" and values == {}
            else:
                valid = name == "click" and 535 <= values["x"] <= 875 and 856 <= values["y"] <= 930
        except (ValueError, KeyError, TypeError):
            valid = False
    valid = bool(valid and first and (case == "text" or finish_reason != "length"))
    row = {
        "case": case, "finish": finish_reason, "effort": effort, "index": index,
        "valid": valid, "calls": list(calls.values()), "seed": seed, "cap": cap,
        "first_generated_ms": round((generated - start)*1000, 1) if generated else None,
        "first_delta_ms": round((first - start)*1000, 1) if first else None,
        "finish_ms": round((finished - start)*1000, 1),
        "completion_tokens": count, "input_tokens": usage["prompt_tokens"],
        "total_tps": round(count / (finished - start), 1),
    }
    # A tool parser may withhold special tokens and reasoning. Only report
    # sustained decode for direct long text, and include prefill in total_tps.
    if case == "text" and effort == "none" and generated and finished > generated:
        row["decode_tps"] = round((count - 1) / (finished - generated), 1)
    print(json.dumps(row), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", default=8001, type=int)
    parser.add_argument("--runs", default=3, type=int, choices=range(1, 28))
    parser.add_argument("--effort", default="none", choices=("none", "low"))
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-tokens", type=int,
                        help="Chat and tool token cap, 32 to 1024 (default 220). Text stays capped at 128.")
    parser.add_argument("--cases", nargs="+", default=["chat", "screen", "click", "text"],
                        choices=("text", "chat", "screen", "click"))
    args = parser.parse_args()
    if args.max_tokens is not None and not 32 <= args.max_tokens <= 1024:
        parser.error("--max-tokens must be between 32 and 1024")
    key = Path.home().joinpath(".rt-qwen-key").read_text().strip()
    headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    conn = http.client.HTTPConnection("127.0.0.1", args.port, timeout=120)
    failures = 0
    try:
        for case in args.cases:
            measure(conn, headers, case, 0, args.effort, args.seed, args.max_tokens)
            rows = [measure(conn, headers, case, i+1, args.effort, args.seed, args.max_tokens)
                    for i in range(args.runs)]
            good = [r for r in rows if r["valid"]]
            failures += len(rows)-len(good)
            keys = ["first_generated_ms", "first_delta_ms", "finish_ms", "total_tps"]
            if good and all("decode_tps" in r for r in good):
                keys.append("decode_tps")
            print(json.dumps({"case": case, "effort": args.effort, "pass": len(good), "runs": len(rows),
                              "cap": rows[0]["cap"], "truncated": sum(r["finish"] == "length" for r in rows),
                              "median_passed": {k: median(r[k] for r in good) for k in keys} if good else None}),
                  flush=True)
    finally:
        conn.close()
    raise SystemExit(int(failures > 0))


if __name__ == "__main__":
    main()
