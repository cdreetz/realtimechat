"""Repeat synthetic, fixed model requests. No browser, microphone or input dispatch."""
import argparse
import base64
import json
import os
import statistics
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).with_name("replay")
NATIVE = os.environ.get("RT_QWEN_ENGINE") == "qwen4-h200-v3"
URL = "http://127.0.0.1:" + ("8080" if NATIVE else "8001") + "/v1/chat/completions"
IMAGES = {"[image:1]": "before.jpg", "[image:2]": "start.jpg", "[image:1000201]": "after.jpg"}
CASES = ("plain", "structured", "no-preamble", "tools-only", "system-only",
         "updated", "updated-no-preamble", "after-drag")


def fixture(name):
    filename = "after-drag" if name == "after-drag" else "original-tools"
    body = json.loads((ROOT / (filename + ".json")).read_text())
    if name in ("plain", "no-preamble", "updated-no-preamble"):
        # Change only the synthetic assistant's prose. Keep calls and receipts.
        body["messages"][2]["content"] = None
    if name == "plain":
        body["messages"][4]["content"] = "I've cleared the screen annotations. What would you like to do next?"
    if name in ("tools-only", "system-only", "updated", "updated-no-preamble"):
        updated = json.loads((ROOT / "after-drag.json").read_text())
        if name != "system-only":
            body["tools"] = updated["tools"]
        if name != "tools-only":
            body["messages"][0] = updated["messages"][0]
    for message in body["messages"]:
        if isinstance(message["content"], list):
            for part in message["content"]:
                if part["type"] == "image_url":
                    image = ROOT / IMAGES[part["image_url"]["url"]]
                    part["image_url"]["url"] = "data:image/jpeg;base64," + base64.b64encode(image.read_bytes()).decode()
    if NATIVE:
        body["model"] = "Qwen/Qwen4-35B-A3B-FP8"
        if body.get("reasoning_effort") == "none":
            body["reasoning_effort"] = "off"
    return body


def request(session, body):
    start = time.monotonic()
    text, functions = [], []
    finish = None
    with session.post(URL, json=body, timeout=30, stream=True, allow_redirects=False) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            chunk = json.loads(data)
            if "error" in chunk:
                finish = "error/" + chunk["error"].get("code", "engine")
                continue
            choice = chunk["choices"][0]
            delta = choice["delta"]
            text.append(delta.get("content") or "")
            # The custom endpoint emits validated calls atomically.
            for call in delta.get("tool_calls", []):
                functions.append(call["function"])
            finish = choice.get("finish_reason") or finish
        else:
            raise ValueError("Incomplete response")
    if not finish:
        raise ValueError("No finish reason")
    result = dict(text="".join(text), calls=functions, finish=finish)
    return result, round((time.monotonic()-start)*1000)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=7)
    parser.add_argument("--case", choices=CASES)
    parser.add_argument("--check-stability", action="store_true",
                        help="Exit nonzero for different outputs on identical inputs. Does not check correctness.")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    unstable = []
    with requests.Session() as session:
        session.trust_env = False
        if not NATIVE:
            key = (Path.home()/".rt-qwen-key").read_text().strip()
            session.headers["Authorization"] = "Bearer " + key
        for name in ([args.case] if args.case else CASES):
            payload = fixture(name)
            counts, elapsed = Counter(), []
            for i in range(args.runs):
                result, ms = request(session, payload)
                elapsed.append(ms)
                counts[json.dumps(result, sort_keys=True)] += 1
                print(json.dumps(dict(case=name, run=i+1, ms=ms, **result), ensure_ascii=False), flush=True)
            print(json.dumps(dict(case=name, distinct_outputs=len(counts), median_ms=statistics.median(elapsed))))
            if len(counts) > 1:
                unstable.append(name)
    if args.check_stability and unstable:
        raise SystemExit("Unstable output in " + ", ".join(unstable))


if __name__ == "__main__":
    main()
