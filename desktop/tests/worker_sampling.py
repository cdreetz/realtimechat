"""Two-pass sampling probe for a disposable Linux GPU worker. Only synthetic data."""

import argparse
import concurrent.futures
import http.client
import json
import os
from pathlib import Path
import secrets
import socket
import statistics
import subprocess
import tempfile
from time import monotonic, sleep

SYSTEM = "Complete the user's background task using your knowledge. You cannot browse, access their desktop, or take external actions. Be honest about uncertainty. Produce a concise useful draft."
REVIEW = "Check the draft for mistakes and unsupported claims. Return only the corrected final answer to my original task, in fewer than 300 words."


def measure(i):
    text = (
        "Give one example of a prime number. Answer briefly.",
        "giving a two word greeting.",
        f"Private synthetic queue test {i:012x}. Write a short guide to visiting a public park in 120 words in the style of a children’s book. Include a story about {i % 10 + 1} squirrels.",
    )[i % 3]
    messages = [dict(role="system", content=SYSTEM), dict(role="user", content=text)]
    started = monotonic()
    for step in range(2):
        body = dict(
            model="qwen",
            stream=False,
            max_completion_tokens=1024,
            messages=messages,
            seed=args.seed + i,
        )
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            conn.request("POST", "/v1/chat/completions", json.dumps(body), headers)
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError(f"worker HTTP {response.status}")
            data = json.loads(response.read())
        finally:
            conn.close()
        choice = data["choices"][0]
        answer = choice["message"].get("content") or ""
        words = answer.lower().split()
        if choice["finish_reason"] != "stop" or not words:
            phrases = list(zip(words, words[1:], words[2:], words[3:]))
            print(
                json.dumps(
                    dict(
                        failure=i,
                        step=step,
                        finish=choice["finish_reason"],
                        tokens=data["usage"]["completion_tokens"],
                        unique_4gram_fraction=round(len(set(phrases)) / max(1, len(phrases)), 3),
                    )
                ),
                flush=True,
            )
            return (False, False, monotonic() - started)
        messages += [dict(role="assistant", content=answer), dict(role="user", content=REVIEW)]
    meets = (
        any(
            w.strip(".,!()")
            in {
                "2",
                "3",
                "5",
                "7",
                "11",
                "13",
                "17",
                "19",
                "23",
                "29",
                "31",
                "37",
                "41",
                "43",
                "47",
                "53",
                "59",
                "61",
                "67",
                "71",
                "73",
                "79",
                "83",
                "89",
                "97",
            }
            for w in words
        ),
        len(words) == 2,
        60 <= len(words) <= 210 and "squirrel" in answer.lower(),
    )[i % 3]
    return (True, meets, monotonic() - started)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("llama", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--seed", type=int, default=1400)
    parser.add_argument("--count", type=int, default=90)
    sampler = parser.add_mutually_exclusive_group()
    sampler.add_argument("--tuned", action="store_true")
    sampler.add_argument("--dry", action="store_true")
    sampler.add_argument("--light", action="store_true")
    parser.add_argument("--direct", action="store_true")
    args = parser.parse_args()
    if args.direct:
        SYSTEM = "Answer the user's background request directly. Follow the requested format, length and word count exactly. Give only the requested result, without introductions or extra advice. Be honest about uncertainty. You cannot browse, access the desktop or take external actions."
        REVIEW = "Check that your answer is correct and matches my original request, including its word count and format. Fix any errors. Return only the final answer, without commentary or extra explanation. Keep it under 300 words."
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with tempfile.TemporaryDirectory() as root:
        key = secrets.token_hex(32)
        path = Path(root) / "auth"
        path.write_text(key + "\n")
        path.chmod(0o600)
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        cmd = [
            str(args.llama.resolve(strict=True)),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-key-file",
            str(path),
            "--model",
            str(args.model.resolve(strict=True)),
            "--alias",
            "qwen",
            "--device",
            "CUDA0",
            "--n-gpu-layers",
            "999",
            "--threads",
            "2",
            "--threads-batch",
            "2",
            "--parallel",
            "2",
            "--ctx-size",
            "8192",
            "--jinja",
            "--reasoning",
            "off",
            "--no-ui",
            "--no-slots",
            "--load-mode",
            "none",
            "--log-verbosity",
            "2",
        ]
        if args.dry:
            cmd += ["--dry-multiplier", "0.8"]
        if args.tuned or args.light:
            cmd += ["--temp", "0.35", "--repeat-penalty", "1.08", "--repeat-last-n", "128"]
        if args.tuned:
            cmd += ["--dry-multiplier", "0.8"]
        env = {
            k: v
            for k, v in os.environ.items()
            if k in ("PATH", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES")
        }
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=dict(env, HOME=root),
        )
        try:
            deadline = monotonic() + 30
            while monotonic() < deadline and proc.poll() is None:
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
                try:
                    conn.request("GET", "/v1/models", headers=headers)
                    resp = conn.getresponse()
                    if resp.status == 200 and json.loads(resp.read())["data"][0]["id"] == "qwen":
                        break
                except OSError:
                    pass
                finally:
                    conn.close()
                sleep(0.1)
            else:
                raise RuntimeError("Worker unavailable")
            start = monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                rows = list(pool.map(measure, range(args.count)))
            print(
                json.dumps(
                    dict(
                        tuned=args.tuned,
                        dry=args.dry,
                        light=args.light,
                        direct=args.direct,
                        seed=args.seed,
                        tasks=len(rows),
                        completed=sum(r[0] for r in rows),
                        heuristic_pass=sum(r[1] for r in rows),
                        by_prompt=[sum(r[1] for r in rows[k::3]) for k in range(3)],
                        median_ms=round(statistics.median(r[2] for r in rows) * 1000, 1),
                        wall_seconds=round(monotonic() - start, 2),
                    )
                )
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=6)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
