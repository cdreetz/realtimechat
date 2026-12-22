"""Prime-only Voice Lab regression for tool discovery and unavailable views."""
import json
import os
import re
from pathlib import Path
from time import monotonic

from websockets.sync.client import connect

BASE = "http://127.0.0.1:" + str(int(os.getenv("RT_LAB_PORT", "8123")))
DISCOVER = "What are your tools?"


def ask(ws, question, expected=None):
    ws.send(json.dumps({"type": "text", "text": question}))
    chunks, results, samples = [], [], 0
    deadline = monotonic() + 45
    while True:
        raw = ws.recv(timeout=max(0, deadline - monotonic()))
        if isinstance(raw, bytes):
            assert raw and len(raw) % 4 == 0
            samples += len(raw) // 4
            continue
        msg = json.loads(raw)
        kind = msg["type"]
        # The test has no browser surface. Never send frames in response.
        if kind in ("view_window", "show_click", "error"):
            raise AssertionError(kind)
        if kind == "tool_result":
            results.append((msg.get("tool"), msg.get("status")))
        elif kind == "delta":
            chunks.append(msg["text"])
        elif kind == "answer_done":
            break
    reply = " ".join("".join(chunks).lower().replace("_", " ").split())
    assert reply and samples > 0
    if expected:
        assert results == [(expected, "sharing_not_enabled")]
        assert re.search(r"\b(share|sharing|screenshot|screen shot)\b", reply)
    else:
        assert not results
        assert "view window" in reply and "show click" in reply
    print(f"Passed {question} [{expected or 'both names'}, {samples} audio samples]", flush=True)


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    with connect(BASE.replace("http:", "ws:") + "/ws", origin=BASE,
                 subprotocols=["lab", token]) as ws:
        ready = json.loads(ws.recv(timeout=20))
        assert ready["type"] == "ready" and ready["tools"]
        ask(ws, DISCOVER)
        ask(ws, "are the tools that you can call.")
        ask(ws, "What is on my screen?", "view_window")
        ask(ws, "Point to my Save button.", "show_click")
        ws.send(json.dumps({"type": "share", "active": True}))
        ask(ws, DISCOVER)
        ws.send(json.dumps({"type": "share", "active": False}))
        print("Five turns, two sharing_not_enabled results, no image requests or markers.")


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        # WebSocket exception strings can include private connection details.
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("tools_check.py")]
        print("Tool check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
