"""Prime-only Voice Lab regression for tool discovery and unavailable views."""
import json
import os
import re
from pathlib import Path
from time import monotonic

from websockets.sync.client import connect
from qwen_contract import PICKER, check_ready, wire_model

BASE = "http://127.0.0.1:" + str(int(os.getenv("RT_LAB_PORT", "8123")))
DISCOVER = "What are the names of all your tools? List each function name."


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
        if kind in ("view_window", "show_click", "action", "click", "error"):
            raise AssertionError(kind)
        if kind == "trace" and msg["kind"]=="request":
            assert {f["function"]["name"] for f in msg["data"]["tools"]} == {
                "view_window", "show_click", "click", "move", "drag", "scroll", "press", "hotkey",
                "release", "text", "sleep", "wait", "draw", "action", "list_windows", "set_window_frame"}
            assert msg["data"]["model"] == wire_model(PICKER)
        if kind == "tool_result":
            results.append((msg.get("tool"), msg.get("status")))
        elif kind == "delta":
            chunks.append(msg["text"])
        elif kind == "answer_done":
            break
    reply = " ".join("".join(chunks).lower().replace("_", " ").split())
    assert reply and samples > 0
    if expected:
        assert (expected, "sharing_not_enabled") in results, results
        assert all(status == "sharing_not_enabled" for _,status in results)
        assert re.search(r"\b(share|sharing|screenshot|screen shot)\b", reply)
    else:
        print("Synthetic tool inventory", repr(reply[:400]), flush=True)
        assert not results
        assert "view window" in reply and "show click" in reply
        assert re.search(r"\bclick\b", reply.replace("show click", "")), reply
    print(f"Passed {question} [{expected or 'tool discovery'}, {samples} audio samples]", flush=True)


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    with connect(BASE.replace("http:", "ws:") + "/ws", origin=BASE,
                 subprotocols=["lab", token]) as ws:
        ready = json.loads(ws.recv(timeout=20))
        assert ready["type"] == "ready" and ready["tools"]
        check_ready(ready)
        ask(ws, DISCOVER)
        ask(ws, "List the exact function names again.")
        ask(ws, "Call view_window to take a screenshot.", "view_window")
        ask(ws, "Call show_click at x 240 and y 600.", "show_click")
        ask(ws, "Call click at x 250 and y 675.", "click")
        ws.send(json.dumps({"type": "share", "active": True}))
        ask(ws, DISCOVER)
        ws.send(json.dumps({"type": "share", "active": False}))
        print("Six turns, three sharing_not_enabled results, no image requests or markers.")


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        # WebSocket exception strings can include private connection details.
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("tools_check.py")]
        print("Tool check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
