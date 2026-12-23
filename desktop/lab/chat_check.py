"""Prime-only Voice Lab round trips. All images and marker receipts are synthetic."""
import json
import re
from pathlib import Path
from time import monotonic

import numpy as np
from websockets.sync.client import connect

from desktop_fixture import BASE, desktop
from qwen_contract import PICKER as MODEL, V3, check_ready, client_calls, wire_model

TOOLS = {"view_window", "show_click", "click", "move", "drag", "scroll", "press", "hotkey",
         "release", "text", "sleep", "wait", "draw", "action", "list_windows", "set_window_frame"}
QUESTIONS = [
    "Read the filename at the bottom right of the attached screenshot.",
    "What’s the date on it?",
    "Take a fresh screenshot using view_window and read the filename at the bottom right now.",
    "Use show_click to point at that filename, around x 705 and y 890.",
    "What is eight plus six? Say just the number.",
]


def parts(message):
    value = message.get("content")
    return value if isinstance(value, list) else [{"type": "text", "text": value or ""}]


def text(message):
    return "".join(p["text"] for p in parts(message) if p["type"] == "text")


def images(message):
    urls = [p["image_url"]["url"] for p in parts(message) if p["type"] == "image_url"]
    assert all(re.fullmatch(r"\[image:\d+\]", url) for url in urls)
    return urls


def call_key(call):
    function = call.get("function", call)
    args = function["arguments"]
    return call["id"], function["name"], json.loads(args) if isinstance(args, str) else args


def assert_date(reply, day):
    month = r"(?:dec(?:ember)?\.?|12)"
    sep = r"[-/.,\s]+"
    date = fr"0?{day}(?:th)?"
    assert re.search(fr"\b(?:2026{sep}{month}{sep}{date}|{month}{sep}{date}{sep}2026|"
                     fr"{date}{sep}{month}{sep}2026)\b", reply, re.I), reply


def validate_request(body, questions, tools):
    assert body["model"] == wire_model(MODEL)
    assert {t["function"]["name"] for t in body["tools"]} == TOOLS
    drag, = [t["function"]["parameters"] for t in body["tools"] if t["function"]["name"] == "drag"]
    assert set(drag["required"]) == {"x", "y", "to_x", "to_y"}
    assert all(drag["properties"][key]["maximum"] == 1000 for key in drag["required"])
    hotkey, = [t["function"]["parameters"] for t in body["tools"] if t["function"]["name"] == "hotkey"]
    assert set(hotkey["required"]) == {"modifiers", "key"}
    action, = [t["function"]["parameters"] for t in body["tools"] if t["function"]["name"] == "action"]
    items = action["properties"]["commands"]["items"]["properties"]
    assert {"hold", "release", "hotkey"} <= set(items["op"]["enum"])
    assert items["modifiers"] == hotkey["properties"]["modifiers"]
    assert tools is None or body["tools"] == tools
    messages = body["messages"]
    assert messages[0]["role"] == "system" and sum(m["role"] == "system" for m in messages) == 1
    assert [text(m) for m in messages if m["role"] == "user"] == questions
    pending, seen = {}, set()
    for m in messages:
        role = m["role"]
        if images(m):
            assert role in ("user", "tool")
        if role == "tool":
            name = pending.pop(m["tool_call_id"])
            if images(m):
                assert name in {"view_window","action","drag","click","scroll","press","hotkey","text","set_window_frame"}
                receipt = json.loads(text(m))
                assert images(m) == [f"[image:{receipt['frame_id']}]"]
        else:
            assert not pending
            for call in m.get("tool_calls") or []:
                key, name, _ = call_key(call)
                assert role == "assistant" and name in TOOLS and key not in pending
                if V3:
                    assert key not in seen
                    seen.add(key)
                pending[key] = name
    assert not pending


def turn(ws, index, jpeg, history, token):
    ws.send(json.dumps({"type": "text", "text": QUESTIONS[index]}))
    deadline = monotonic() + 75
    transcript, requests, responses, calls, results, deltas = [], [], [], [], [], []
    uploads = []
    frame_count = markers = samples = 0
    audible = False
    while True:
        raw = ws.recv(timeout=max(0, deadline - monotonic()))
        if isinstance(raw, bytes):
            audio = np.frombuffer(raw, dtype="<f4")
            assert audio.size and np.isfinite(audio).all()
            audible |= bool(np.any(np.abs(audio) > 1e-4))
            samples += audio.size
            continue
        assert token not in raw and not re.search(r"data:image/|/9j/|[A-Za-z0-9+/]{512,}", raw)
        msg = json.loads(raw)
        kind = msg["type"]
        if kind == "image":
            uploads.append(msg["active"])
        elif kind == "transcript":
            transcript.append(msg["text"])
        elif kind == "trace":
            assert msg["stage"] == "chat"
            data = msg["data"]
            if msg["kind"] == "request":
                validate_request(data, QUESTIONS[:index+1], history.get("tools"))
                history["tools"] = data["tools"]
                requests.append(data["messages"])
            elif msg["kind"] == "response":
                assert data["role"] == "assistant" and data.get("model", MODEL) == wire_model(MODEL)
                responses.append(data)
            elif msg["kind"] == "tool_call":
                calls.append(call_key(data))
            elif msg["kind"] == "tool_result":
                assert data["status"] and data["tool"] in TOOLS
                results.append((data["id"], data["tool"]))
            else:
                raise AssertionError("Unexpected trace type")
        elif kind == "view_window":
            assert index >= 2 and not msg.get("reuse_turns")
            frame_count += 1
            ws.send(json.dumps({"type": "frame", "id": msg["id"], "image": jpeg}))
        elif kind == "show_click":
            visible_images = [url for m in requests[-1] for url in images(m)]
            assert f"[image:{msg['frame_id']}]" in visible_images
            assert all(type(msg[k]) is int and 0 <= msg[k] <= 1000 for k in ("x", "y"))
            ws.send(json.dumps({"type": "marker_result", "id": msg["id"], "ok": True, "surface": "desktop"}))
            markers += 1
        elif kind == "delta":
            deltas.append(msg["text"])
        elif kind == "error":
            raise AssertionError("Server error")
        elif kind == "answer_done":
            break

    assert transcript == [QUESTIONS[index]] and requests and len(requests) == len(responses)
    assert calls == [call_key(c) for r in responses for c in client_calls(r)]
    assert results == [(key, name) for key, name, _ in calls]
    for answer, next_input in zip(responses, requests[1:]):
        preceding = next(m for m in reversed(next_input) if m["role"] == "assistant")
        assert text(preceding) == text(answer)
        assert [call_key(c) for c in preceding["tool_calls"]] == [call_key(c) for c in client_calls(answer)]
    earlier = [text(m) for m in requests[0] if m["role"] == "assistant" and not m.get("tool_calls")]
    assert earlier == history["answers"]
    reply = text(responses[-1]).strip()
    assert reply and reply in "".join(deltas) and audible
    history["answers"].append(text(responses[-1]))
    retained = [url for m in requests[0] for url in images(m)]
    if index == 0:
        assert uploads[-2:] == [True, False]
        assert len(retained) == 1
        history["uploaded"] = retained[0]
    if index in (1, 2):
        assert history["uploaded"] in retained
    if index <= 2:
        print("Synthetic date reply", index + 1, repr(reply[:200]), flush=True)
    if index <= 1:
        assert_date(reply, 7)
    if index == 2:
        assert_date(reply, 15)
        fresh = [url for messages in requests[1:] for m in messages
                 if m["role"] == "tool" for url in images(m)]
        assert frame_count and fresh and history["uploaded"] not in fresh
        history["fresh"] = fresh[-1]
    if index >= 3:
        assert history["uploaded"] not in retained and history["fresh"] in retained
    if index == 3:
        assert markers == 1 and [name for _, name in results] == ["show_click"]
    if index == 4:
        assert re.search(r"\b(14|fourteen)\b", reply, re.I)
    print(f"Turn {index+1} passed: requests={len(requests)}, tools={len(calls)}, "
          f"frames={frame_count}, markers={markers}, audio_samples={samples}", flush=True)


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    with connect(BASE.replace("http:", "ws:") + "/ws", origin=BASE,
                 subprotocols=["lab", token]) as ws:
        ready = json.loads(ws.recv(timeout=20))
        assert ready["type"] == "ready" and ready["tuning"]["screenshot_history"] == 2
        check_ready(ready)
        ws.send(json.dumps({"type": "image", "image": desktop(7)}))
        history = {"answers": []}
        fresh = desktop(15)
        for index in range(len(QUESTIONS)):
            if index == 2:
                ws.send(json.dumps({"type": "share", "active": True}))
            turn(ws, index, fresh, history, token)
        ws.send(json.dumps({"type": "share", "active": False}))


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("chat_check.py")]
        print("Chat check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
