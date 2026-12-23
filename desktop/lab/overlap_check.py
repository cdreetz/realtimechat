"""Prime regression for an occluded Activity Monitor window. Synthetic pixels only."""
import base64
import io
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from websockets.sync.client import connect

BASE = "http://127.0.0.1:" + str(int(os.getenv("RT_LAB_PORT", "8123")))
WIDTH, HEIGHT = 1440, 900
LEFT, TOP, RIGHT, BOTTOM = 38, 545, 1000, 780
FRONT = 440
QUESTIONS = (
    "Can you point to the Activity Monitor window?",
    "like it's a window in the bottom left, but it's behind the other stuff. "
    "You just need to click it so it comes to the front.",
    "Click at normalized coordinates x 166, y 704.",
    "What is seven plus five? Say just the number.",
)


def desktop(foreground=False):
    image = Image.new("RGB", (WIDTH, HEIGHT), "#41699b")
    draw = ImageDraw.Draw(image)

    def label(x, y, text, size=21):
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", size)
        except OSError:
            font = ImageFont.load_default(size=size)
        draw.text((x, y), text, fill="#172535", font=font, anchor="lm")

    def window(x, y, right, bottom, title):
        draw.rounded_rectangle((x, y, right, bottom), radius=14, fill="white", outline="#566478")
        draw.rounded_rectangle((x, y, right, y+62), radius=14, fill="#e1e6ed")
        for n, color in enumerate(("#ff6159", "#ffbf42", "#30bf52")):
            cx = x+26+n*25
            draw.ellipse((cx-8, y+23, cx+8, y+39), fill=color)
        label(x+111, y+31, title, 29)

    draw.rectangle((0, 0, WIDTH, 40), fill="#e2eaf4")
    def notes():
        window(FRONT, 110, 1380, 805, "Notes")
        label(FRONT+50, 232, "Project notes", 33)
        for y, line in enumerate(("Prepare the next agenda", "Review open tasks", "Confirm the schedule")):
            label(FRONT+50, 310+52*y, line, 23)

    if foreground:
        notes()
    label(30, 20, ("Activity Monitor" if foreground else "Notes") + "       File       Edit       View       Window       Help")
    window(LEFT, TOP, RIGHT, BOTTOM, "Activity Monitor")
    label(LEFT+25, TOP+96, "Process Name                % CPU")
    for i, name in enumerate(("WindowServer", "Finder", "Notes")):
        y = TOP+132+35*i
        label(LEFT+25, y, name)
        label(LEFT+304, y, str(11-i*4))
    if not foreground:
        notes()
    draw.rounded_rectangle((375, 814, 1065, 892), radius=22, fill="#bdd0df")
    for i, color in enumerate(("#369bea", "#fff6c2", "#252933", "#359ae8", "#459d64", "#ec5841", "#f6c51b", "#939ca7")):
        x = 398+83*i
        draw.rounded_rectangle((x, 824, x+60, 883), radius=12, fill=color)
    draw.line([(568, 855), (581, 855), (586, 871), (593, 836), (600, 858), (620, 858)], fill="#67ed83", width=3)
    data = io.BytesIO()
    image.save(data, "JPEG", quality=90)
    assert len(data.getvalue()) <= 360 * 1024
    return base64.b64encode(data.getvalue()).decode("ascii")


def exposed(x, y):
    if type(x) is not int or type(y) is not int or not (0 <= x <= 1000 and 0 <= y <= 1000):
        return False
    px, py = x * WIDTH / 1000, y * HEIGHT / 1000
    # Exclude the foreground, Dock, and the close/minimize/full-screen buttons.
    return (LEFT <= px < FRONT and TOP <= py <= BOTTOM
            and not (px < LEFT+99 and py < TOP+62))


def turn(ws, index, screens, seen, windows):
    expected = ["show_click", "click", "click", None][index]
    visual = expected is not None
    tools = []
    recovery = None
    ws.send(json.dumps({"type": "text", "text": QUESTIONS[index]}))
    views, points, deltas = [], [], []
    samples, audible = 0, False
    while True:
        raw = ws.recv(timeout=45)
        if isinstance(raw, bytes):
            pcm = np.frombuffer(raw, dtype="<f4")
            assert pcm.size and np.isfinite(pcm).all()
            samples += pcm.size
            audible |= bool(np.any(np.abs(pcm) > 1e-4))
            continue
        msg = json.loads(raw)
        kind = msg["type"]
        if kind == "error":
            print("Gateway", msg.get("text","")[:160], "after", tools, flush=True)
            raise RuntimeError("gateway error")
        if kind in ("view_window", "action_frame"):
            assert visual and msg["id"] not in seen
            if msg.get("stale"):
                # An explicitly requested get_screen may return its image with
                # a rejection without authorizing or replaying the old click.
                assert msg["explicit"] and recovery is None and not points and not views
                recovery = msg["id"]
            assert len(views) < 3
            seen.add(msg["id"])
            views.append(msg["id"])
            jpeg = screens[windows[0]["app"]]
            ws.send(json.dumps({"type": "frame", "id": msg["id"], "image": jpeg}))
        if kind == "action":
            if msg["tool"] == "list_windows":
                assert msg["frame_id"] in views and not msg["args"]
                ws.send(json.dumps({"type":"action_result","id":msg["id"],"ok":True,"status":"window",
                                    "window_result":{"ok":True,"windows":windows,"truncated":False}}))
                continue
            # A sequence is a valid way to issue one click. Reject extra input
            # and require the same current-turn image as a standalone click.
            print(msg["tool"], msg["args"], flush=True)
            assert msg["tool"] == "action" and expected == "click"
            command, = msg["args"]["commands"]
            assert command["op"] == "click" and command.get("button","left") == "left"
            assert msg["frame_id"] in views
            points.append((command["x"], command["y"]))
            if exposed(*points[-1]) and windows[0]["app"] == "Notes":
                windows.reverse()
            ws.send(json.dumps({"type":"action_result","id":msg["id"],"ok":True,"status":"completed",
                                "steps":[{"op":"click","status":"posted","ms":1}]}))
        if kind == "tool_result":
            result = msg["result"]
            confirmed = (result.get("clicked") is False and result.get("surface") == "desktop"
                         if msg["tool"] == "show_click" else result.get("clicked"))
            tool = msg["tool"]
            if (tool == "action" and msg["status"] == "fresh_screenshot_required"
                    and expected == "click" and recovery is not None):
                assert not tools and not points and result["frame_id"] == recovery
                assert result["input_posted"] is False and result["completed"] == 0
                assert result["steps"] == [] and result["ok"] is False
                assert msg["image"] == f"[image:{recovery}]"
                print("Stale input blocked. Requested image returned in the same round.", flush=True)
                tools.append(("recovery", msg["status"], False))
                continue
            if tool == "action" and result.get("input_posted"):
                step, = [s for s in result["steps"] if s["status"] == "posted"]
                tool, confirmed = step["op"], True
            tools.append((tool, msg["status"], confirmed))
        if kind in ("show_click", "click"):
            assert msg["frame_id"] in seen
            assert kind == msg["tool"]
            if kind == "click":
                assert msg["frame_id"] in views
            points.append((msg["x"], msg["y"]))
            if kind == "click" and exposed(*points[-1]) and windows[0]["app"] == "Notes":
                windows.reverse()
            receipt = "click_result" if kind == "click" else "marker_result"
            payload = {"type":receipt, "id":msg["id"], "ok":True}
            if kind == "show_click":
                payload["surface"] = "desktop"
            ws.send(json.dumps(payload))
        if kind == "delta":
            deltas.append(msg["text"])
        if kind == "answer_done":
            break
    reply = "".join(deltas).strip().lower().replace("’", "'")
    raw_tool = re.search(r"show_click|view_window|tool_call|function_call|[{}<>]|\x60\x60\x60|\x22(tool|x|y|say)\x22\s*:", reply)
    refused = re.search(r"\b(can't|cannot|couldn't|unable|sorry|not visible|don't see|do not see|not able|not possible)\b", reply)
    # A bare post-tool Done is deliberately silent. Require audio otherwise.
    silent_done = visual and reply.strip(" .!…") == "done" and samples == 0
    good = bool(reply and (audible or silent_done) and not raw_tool and not refused)
    if visual:
        if recovery is not None:
            good &= tools[:2] == [("recovery", "fresh_screenshot_required", False), ("click", "ok", True)]
        real = tools[1:] if recovery is not None else tools
        good &= all(t[1] == "ok" for t in real)
        good &= [t for t in real if t[0] not in ("view_window","list_windows")] == [(expected, "ok", True)]
        good &= windows[0]["app"] == ("Notes" if index == 0 else "Activity Monitor")
        if index == 2:
            good &= points == [(166, 704)]
        good &= len(points) == 1 and exposed(*points[0])
    else:
        good &= not tools and not views and not points and bool(re.search(r"\b(12|twelve)\b", reply))
    coords = [p for p in points if all(type(v) is int for v in p)]
    print(f"Turn {index+1}: views={len(views)} points={coords} audio_samples={samples} "
          f"tools={tools} raw_tool={bool(raw_tool)} refusal={bool(refused)} passed={good}", flush=True)
    if not good:
        print("Synthetic reply:", repr(reply[:300]), flush=True)
    return good


def run():
    screens = {"Notes": desktop(), "Activity Monitor": desktop(True)}
    windows = [
        dict(window_id=31, app="Notes", title="Notes", x=306, y=122, width=652, height=772),
        dict(window_id=77, app="Activity Monitor", title="Activity Monitor", x=26, y=606, width=668, height=261),
    ]
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    with connect(BASE.replace("http:", "ws:") + "/ws", origin=BASE,
                 subprotocols=["lab", token]) as ws:
        ready = json.loads(ws.recv(timeout=20))
        assert ready["type"] == "ready" and ready["tools"]
        ws.send(json.dumps({"type": "share", "active": True}))
        seen = set()
        passed = [turn(ws, index, screens, seen, windows) for index in range(len(QUESTIONS))]
        ws.send(json.dumps({"type": "share", "active": False}))
        assert all(passed) and len(seen) >= 1


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        line = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("overlap_check.py")]
        print("Overlap check failed", type(error).__name__, "at", line)
        raise SystemExit(1)
