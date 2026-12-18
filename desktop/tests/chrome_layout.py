"""Chrome layout decisions through the real preview launcher, with a held loopback planner.

From desktop/ run python3 -B tests/chrome_layout.py [target/release/realtime-desktop].
No mic, live desktop, system browser, provider credentials or external network.
"""
import asyncio
from email.parser import BytesHeaderParser
import json
import os
from pathlib import Path
import re
import sys

from desktop_awareness import PREVIEW, preview
from overlap import FIRST, HTTP, MODEL, REST, delta


NEW = "Open a new Chrome window on the left"
OPEN = "Open Chrome and put it on the right"
FOLLOW = "Move it to the top left."


def chrome(mode, layout=None):
    return {"kind": "chrome", "mode": mode if layout is None else {mode: layout}}


async def mixed(ui, connections, command, action):
    words = command + " and explain gravity"
    for draft in (command, command + " and explain", words):
        await ui.transcript(draft, False)
        await ui.barrier()  # No partial action, approval, planner or answer.
        assert connections.empty()
    await ui.transcript(words, True)
    running = await ui.expect("action", action=action, status="running", early=False)
    ident = running["id"]
    assert type(ident) is int and 0 < ident < 2**53 and ident not in ui.ids
    ui.ids.add(ident)
    await ui.expect("metric", label="Model start")
    reader, writer = await asyncio.wait_for(connections.get(), 3)
    try:
        assert await reader.readline() == b"POST /v1/chat/completions HTTP/1.1\r\n"
        headers = BytesHeaderParser().parsebytes(await reader.readuntil(b"\r\n\r\n"))
        assert "Authorization" not in headers and "X-Prime-Team-ID" not in headers
        size = int(headers["Content-Length"])
        assert 0 < size <= 8192
        body = json.loads(await reader.readexactly(size))
        assert set(body) == {"model", "messages", "stream", "max_completion_tokens"}
        assert body["model"] == MODEL and body["stream"] is True
        system, user = body["messages"]  # No previous commands, tool results or chat history.
        assert set(system) == {"role", "content"} and system["role"] == "system"
        assert "no tools" in system["content"]
        assert user == {"role": "user", "content": "explain gravity"}
        assert not re.search(r"\b(?:chrome|left|right|layout|move|new_window_at|open_at)\b",
                             json.dumps(body), re.I)

        # The preview must complete while the model is still waiting for
        # response headers. An implementation serializing either lane fails.
        await ui.expect("action", action=action, id=ident, status="done", early=False, detail=PREVIEW)
        await ui.barrier()
        writer.write(HTTP + delta(FIRST))
        await writer.drain()
        await ui.expect("reply", text=FIRST, final=False)
        writer.write(delta(REST, final=True))
        await writer.drain()
        answer = await ui.expect("reply", text=FIRST + REST)
        if not answer["final"]:
            answer = await ui.expect("reply", text=FIRST + REST, final=True)
        assert not answer.get("interrupted")
    finally:
        writer.close()
        await writer.wait_closed()
    await ui.barrier()
    await ui.preview_actions(FOLLOW, chrome("follow", "top_left"))
    assert connections.empty()


async def exercise(ui, connections):
    await ui.preview_actions(NEW + ".", chrome("new_window_at", "left"),
                             partials=("Open a new Chrome window", NEW, NEW + "."))
    await ui.preview_actions("Move it right.", chrome("follow", "right"))
    await ui.preview_actions(FOLLOW, chrome("follow", "top_left"))
    await ui.send(type="stop")
    await ui.expect("mic", enabled=False)
    await ui.barrier()
    await ui.refusal(FOLLOW, "which app")

    # Change a seemingly complete partial. The only receipt must be for
    # the revised final layout, with no plain activation or fresh window.
    await ui.preview_actions(OPEN + ".", chrome("open_at", "right"),
                             partials=("Open Chrome", "Open Chrome and put it on the left"))
    await ui.preview_actions("Move Google Chrome to the top right.", chrome("place", "top_right"))
    await ui.preview_actions(FOLLOW, chrome("follow", "top_left"))
    await ui.preview_actions("Maximize Chrome.", chrome("place", "maximize"))
    await ui.preview_actions("Open a new window in Chrome, then move it to the bottom left.",
                             chrome("new_window_at", "bottom_left"))
    await ui.preview_actions("Open two Chrome windows side by side.", chrome("pair"))
    await ui.refusal(FOLLOW, "which app")

    await ui.transcript(NEW, False)
    await ui.barrier()
    await ui.refusal("Don't open a new Chrome window on the left.", "chrome")
    await ui.refusal("Open Chrome and move Safari left.", "chrome")
    await ui.refusal(NEW + " and explain the contents of my window.", "separately")
    assert connections.empty()
    await mixed(ui, connections, NEW, chrome("new_window_at", "left"))
    await mixed(ui, connections, "Open Chrome and put it on the left", chrome("open_at", "left"))


async def main(binary):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    connections = asyncio.Queue()
    async with await asyncio.start_server(
            lambda r, w: connections.put_nowait((r, w)), "127.0.0.1", 0) as server:
        base = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
        async with preview(binary, RT_CHAT_BASE_URL=base, RT_CHAT_MODEL=MODEL) as (ui, ready):
            assert ready["limited"] is False and ready["model"] == MODEL
            await exercise(ui, connections)
        assert connections.empty(), "Unexpected additional planner request"


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        sys.exit("Enable assertions and supply at most one helper path.")
    target = sys.argv[1] if len(sys.argv) == 2 else "target/release/realtime-desktop"
    asyncio.run(asyncio.wait_for(main(Path(target).resolve(strict=True)), 30))
    print("Chrome layout preview, revised partials, Stop, follow-ups and isolated streaming questions passed.")
