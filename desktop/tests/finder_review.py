"""Check a Mac helper's real Finder lookup and refusal paths without opening a file.

Requires one supported, unambiguous file in the upper right of the main desktop.
No provider credentials, microphone, screen capture or positive consent.
"""
import argparse
import asyncio
import json
from pathlib import Path
import re
import sys
import tempfile
from time import monotonic

import websockets

from desktop_awareness import Panel


async def exercise(ui):
    await ui.expect("ready", platform="macos", live=True, limited=False, agent=False,
                    tasks=False, remote=False, voice=False, tts=False)
    action = {"kind": "desktop_file", "corner": "top_right"}
    question = "Open the file on the top right of my desktop."
    seen = set()
    result = {}
    for decision in ("decline", "stop"):
        await ui.transcript(question, False)
        await ui.barrier()
        start = monotonic()
        await ui.transcript(question, True)
        review = await ui.expect("action", action=action, status="approval", early=False)
        result[decision + "_review_ms"] = round((monotonic() - start) * 1000, 2)
        ident = review["id"]
        assert type(ident) is int and ident not in seen
        seen.add(ident)
        match = re.fullmatch(r"Open “([^/]+)” from the top right of the main Desktop in (TextEdit|Preview)\?",
                             review["detail"])
        assert match and "path" not in review
        if decision == "decline":
            await ui.send(type="approve", id=ident, allow=False)
        else:
            await ui.send(type="stop")
            await ui.expect("mic", enabled=False)
        receipt = await ui.expect("action", action=action, status="cancelled", id=ident)
        assert match[1] not in receipt["detail"]
        if decision == "decline":
            for final in (False, True):
                answer = await ui.expect("reply", final=final)
                assert match[1] not in answer["text"]
        await ui.barrier()
    return result


async def run(helper):
    with tempfile.TemporaryDirectory() as home:
        env = dict(HOME=home, TMPDIR=home, PATH="/usr/bin:/bin",
                   RT_STATE_DIR=str(Path(home) / "tasks"), RT_FORECASTS="0")
        proc = await asyncio.create_subprocess_exec(
            helper, "--launcher", "--live", env=env, cwd=home,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL)
        try:
            line = await asyncio.wait_for(proc.stdout.readline(), 8)
            match = re.fullmatch(rb"http://127\.0\.0\.1:([1-9][0-9]{0,4})/#token=([A-Za-z0-9]{32,128})\n", line)
            assert match and int(match[1]) <= 65535
            host = "127.0.0.1:" + match[1].decode("ascii")
            async with websockets.connect("ws://" + host + "/ws", origin="http://" + host,
                                          open_timeout=3, close_timeout=1, max_size=32768,
                                          proxy=None) as ws:
                ui = Panel(ws)
                await ui.send(type="auth", token=match[2].decode("ascii"))
                result = await exercise(ui)
        finally:
            proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), 4)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
        assert proc.returncode == 0
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--live-review", action="store_true", required=True)
    options = parser.parse_args()
    if sys.platform != "darwin" or not __debug__:
        parser.error("Run with assertions on a logged-in Mac.")
    print(json.dumps(asyncio.run(run(options.helper.resolve(strict=True)))))
