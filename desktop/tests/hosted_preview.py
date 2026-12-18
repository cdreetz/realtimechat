"""Opt-in billable text-only check of the hosted planner and draft/review worker.

Set RT_CHAT_BASE_URL (HTTPS), RT_CHAT_MODEL and RT_CHAT_API_KEY explicitly.
Run python3 tests/hosted_preview.py --binary PATH with websockets installed.
Expect four Chat Completions in a successful run. The exact launch uses
one planner request and a local host summary. Only timing and an incremental
delivery flag go to stdout.
"""
import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
from time import monotonic

import websockets


class Check(Exception):
    """Fixed diagnostics only. Never include a provider or helper response."""


def require(condition, reason):
    if not condition:
        raise Check(reason)


def elapsed(start):
    return round(1000 * (monotonic() - start), 2)


async def send(ws, **data):
    await ws.send(json.dumps(data))


async def next_event(ws, *, include_idle=False):
    while True:
        packet = await ws.recv()
        require(isinstance(packet, str), "Unexpected playback audio.")
        event = json.loads(packet)
        kind = event["type"]
        if include_idle and kind == "state" and event["state"] == "idle":
            return event
        if kind in ("state", "clear_audio"):
            continue
        if kind == "metric" and event["label"] != "Model start":
            continue
        if kind == "error":
            message = event.get("message", "")
            status = re.search(r"Planner HTTP ([1-5][0-9]{2})\b", message)
            if status:
                raise Check("Hosted planner returned HTTP " + status[1] + ".")
            if "connection failed" in message:
                raise Check("Hosted planner connection failed or timed out.")
            if "planner event" in message or "planner stream" in message:
                raise Check("Invalid or interrupted hosted planner stream.")
            if "Incomplete model response" in message:
                raise Check("Hosted response ended before completion.")
            raise Check("Helper or hosted planner rejected the request.")
        return event


async def expect(ws, kind):
    event = await next_event(ws)
    # Initial disk sync can republish the empty task list just after auth.
    while kind != "tasks" and event["type"] == "tasks" and event["items"] == []:
        event = await next_event(ws)
    require(event["type"] == kind, "Unexpected preview event or event ordering.")
    return event


async def typed(ws, text, final):
    await send(ws, type="text", text=text, final=final)
    event = await expect(ws, "transcript")
    require(event["text"] == text and event["final"] is final, "Typed transcript mismatch.")


async def arithmetic(ws, timings):
    start = monotonic()
    await typed(ws, "What is 23 plus 19? Give the result in digits in a short sentence.", True)
    await expect(ws, "metric")
    prefix = ""
    first = None
    while True:
        event = await expect(ws, "reply")
        text = event["text"]
        require(text and text.startswith(prefix), "Unexpected answer stream revision.")
        if event["final"]:
            require(prefix, "Arithmetic answer arrived without a streamed prefix.")
            numbers = re.findall(r"\b[0-9]+\b", text)
            require("42" in numbers, "Expected arithmetic result missing in digits.")
            require(numbers in (["42"], ["23", "19", "42"]),
                    "Arithmetic reply included unexpected or reordered numbers.")
            timings["arithmetic_reply_ms"] = elapsed(start)
            timings["incremental_text"] = first != text
            return
        if not prefix:
            first = text
            timings["arithmetic_first_token_ms"] = elapsed(start)
        prefix = text


async def calculator(ws, timings):
    # This request is outside the native grammar. The partial must start the
    # model. No action or reply may cross the socket until the matching final.
    command = "Use the open_app tool to launch the calculator."
    start = monotonic()
    await typed(ws, command, False)
    await asyncio.wait_for(expect(ws, "metric"), 3)
    timings["partial_to_model_start_ms"] = elapsed(start)
    await asyncio.sleep(.35)
    final = monotonic()
    timings["partial_to_final_ms"] = round(1000 * (final - start), 2)
    # The final transcript is an ordered barrier, including any events buffered
    # while the synthetic user paused. Replanning before dispatch also fails.
    await typed(ws, command, True)
    running = completed = None
    preview = "Preview only. No desktop changes."
    while True:
        event = await next_event(ws)
        kind = event["type"]
        if kind == "action":
            require(event["early"] is False, "Model dispatched before final input.")
            # Only describe the failed invariant. Never print the action's
            # arguments, labels, text or the model response.
            action = event["action"]
            if completed is not None:
                if action["kind"] == "describe_desktop":
                    raise Check("Unrequested desktop summary after launch.")
                raise Check("Unrequested extra action after launch.")
            require(action["kind"] == "open_app", "First tool was not an app launch.")
            require(action == {"kind": "open_app", "app": "calculator"},
                    "Launch targeted the wrong app.")
            if running is None:
                require(event["status"] == "running" and type(event["id"]) is int,
                        "Missing preview dispatch.")
                running = event["id"]
                timings["final_to_action_ms"] = elapsed(final)
            else:
                require(event["status"] == "done" and event["id"] == running
                        and event["detail"] == preview,
                        "Preview operation did not complete.")
                completed = monotonic()
                timings["final_to_preview_done_ms"] = round((completed - final) * 1000, 2)
        elif kind == "metric":
            raise Check("Unexpected second planner request for an exact launch.")
        elif kind == "reply":
            # Never trust a preamble or an invented success from the provider.
            require(completed is not None and event["text"] == preview,
                    "Expected only the local summary after the preview result.")
            if event["final"]:
                summary = monotonic()
                timings["final_to_preview_summary_ms"] = round((summary - final) * 1000, 2)
                timings["preview_done_to_summary_ms"] = round((summary - completed) * 1000, 2)
                # Drain through the turn boundary, including any queued restart.
                require((await next_event(ws, include_idle=True))["type"] == "state",
                        "Unexpected activity after local preview summary.")
                return
        else:
            raise Check("Unexpected event during tool preview.")


async def background(ws, timings):
    # No separate worker settings are inherited. The same hosted model drafts
    # and reviews the answer through the production tool-free worker.
    objective = "Return exactly the two words Silver Orchard with no punctuation or other text."
    start = monotonic()
    await send(ws, type="task", op="submit", objective=objective)
    identity = None
    while True:
        items = (await expect(ws, "tasks"))["items"]
        require(len(items) == 1 and items[0]["objective"] == objective, "Unexpected task state.")
        item = items[0]
        if item["status"] == "queued" and identity is None:
            continue
        if identity is None:
            require(item["status"] == "running" and type(item["id"]) is int, "Worker did not start.")
            identity = item["id"]
            timings["worker_running_ms"] = elapsed(start)
            continue
        require(item["id"] == identity and item["status"] == "done", "Draft or review failed.")
        timings["worker_draft_review_ms"] = elapsed(start)
        require(item["output"].strip() == "Silver Orchard", "Reviewed answer missed the exact phrase.")
        return


async def session(proc, model, start):
    line = await asyncio.wait_for(proc.stdout.readline(), 10)
    link = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", line)
    require(link, "Private preview launch failed.")
    origin, token = (part.decode() for part in link.groups())
    async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                  open_timeout=3, close_timeout=1) as ws:
        await send(ws, type="auth", token=token)
        info = await expect(ws, "ready")
        require(info["agent"] and info["tasks"] and info["model"] == model
                and all(info[key] is False for key in ("live", "remote", "server_tasks", "voice", "tts")),
                "Expected a text-only hosted planner in preview.")
        timings = {"launcher_ready_ms": elapsed(start)}
        require((await expect(ws, "tasks"))["items"] == [], "Preview state was not empty.")
        for step, timeout in ((arithmetic, 30), (calculator, 55), (background, 60)):
            try:
                await asyncio.wait_for(step(ws, timings), timeout)
            except Check as error:
                raise Check(f"{step.__name__} check failed. {error}") from None
            except asyncio.TimeoutError:
                raise Check(f"{step.__name__} check timed out.") from None
        return timings


async def run(binary):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    env = {key: os.getenv(key, "") for key in ("RT_CHAT_BASE_URL", "RT_CHAT_API_KEY", "RT_CHAT_MODEL")}
    require(re.fullmatch(r"https://[A-Za-z0-9.-]+(?::[0-9]{1,5})?(?:/[A-Za-z0-9._~/-]*)?",
                         env["RT_CHAT_BASE_URL"])
            and re.fullmatch(r"[!-~]+", env["RT_CHAT_API_KEY"])
            and re.fullmatch(r"[!-~]+", env["RT_CHAT_MODEL"]),
            "Specify HTTPS RT_CHAT_BASE_URL, RT_CHAT_API_KEY and RT_CHAT_MODEL explicitly.")
    if "RT_PRIME_TEAM_ID" in os.environ:
        require(env["RT_CHAT_BASE_URL"].rstrip("/") == "https://api.pinference.ai/api/v1",
                "Prime team routing requires the Prime Inference endpoint.")
        env["RT_PRIME_TEAM_ID"] = os.environ["RT_PRIME_TEAM_ID"]
    with tempfile.TemporaryDirectory() as home:
        env.update(HOME=home, RT_STATE_DIR=str(Path(home) / "tasks"))
        start = monotonic()
        proc = await asyncio.create_subprocess_exec(
            str(binary.resolve(strict=True)), "--launcher", env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            result = await asyncio.wait_for(session(proc, env["RT_CHAT_MODEL"], start), 160)
            proc.stdin.close()
            require(await asyncio.wait_for(proc.wait(), 5) == 0, "Helper shutdown failed.")
            return result
        finally:
            if proc.returncode is None:
                proc.kill()
                await asyncio.wait_for(proc.wait(), 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    logging.disable(logging.CRITICAL)
    try:
        print(json.dumps(asyncio.run(run(parser.parse_args().binary))))
    except Check as error:
        sys.exit(str(error))
    except asyncio.TimeoutError:
        sys.exit("Hosted preview timed out.")
    except Exception:
        sys.exit("Hosted preview failed. Check the helper and service configuration.")
