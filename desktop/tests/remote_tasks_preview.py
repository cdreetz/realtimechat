"""Time one synthetic job on an isolated, empty RT_REMOTE_* gateway.

Run python3 tests/remote_tasks_preview.py [--binary PATH] with websockets.
The first preview helper exits while the job runs. A second, fresh profile
retrieves and forgets only the completed test job. No microphone or actions.
"""
import argparse
import asyncio
from contextlib import asynccontextmanager
import http.client
import json
import logging
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile
from time import monotonic

import websockets


class Check(Exception):
    """Fixed diagnostics only. Never print credentials, responses or output."""


def require(condition, reason):
    if not condition:
        raise Check(reason)


TAG = re.compile(r"[0-9a-f]{32}")


def snapshot(env):
    # Direct connection only. No ambient proxies, redirects or credential files.
    url = re.fullmatch(r"(https?)://([A-Za-z0-9.-]+)(?::([1-9][0-9]{0,4}))?/v1/?",
                       env["RT_REMOTE_BASE_URL"])
    require(url and (not url[3] or int(url[3]) <= 65535), "Invalid private gateway URL.")
    tls = url[1] == "https"
    require(tls or (url[2] == "127.0.0.1" and url[3] and url[3] != "80"),
            "Use HTTPS or a loopback tunnel.")
    connection = http.client.HTTPSConnection if tls else http.client.HTTPConnection
    conn = connection(url[2], int(url[3]) if url[3] else None, timeout=5)
    try:
        conn.request("GET", "/v1/tasks", headers={"Authorization": "Bearer " + env["RT_REMOTE_API_KEY"]})
        response = conn.getresponse()
        require(response.status == 200 and response.getheader("Cache-Control") == "no-store",
                "Private gateway task access unavailable.")
        data = json.loads(response.read(2 * 1024 * 1024))
        require(TAG.fullmatch(data["instance"]) and TAG.fullmatch(data["revision"])
                and isinstance(data["items"], list), "Invalid gateway snapshot.")
        return data
    finally:
        conn.close()


async def receive(ws):
    packet = await asyncio.wait_for(ws.recv(), 10)
    require(isinstance(packet, str), "Unexpected audio.")
    event = json.loads(packet)
    require(event["type"] in ("ready", "task_status", "tasks"), "Unexpected preview event.")
    return event


async def tasks(ws, initial=False):
    connected, current = not initial, None
    while not connected or current is None:
        event = await receive(ws)
        if event["type"] == "task_status":
            require(event["state"] in ("connecting", "ready"), "Task service unavailable.")
            connected = event["state"] == "ready"
        elif event["type"] == "tasks" and event.get("revision"):
            require(TAG.fullmatch(event["revision"]), "Invalid task revision.")
            current = event
    return current


@asynccontextmanager
async def preview(binary, env, expected):
    with tempfile.TemporaryDirectory() as home:
        child = dict(env, RT_REMOTE_TASKS="server", HOME=home, RT_STATE_DIR=str(Path(home) / "tasks"))
        proc = await asyncio.create_subprocess_exec(
            str(binary), "--launcher", env=child, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            line = await asyncio.wait_for(proc.stdout.readline(), 8)
            link = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", line)
            require(link, "Preview launch failed.")
            origin, token = (part.decode() for part in link.groups())
            async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                          open_timeout=3, close_timeout=1) as ws:
                await ws.send(json.dumps(dict(type="auth", token=token)))
                ready = await receive(ws)
                require(ready["type"] == "ready" and ready["live"] is False and ready["remote"]
                        and ready["tasks"] and ready["server_tasks"] and ready["agent"]
                        and ready["model"] == env["RT_REMOTE_MODEL"], "Expected private gateway preview.")
                view = await tasks(ws, initial=True)
                require(view["revision"] == expected["revision"] and view["items"] == expected["items"],
                        "Fresh profile did not match the gateway exactly.")
                yield proc, ws
            if proc.returncode is None:
                proc.stdin.close()
                require(await asyncio.wait_for(proc.wait(), 5) == 0, "Preview shutdown failed.")
        finally:
            if proc.returncode is None:
                proc.kill()
                await asyncio.wait_for(proc.wait(), 3)


async def run(binary):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    env = {key: os.getenv(key, "") for key in ("RT_REMOTE_BASE_URL", "RT_REMOTE_MODEL", "RT_REMOTE_API_KEY")}
    require(re.fullmatch(r"[!-~]{16,4096}", env["RT_REMOTE_API_KEY"])
            and re.fullmatch(r"[A-Za-z0-9._/:-]{1,128}", env["RT_REMOTE_MODEL"]), "Set RT_REMOTE_*.")
    binary = binary.resolve(strict=True)
    empty = await asyncio.to_thread(snapshot, env)
    require(empty["items"] == [], "Refusing to submit to a nonempty gateway.")
    objective = ('Write a story of about 120 words for children about two friends who repair a kite. '
                 'Use the exact phrase "Copper Meadow" in the first sentence. Return only the story. '
                 f'Omit this test reference from the story: {secrets.token_hex(6)}.')
    async with preview(binary, env, empty) as (proc, ws):
        start = monotonic()
        await ws.send(json.dumps(dict(type="task", op="submit", objective=objective, revision=empty["revision"])))
        while True:
            view = await tasks(ws)
            require(len(view["items"]) == 1 and view["items"][0]["objective"] == objective,
                    "Unexpected gateway work during submission.")
            job = view["items"][0]
            if job["status"] != "queued":
                break
        require(job["status"] == "running" and type(job["id"]) is int and job["id"] > 0,
                "No running acknowledgement.")
        ack = monotonic()
        proc.kill()
        await asyncio.wait_for(proc.wait(), 3)

    # No helper exists during this interval. Completion time includes GET latency
    # and up to one polling interval, rather than an estimate from server clocks.
    observed_running_offline = False
    while True:
        result = await asyncio.to_thread(snapshot, env)
        require(result["instance"] == empty["instance"] and len(result["items"]) == 1,
                "Gateway or task set changed during disconnection.")
        item = result["items"][0]
        require(item["id"] == job["id"] and item["objective"] == objective, "Task identity changed.")
        if item["status"] == "done":
            break
        require(item["status"] == "running", "Detached task did not complete.")
        observed_running_offline = True
        await asyncio.sleep(.1)
    done = monotonic()
    words = item["output"].split()
    # The second profile must match the full output verbatim before Forget.
    attach = monotonic()
    async with preview(binary, env, result) as (_, ws):
        attached = monotonic()
        await ws.send(json.dumps(dict(type="task", op="forget", id=job["id"], revision=result["revision"])))
        cleared = await tasks(ws)
        require(cleared["items"] == [] and cleared["revision"] != result["revision"], "Forget failed.")
    final = await asyncio.to_thread(snapshot, env)
    require(final["instance"] == empty["instance"] and final["revision"] == cleared["revision"]
            and final["items"] == [], "Gateway did not confirm removal.")
    require(len(words) >= 60 and "copper meadow" in " ".join(words).lower(), "Story quality check failed.")
    require(observed_running_offline, "Job completed too early to prove detached execution.")
    return dict(running_after_exit=True, submit_to_ack_ms=round((ack - start) * 1000, 2),
                ack_to_done_ms=round((done - ack) * 1000, 2),
                reattach_ms=round((attached - attach) * 1000, 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "target/release/realtime-desktop")
    logging.disable(logging.CRITICAL)
    try:
        print(json.dumps(asyncio.run(asyncio.wait_for(run(parser.parse_args().binary), 150))))
    except Check as error:
        sys.exit(str(error))
    except asyncio.TimeoutError:
        sys.exit("Gateway task preview timed out.")
    except Exception:
        sys.exit("Gateway task preview failed. Check the isolated gateway and preview binary.")
