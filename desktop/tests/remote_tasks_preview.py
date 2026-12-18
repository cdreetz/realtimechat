"""Time one synthetic job on an isolated, empty RT_REMOTE_* gateway.

Run python3 tests/remote_tasks_preview.py [--binary PATH] [--timings] with websockets.
The first preview helper exits while the job runs. A second, fresh profile
retrieves and forgets only the completed test job. No microphone or actions.

--timings requires an HTTP loopback tunnel. It adds a local TCP hop only for
the helpers and no extra gateway calls. Setup GET and WebSocket phases can
overlap. Request-to-first-byte includes the tunnel and durable gateway write.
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


def ms(start, end):
    return round((end - start) * 1000, 2)


class Timing:
    """Time consecutive HTTP/1 exchanges on the helper's serial task client.

    Record only timestamps, connection numbers and the GET/POST distinction.
    A new outbound burst after a response begins the next request. This assumes
    no pipelining or interim 1xx replies, as in the direct rt-gateway fixture.
    """

    def __init__(self):
        self.calls = []
        self.connections = 0
        self.active = set()

    async def relay(self, reader, writer, port):
        self.connections += 1
        connection = self.connections
        accepted = monotonic()
        outputs, pumps = [writer], []
        call = None

        async def pipe(source, target, outgoing):
            nonlocal call
            while block := await source.read(65536):
                now = monotonic()
                if outgoing:
                    if call is None or "response" in call:
                        if block[:1] not in (b"G", b"P") or len(self.calls) >= 16:
                            return
                        call = dict(post=block[:1] == b"P", connection=connection,
                                    connect_ms=connect_ms, request=now)
                        self.calls.append(call)
                    call["sent"] = now
                elif call is not None:
                    call.setdefault("response", now)
                    call["received"] = now
                target.write(block)
                await target.drain()

        try:
            back, upstream = await asyncio.wait_for(asyncio.open_connection("127.0.0.1", port), 3)
            outputs.append(upstream)
            connect_ms = ms(accepted, monotonic())
            pumps = [asyncio.create_task(pipe(reader, upstream, True)),
                     asyncio.create_task(pipe(back, writer, False))]
            await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
        except (OSError, asyncio.TimeoutError):
            pass
        finally:
            for task in pumps:
                task.cancel()
            for output in outputs:
                output.close()
            await asyncio.gather(*pumps, *(w.wait_closed() for w in outputs), return_exceptions=True)

    def metrics(self):
        writes = [c for c in self.calls if c["post"]]
        require(len(writes) == 1 and not self.calls[0]["post"], "Ambiguous task HTTP exchanges.")
        initial, post = self.calls[0], writes[0]
        require("received" in initial and "received" in post
                and initial["received"] <= self.sync <= self.start <= post["request"]
                and post["received"] <= self.first <= self.ack, "Incomplete task timing.")
        return dict(launch_ms=ms(self.launch, self.link),
                    ws_open_ms=ms(self.link, self.open), ws_auth_ms=ms(self.open, self.ready),
                    ready_to_synced_ms=ms(self.ready, self.sync),
                    local_connect_ms=initial["connect_ms"],
                    get_to_first_byte_ms=ms(initial["sent"], initial["response"]),
                    get_response_to_synced_ms=ms(initial["received"], self.sync),
                    reused_connection=initial["connection"] == post["connection"],
                    post_reconnect_ms=0 if initial["connection"] == post["connection"] else post["connect_ms"],
                    extra_gets=len(self.calls) - 2,
                    ws_send_ms=ms(self.start, self.sent),
                    ws_start_to_post_ms=ms(self.start, post["request"]),
                    post_write_ms=ms(post["request"], post["sent"]),
                    post_to_first_byte_ms=ms(post["sent"], post["response"]),
                    post_response_ms=ms(post["response"], post["received"]),
                    response_to_first_update_ms=ms(post["received"], self.first),
                    first_update_to_ack_ms=ms(self.first, self.ack),
                    total_ms=ms(self.start, self.ack))


@asynccontextmanager
async def route(env, timing):
    if timing is None:
        yield env
        return
    url = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/v1/?", env["RT_REMOTE_BASE_URL"])
    require(url and int(url[1]) <= 65535 and url[1] != "80", "Timings require a loopback tunnel.")

    def accept(reader, writer):
        if timing.connections >= 8 or len(timing.active) >= 4:
            writer.close()
            return
        task = asyncio.create_task(timing.relay(reader, writer, int(url[1])))
        timing.active.add(task)
        task.add_done_callback(timing.active.discard)

    listener = await asyncio.start_server(accept, "127.0.0.1", 0)
    try:
        port = listener.sockets[0].getsockname()[1]
        yield dict(env, RT_REMOTE_BASE_URL=f"http://127.0.0.1:{port}/v1")
    finally:
        listener.close()
        for task in timing.active:
            task.cancel()
        await asyncio.gather(*timing.active, return_exceptions=True)
        await listener.wait_closed()


def snapshot(env, timing=None):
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
        if timing is not None:
            start = monotonic()
            conn.connect()
            connected = monotonic()
        conn.request("GET", "/v1/tasks", headers={"Authorization": "Bearer " + env["RT_REMOTE_API_KEY"]})
        response = conn.getresponse()
        if timing is not None:
            headers = monotonic()
        require(response.status == 200 and response.getheader("Cache-Control") == "no-store",
                "Private gateway task access unavailable.")
        data = json.loads(response.read(2 * 1024 * 1024))
        require(TAG.fullmatch(data["instance"]) and TAG.fullmatch(data["revision"])
                and isinstance(data["items"], list), "Invalid gateway snapshot.")
        if timing is not None:
            timing.update(local_connect_ms=ms(start, connected), get_to_headers_ms=ms(connected, headers),
                          headers_to_snapshot_ms=ms(headers, monotonic()))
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
async def preview(binary, env, expected, timing=None):
    with tempfile.TemporaryDirectory() as home:
        child = dict(env, RT_REMOTE_TASKS="server", HOME=home, RT_STATE_DIR=str(Path(home) / "tasks"))
        if timing:
            timing.launch = monotonic()
        proc = await asyncio.create_subprocess_exec(
            str(binary), "--launcher", env=child, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            line = await asyncio.wait_for(proc.stdout.readline(), 8)
            link = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", line)
            require(link, "Preview launch failed.")
            origin, token = (part.decode() for part in link.groups())
            if timing:
                timing.link = monotonic()
            async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                          open_timeout=3, close_timeout=1) as ws:
                if timing:
                    timing.open = monotonic()
                await ws.send(json.dumps(dict(type="auth", token=token)))
                ready = await receive(ws)
                if timing:
                    timing.ready = monotonic()
                require(ready["type"] == "ready" and ready["live"] is False and ready["remote"]
                        and ready["tasks"] and ready["server_tasks"] and ready["agent"]
                        and ready["model"] == env["RT_REMOTE_MODEL"], "Expected private gateway preview.")
                view = await tasks(ws, initial=True)
                if timing:
                    timing.sync = monotonic()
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


async def run(binary, timings=False):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    env = {key: os.getenv(key, "") for key in ("RT_REMOTE_BASE_URL", "RT_REMOTE_MODEL", "RT_REMOTE_API_KEY")}
    require(re.fullmatch(r"[!-~]{16,4096}", env["RT_REMOTE_API_KEY"])
            and re.fullmatch(r"[A-Za-z0-9._/:-]{1,128}", env["RT_REMOTE_MODEL"]), "Set RT_REMOTE_*.")
    binary = binary.resolve(strict=True)
    submit, forget = (Timing(), Timing()) if timings else (None, None)
    if timings:
        require(env["RT_REMOTE_BASE_URL"].startswith("http://127.0.0.1:"),
                "Timings require a loopback tunnel.")
    preflight = {} if timings else None
    empty = await asyncio.to_thread(snapshot, env, preflight)
    require(empty["items"] == [], "Refusing to submit to a nonempty gateway.")
    objective = ('Write a story of about 120 words for children about two friends who repair a kite. '
                 'Use the exact phrase "Copper Meadow" in the first sentence. Return only the story. '
                 f'Omit this test reference from the story: {secrets.token_hex(6)}.')
    async with route(env, submit) as target, preview(binary, target, empty, submit) as (proc, ws):
        start = monotonic()
        await ws.send(json.dumps(dict(type="task", op="submit", objective=objective, revision=empty["revision"])))
        if submit:
            submit.start, submit.sent, submit.first = start, monotonic(), None
        while True:
            view = await tasks(ws)
            if submit and submit.first is None:
                submit.first = monotonic()
            require(len(view["items"]) == 1 and view["items"][0]["objective"] == objective,
                    "Unexpected gateway work during submission.")
            job = view["items"][0]
            if job["status"] != "queued":
                break
        require(job["status"] == "running" and type(job["id"]) is int and job["id"] > 0,
                "No running acknowledgement.")
        ack = monotonic()
        if submit:
            submit.ack = ack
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
    async with route(env, forget) as target:
        attach = monotonic()
        async with preview(binary, target, result, forget) as (_, ws):
            attached = monotonic()
            await ws.send(json.dumps(dict(type="task", op="forget", id=job["id"], revision=result["revision"])))
            if forget:
                forget.start, forget.sent = attached, monotonic()
            cleared = await tasks(ws)
            if forget:
                forget.first = forget.ack = monotonic()
            require(cleared["items"] == [] and cleared["revision"] != result["revision"], "Forget failed.")
    final = await asyncio.to_thread(snapshot, env)
    require(final["instance"] == empty["instance"] and final["revision"] == cleared["revision"]
            and final["items"] == [], "Gateway did not confirm removal.")
    require(len(words) >= 60 and "copper meadow" in " ".join(words).lower(), "Story quality check failed.")
    require(observed_running_offline, "Job completed too early to prove detached execution.")
    report = dict(running_after_exit=True, submit_to_ack_ms=ms(start, ack),
                  ack_to_done_ms=ms(ack, done), reattach_ms=ms(attach, attached))
    if timings:
        report["timings"] = dict(preflight=preflight, submit=submit.metrics(), forget=forget.metrics())
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path(__file__).resolve().parents[1] / "target/release/realtime-desktop")
    parser.add_argument("--timings", action="store_true", help="Separate local and HTTP timings on a loopback tunnel.")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        print(json.dumps(asyncio.run(asyncio.wait_for(run(args.binary, args.timings), 150))))
    except Check as error:
        sys.exit(str(error))
    except asyncio.TimeoutError:
        sys.exit("Gateway task preview timed out.")
    except Exception:
        sys.exit("Gateway task preview failed. Check the isolated gateway and preview binary.")
