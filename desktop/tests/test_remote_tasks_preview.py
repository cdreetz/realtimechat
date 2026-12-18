"""Exercise timing with a real preview helper and disposable local HTTP fixture.

From desktop/ run python3 tests/test_remote_tasks_preview.py [HELPER].
No gateway, credentials, network access beyond loopback or model required.
"""
import asyncio
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from remote_tasks_preview import Check, run


async def trial(binary, timings, reconnect=False):
    calls, failures = [], []
    items = []
    revision = 0

    async def gateway(reader, writer):
        nonlocal revision
        try:
            while line := await reader.readline():
                method, path, _ = line.split()
                assert path == b"/v1/tasks"
                size = 0
                while (field := await reader.readline()) != b"\r\n":
                    assert field
                    if field.lower().startswith(b"content-length:"):
                        size = int(field.split(b":", 1)[1])
                if method == b"POST":
                    body = json.loads(await reader.readexactly(size))
                    assert body["revision"] == f"{revision:032x}"
                    command = body["request"]
                    calls.append(command["op"])
                    if command["op"] == "submit":
                        items.append(dict(id=1, status="running", output="", updated_ms=1,
                                          objective=command["objective"]))
                        await asyncio.sleep(.04)  # Known HTTP delay, before any reply bytes.
                    else:
                        assert command == {"op": "forget", "id": 1}
                        items.clear()
                    revision += 1
                else:
                    assert method == b"GET"
                    calls.append("get")
                    if calls[-3:] == ["submit", "get", "get"]:
                        items[0].update(status="done", output="Copper Meadow " * 35)
                        revision += 1
                data = json.dumps(dict(instance="e" * 32, revision=f"{revision:032x}", items=items)).encode()
                close = b"Connection: close\r\n" if reconnect else b""
                writer.write(b"HTTP/1.1 200 OK\r\nCache-Control: no-store\r\n" + close
                             + f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
                await writer.drain()
                if reconnect:
                    return
        except ConnectionError:
            pass
        except Exception as error:
            failures.append(error)
        finally:
            writer.close()

    async with await asyncio.start_server(gateway, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        env = dict(RT_REMOTE_BASE_URL=f"http://127.0.0.1:{port}/v1",
                   RT_REMOTE_API_KEY="dummy-private-gateway-key", RT_REMOTE_MODEL="test")
        with patch.dict(os.environ, env):
            report = await run(binary, timings)
    assert not failures and not items
    assert calls == ["get", "get", "submit", "get", "get", "get", "forget", "get"]
    assert report["running_after_exit"] and report["submit_to_ack_ms"] >= 35
    assert set(report) - {"timings"} == {
        "running_after_exit", "submit_to_ack_ms", "ack_to_done_ms", "reattach_ms"}
    if timings:
        trace = report["timings"]
        assert all(type(n) in (float, int, bool) and n >= 0 for row in trace.values() for n in row.values())
        for phase in ("submit", "forget"):
            row = trace[phase]
            assert row["reused_connection"] != reconnect and row["extra_gets"] == 0
            parts = ("ws_start_to_post_ms", "post_write_ms", "post_to_first_byte_ms",
                     "post_response_ms", "response_to_first_update_ms", "first_update_to_ack_ms")
            assert abs(sum(row[key] for key in parts) - row["total_ms"]) < .05
        assert trace["submit"]["total_ms"] == report["submit_to_ack_ms"]
        assert trace["submit"]["post_to_first_byte_ms"] >= 35
    else:
        assert "timings" not in report


async def main(binary):
    await trial(binary, False)
    await trial(binary, True)
    await trial(binary, True, reconnect=True)
    with patch.dict(os.environ, RT_REMOTE_BASE_URL="https://example.invalid/v1",
                    RT_REMOTE_API_KEY="dummy-private-gateway-key", RT_REMOTE_MODEL="test"):
        try:
            await run(binary, True)
        except Check as error:
            assert str(error) == "Timings require a loopback tunnel."
        else:
            raise AssertionError("accepted non-loopback timed target")
    print("task timing passed direct, reused, reconnected and refused external target")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable Python assertions.")
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop")
    asyncio.run(asyncio.wait_for(main(target), 40))
