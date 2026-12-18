"""Prove task-to-planner socket reuse and independence using real Rust helpers."""
import asyncio
from contextlib import asynccontextmanager
from email.parser import BytesHeaderParser
import json
import os
from pathlib import Path
import sys

from remote_pool import QUESTION, ask, measure, response
from remote_tasks_preview import preview, tasks

KEY = "only-this-loopback-key"
EMPTY = {"instance": "a" * 32, "revision": "b" * 32, "items": []}
PRIVATE = "Synthetic task data for the worker only."


class Gateway:
    def __init__(self, close=False):
        self.close = close
        self.connections = 0
        self.calls = []
        self.failures = []
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def serve(self, reader, writer):
        self.connections += 1
        connection = self.connections
        try:
            while line := await reader.readline():
                verb, path, version = line.decode().split()
                head = BytesHeaderParser().parsebytes(await reader.readuntil(b"\r\n\r\n"))
                assert version == "HTTP/1.1"
                assert head.get_all("Authorization") == ["Bearer " + KEY]
                assert "X-Prime-Team-Id" not in head
                self.calls.append((connection, verb, path))
                body = await reader.readexactly(int(head.get("Content-Length", "0")))
                assert KEY.encode() not in body
                if (verb, path) == ("POST", "/v1/chat/completions"):
                    question = json.loads(body)
                    assert question["stream"] and "tools" not in question
                    assert question["messages"][-1]["content"] == QUESTION
                    assert PRIVATE.encode() not in body
                    content = "text/event-stream"
                    data = (b'data: {"choices":[{"delta":{"content":"4"},"finish_reason":"stop"}]}\n\n'
                            b'data: [DONE]\n\n')
                else:
                    content = "application/json"
                    assert path == "/v1/tasks"
                    if verb == "GET":
                        assert not body
                        data = json.dumps(EMPTY).encode()
                    else:
                        assert verb == "POST"
                        assert json.loads(body) == dict(revision=EMPTY["revision"],
                                                        request=dict(op="submit", objective=PRIVATE))
                        self.started.set()
                        await asyncio.wait_for(self.release.wait(), 4)
                        task = dict(id=1, status="running", output="", updated_ms=1, objective=PRIVATE)
                        data = json.dumps(dict(EMPTY, revision="c" * 32, items=[task])).encode()
                close = "Connection: close\r\n" if self.close else ""
                writer.write((f"HTTP/1.1 200 OK\r\n{close}Content-Type: {content}\r\n"
                              f"Content-Length: {len(data)}\r\n\r\n").encode() + data)
                await writer.drain()
                if self.close:
                    return
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        except Exception as error:
            self.failures.append(error)
        finally:
            writer.close()


@asynccontextmanager
async def fixture(close=False):
    g = Gateway(close)
    async with await asyncio.start_server(g.serve, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        env = dict(RT_REMOTE_BASE_URL=f"http://127.0.0.1:{port}/v1", RT_REMOTE_API_KEY=KEY,
                   RT_REMOTE_MODEL="loopback-test")
        try:
            yield g, env
        finally:
            g.release.set()
            if g.failures:
                raise g.failures[0]


async def main(binary):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    read, write, chat = ("GET", "/v1/tasks"), ("POST", "/v1/tasks"), ("POST", "/v1/chat/completions")
    for closed in (False, True):
        async with fixture(close=closed) as (g, env):
            metrics = await measure(binary, env, EMPTY)
            print("server closed connection", closed, "reused", metrics["reused"], flush=True)
            assert metrics["reused"] == (not closed)
            assert g.calls == [(1, *read), (2 if closed else 1, *chat)]
    async with fixture() as (g, env), preview(binary, env, EMPTY) as (_, ws):
        # Withhold the worker response until the complete planner answer
        # arrives. A serial transport would deadlock. Stop must leave the
        # accepted background write alone and never repeat it.
        await ws.send(json.dumps(dict(type="task", op="submit", objective=PRIVATE,
                                      revision=EMPTY["revision"])))
        await asyncio.wait_for(g.started.wait(), 2)
        await ask(ws)
        await asyncio.wait_for(response(ws), 2)
        await ws.send(json.dumps(dict(type="stop")))
        disabled = False
        while True:
            item = json.loads(await asyncio.wait_for(ws.recv(), 2))
            assert item["type"] in {"state", "mic", "clear_audio"}
            if item["type"] == "mic":
                assert item["enabled"] is False
                disabled = True
            if item["type"] == "clear_audio":
                assert disabled
                break
        state = json.loads(await asyncio.wait_for(ws.recv(), 2))
        assert state == {"type": "state", "state": "idle"}
        g.release.set()
        result = await tasks(ws)
        assert result["revision"] == "c" * 32 and result["items"][0]["objective"] == PRIVATE
        assert g.calls == [(1, *read), (1, *write), (2, *chat)]
    print("Planner reused idle socket, recovered closed socket and completed during blocked task write.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable Python assertions.")
    asyncio.run(asyncio.wait_for(main(Path(sys.argv[1]).resolve(strict=True)), 25))
