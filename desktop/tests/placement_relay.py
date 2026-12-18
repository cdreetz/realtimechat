"""Single-use loopback gate for the synthetic Calculator placement trial.

The caller pins the private qwen profile and owns the verified SSH tunnel.
Only the temporary helper gets relay.env. Never log headers or frame data.
"""
import asyncio
import json
import re
import secrets
from time import monotonic

from websockets.frames import OP_BINARY, OP_CLOSE, OP_PING, OP_PONG, OP_TEXT
from websockets.legacy.framing import Frame
from websockets.utils import accept_key

HOST = "127.0.0.1"
ASR = "/v1/realtime?intent=transcription"
VOICE = "/v1/realtime?model=voice"
CHAT = "/v1/chat/completions"
COMMAND = "Open Calculator and move it left and explain gravity"
# The live test has a fixed recording and a single permitted target. Forward
# only literal prefixes. Count incomplete word omissions separately. Never
# infer an action from a guess. Measure production timing in unfiltered preview.
UNSTABLE = re.compile(
    r"(?:open ca(?:n|li|lc-|lculate|lculation)|open calculator and (?:view|loo)|"
    r"open calculator and move it left and (?:x(?:-ray)?|explained|explain [gdr][a-z]{0,11}))"
    r"(?:[.]{1,3}|[,!?])?", re.I | re.ASCII)
SYSTEM = ("Use the speaker's latest correction. Resolve follow-ups from the most recent exchange "
          "unless asked about earlier context. Answer directly without restating the question. "
          "Give just the answer for a simple fact, otherwise one or two short spoken sentences. "
          "This reply has no tools. Realtime Desktop can check supported windows and arrange apps "
          "in live control. Preview simulates actions. Never invent screen contents or claim you took an action.")
UPDATE = {"type": "session.update", "session": {"type": "transcription", "audio": {"input": {
    "format": {"type": "audio/pcm", "rate": 24000},
    "transcription": {"model": "asr"}, "turn_detection": None}}}}
COMMIT = {"type": "input_audio_buffer.commit", "segment": 1}


class Rejected(Exception):
    """Arguments are fixed reason codes only."""


def require(ok, code="shape"):
    if not ok:
        raise Rejected(code)


def message(raw):
    def unique(items):
        obj = dict(items)
        require(len(obj) == len(items))
        return obj

    try:
        item = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
    except (ValueError, RecursionError):
        raise Rejected("shape") from None
    require(type(item) is dict)
    return item


def allowed(text, final):
    if type(text) is not str or not text.isascii():
        return False
    if not text:
        return not final
    if not final and text.endswith("..."):
        text = text[:-3]
    elif text[-1] in (".!?" if final else ".!?,"):
        text = text[:-1]
    if not text or text.endswith(" "):
        return False
    return COMMAND.lower() == text.lower() if final else COMMAND.lower().startswith(text.lower())


def validate_transcript(item, sent_samples):
    """Accept only the two private protocol versions for this one segment."""
    fields = {"type", "text", "final", "segment"}
    if "decoded_samples" in item:
        fields.add("decoded_samples")
        samples = item["decoded_samples"]
        require(item.get("final") is False and type(samples) is int
                and 0 < samples <= min(sent_samples, 25 * 24000))
    require(set(item) == fields and item["type"] == "transcript"
            and type(item["segment"]) is int and item["segment"] == 1
            and type(item["final"]) is bool and isinstance(item["text"], str))


def validate_chat(raw, *, question="explain gravity"):
    body = message(raw)
    require(set(body) == {"model", "stream", "max_completion_tokens", "messages"}
            and body["model"] == "qwen" and body["stream"] is True
            and type(body["max_completion_tokens"]) is int and body["max_completion_tokens"] == 768
            and type(body["messages"]) is list and len(body["messages"]) == 2, "chat_scope")
    system, user = body["messages"]
    require(system == {"role": "system", "content": SYSTEM}
            and type(user) is dict and set(user) == {"role", "content"} and user["role"] == "user"
            and type(user["content"]) is str
            and re.fullmatch(re.escape(question) + r"[.!?]?", user["content"], re.ASCII | re.I), "chat_scope")


async def headers(reader):
    raw = await reader.readuntil(b"\r\n\r\n")
    require(len(raw) <= 16384)
    first, *lines = raw[:-4].decode("ascii").split("\r\n")
    result = {}
    for line in lines:
        name, sep, value = line.partition(":")
        name = name.lower()
        require(sep and re.fullmatch("[a-z0-9-]+", name) and name not in result
                and re.fullmatch("[ -~]*", value))
        result[name] = value.strip()
    return first, result


class Relay:
    _question = "explain gravity"

    def __init__(self, port, token, *, verify_tunnel, before_action=None, preview=False):
        require(type(preview) is bool and (not preview or before_action is None), "config")
        self._preview = preview
        require(type(port) is int and 0 < port <= 65535 and callable(verify_tunnel)
                and isinstance(token, str) and re.fullmatch("[!-~]{16,4096}", token), "config")
        self._port, self._token = port, token
        self._verify, self._before = verify_tunnel, before_action
        self._key = secrets.token_hex(32)
        self._jobs = set()
        self._clients = set()
        self._configured = False
        self._chat_claimed = False
        self._server = None
        self.env = {}
        self.reason = None
        self._start = None
        self.evidence = []
        self.progress = []
        self.failed = asyncio.Event()
        self.metrics = dict(asr_connections=0, asr_bytes=0, asr_partials=0, asr_commits=0, withheld=0,
                            asr_finals=0, tts_connections=0, tts_speaks=0, tts_bytes=0,
                            tts_done=0, chat_requests=0, rejected=0)

    async def __aenter__(self):
        require(self._server is None, "used")
        self._server = await asyncio.start_server(self._accept, HOST, 0, limit=16384)
        self._host = f"{HOST}:{self._server.sockets[0].getsockname()[1]}"
        self.env = dict(RT_REMOTE_BASE_URL=f"http://{self._host}/v1",
                        RT_REMOTE_API_KEY=self._key, RT_REMOTE_MODEL="qwen")
        return self

    async def __aexit__(self, *_):
        self._server.close()
        for client in self._clients:
            client.close()
        jobs = list(self._jobs)
        for task in jobs:
            task.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        await self._server.wait_closed()

    def _accept(self, reader, writer):
        if self._server is None or not self._server.is_serving() or self.failed.is_set() or len(self._jobs) >= 5:
            writer.close()
            return
        task = asyncio.create_task(self._serve(reader, writer))
        self._clients.add(writer)
        self._jobs.add(task)
        task.add_done_callback(self._jobs.discard)
        task.add_done_callback(lambda _: self._clients.discard(writer))

    def _reject(self, reason):
        if not self.failed.is_set():
            self.reason = reason
            self.metrics["rejected"] += 1
            self.failed.set()
            self._server.close()
            for task in self._jobs:
                if task != asyncio.current_task():
                    task.cancel()

    async def _serve(self, reader, writer):
        try:
            await asyncio.wait_for(self._route(reader, writer), 45)
        except Rejected as error:
            self._reject(error.args[0])
        except (ConnectionError, asyncio.IncompleteReadError):
            pass  # Stop drops the helper's speech connections.
        except Exception:
            self._reject("transport")
        finally:
            writer.close()

    async def _route(self, reader, writer):
        line, fields = await asyncio.wait_for(headers(reader), 3)
        require(secrets.compare_digest(fields.get("authorization", ""), "Bearer " + self._key)
                and fields.get("host") == self._host
                and not {"origin", "transfer-encoding", "expect"}.intersection(fields), "auth")
        metrics = self.metrics
        if line == f"POST {CHAT} HTTP/1.1":
            require(metrics["asr_finals"] == 1 and not self._chat_claimed, "chat_order")
            require(fields.get("content-type") == "application/json" and "upgrade" not in fields
                    and re.fullmatch("[1-9][0-9]{0,3}", fields.get("content-length", "")))
            self._chat_claimed = True
            body = await asyncio.wait_for(reader.readexactly(int(fields["content-length"])), 3)
            validate_chat(body, question=self._question)
            extra = f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close"
        else:
            require(line in {f"GET {ASR} HTTP/1.1", f"GET {VOICE} HTTP/1.1"}, "route")
            asr = line == f"GET {ASR} HTTP/1.1"
            key = fields.get("sec-websocket-key", "")
            require(fields.get("connection", "").lower() == "upgrade" and "content-length" not in fields
                    and fields.get("upgrade", "").lower() == "websocket"
                    and fields.get("sec-websocket-version") == "13"
                    and re.fullmatch("[A-Za-z0-9+/]{22}==", key))
            counter = "asr_connections" if asr else "tts_connections"
            require(metrics[counter] == 0, "duplicate")
            metrics[counter] += 1
            body = b""
            extra = ("Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\n"
                     f"Sec-WebSocket-Key: {key}")
        source, dest = await asyncio.wait_for(asyncio.open_connection(HOST, self._port), 3)
        try:
            # Check listener ownership after connecting, with no await
            # between the check and the credential write. No redirects.
            try:
                verified = self._verify()
                require(verified is None or verified is True)
            except Exception:
                raise Rejected("tunnel") from None
            require(not self.failed.is_set())
            if body:
                metrics["chat_requests"] += 1
            dest.write((f"{line}\r\nHost: {HOST}:{self._port}\r\nAuthorization: Bearer {self._token}\r\n"
                        f"{extra}\r\n\r\n").encode("ascii") + body)
            await dest.drain()
            status, reply = await headers(source)
            if body:
                await self._answer(source, writer, status, reply)
                return
            accepted = accept_key(key)
            require(status.startswith("HTTP/1.1 101 ") and reply.get("sec-websocket-accept") == accepted
                    and reply.get("connection", "").lower() == "upgrade"
                    and reply.get("upgrade", "").lower() == "websocket"
                    and not {"sec-websocket-extensions", "sec-websocket-protocol"}.intersection(reply), "upgrade")
            writer.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                          f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accepted}\r\n\r\n").encode())
            await writer.drain()
            jobs = [asyncio.create_task(self._pump(reader, dest, True, asr)),
                    asyncio.create_task(self._pump(source, writer, False, asr))]
            try:
                await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
            finally:
                for job in jobs:
                    job.cancel()
                results = await asyncio.gather(*jobs, return_exceptions=True)
            for result in results:
                if isinstance(result, Rejected):
                    raise result
                if isinstance(result, Exception) and not isinstance(result, (ConnectionError, asyncio.IncompleteReadError)):
                    raise Rejected("frame")
        finally:
            dest.close()

    @staticmethod
    async def _answer(source, writer, status, fields):
        require(status.startswith("HTTP/1.1 200 ")
                and fields.get("content-type", "").split(";")[0] == "text/event-stream"
                and "content-encoding" not in fields, "chat_response")
        # Retain only framing, never upstream cookies or arbitrary metadata.
        framing = ""
        if "transfer-encoding" in fields:
            require(fields["transfer-encoding"].lower() == "chunked" and "content-length" not in fields)
            framing = "Transfer-Encoding: chunked\r\n"
        elif "content-length" in fields:
            size = fields["content-length"]
            require(re.fullmatch("[0-9]{1,7}", size) and int(size) <= 4 * 1024 * 1024)
            framing = f"Content-Length: {size}\r\n"
        writer.write(("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                      f"{framing}Connection: close\r\n\r\n").encode())
        budget = 4 * 1024 * 1024
        while block := await source.read(65536):
            budget -= len(block)
            require(budget >= 0)
            writer.write(block)
            await writer.drain()

    async def _pump(self, reader, writer, sending, asr):
        while True:
            frame = await Frame.read(reader.readexactly, mask=sending,
                                     max_size=32768 if asr or sending else 4 * 1024 * 1024)
            require(frame.fin)
            if frame.opcode == OP_CLOSE:
                return
            if frame.opcode not in (OP_PING, OP_PONG):
                if asr:
                    if await self._asr(frame, sending) is False:
                        continue
                else:
                    self._tts(frame, sending)
            require(not self.failed.is_set())
            frame.write(writer.write, mask=sending)
            await writer.drain()

    def _note(self, text, disposition, arrival, decoded, received):
        # Fixed fixture landmarks only, never the hypothesis, its length
        # or a hash of it. A guess can match a landmark and still be held.
        if len(self.evidence) >= 64 or self._start is None:
            return
        pos = "other"
        if text.isascii():
            value = text.rstrip(".,!?").lower()
            base = "open calculator"
            for label, end in (("app", ""), ("move", " and move"), ("left", " and move it left"),
                               ("and", " and move it left and"), ("topic", " and move it left and explain")):
                if value == base + end or value.startswith(base + end + " "):
                    pos = label
            if pos == "and":
                if value != base + " and move it left and":
                    pos = "suffix"
                elif value != text.lower():
                    pos = "dangling"
        self.evidence.append([round(1000 * (arrival - self._start)), pos, disposition,
                              round(1000 * (monotonic() - arrival)), self.metrics["asr_commits"]])
        # Count samples only. The independent window check can span another
        # outgoing frame. These offsets exclude local audio not yet relayed.
        self.progress.append([decoded, received, self.metrics["asr_bytes"] // 2])

    async def _asr(self, frame, sending):
        m = self.metrics
        if sending and frame.opcode == OP_BINARY:
            require(self._configured and not m["asr_commits"] and frame.data
                    and len(frame.data) % 960 == 0 and m["asr_bytes"] + len(frame.data) <= 12 * 48000)
            if not m["asr_bytes"]:
                self._start = monotonic()
            m["asr_bytes"] += len(frame.data)
            return
        require(frame.opcode == OP_TEXT)
        item = message(frame.data)
        if sending:
            if not self._configured:
                require(item == UPDATE and type(item["session"]["audio"]["input"]["format"]["rate"]) is int)
                self._configured = True
            else:
                require(m["asr_bytes"] and not m["asr_commits"] and item == COMMIT
                        and type(item["segment"]) is int)
                m["asr_commits"] += 1
            return
        validate_transcript(item, m["asr_bytes"] // 2)
        final, text = item["final"], item["text"]
        decoded, received = item.get("decoded_samples"), m["asr_bytes"] // 2
        arrival = monotonic()
        require(m["asr_bytes"] and not m["asr_finals"] and (not final or m["asr_commits"]), "asr_order")
        if self._preview and not final:
            require(type(text) is str and len(text.encode()) <= 512, "asr_mismatch")
            m["asr_partials"] += 1
            self._note(text, "sent", arrival, decoded, received)
            return
        if (not final and type(text) is str and not allowed(text, False)
                and UNSTABLE.fullmatch(text) and m["withheld"] < 16):
            m["withheld"] += 1
            self._note(text, "held", arrival, decoded, received)
            return False
        require(allowed(text, final), "asr_mismatch")
        if text and self._before is not None:
            try:
                result = await asyncio.wait_for(self._before(), 1)
                require(result is None or result is True)
            except Exception:
                raise Rejected("observer") from None
        m["asr_finals" if final else "asr_partials"] += 1
        self._note(text, "final" if final else "sent", arrival, decoded, received)

    def _tts(self, frame, sending):
        m = self.metrics
        if sending:
            require(frame.opcode == OP_TEXT and m["chat_requests"] == 1
                    and m["tts_speaks"] == m["tts_done"] < 32)
            item = message(frame.data)
            require(set(item) == {"type", "text"} and item["type"] == "speak"
                    and type(item["text"]) is str and item["text"].strip()
                    and len(item["text"].encode()) <= 2048 and "\0" not in item["text"])
            m["tts_speaks"] += 1
            self._before_pcm = m["tts_bytes"]
        else:
            require(m["tts_speaks"] == m["tts_done"] + 1)
            if frame.opcode == OP_BINARY:
                require(frame.data and len(frame.data) % 2 == 0
                        and m["tts_bytes"] + len(frame.data) <= 120 * 48000)
                m["tts_bytes"] += len(frame.data)
            else:
                require(frame.opcode == OP_TEXT and message(frame.data) == {"type": "done"}
                        and m["tts_bytes"] > self._before_pcm)
                m["tts_done"] += 1
