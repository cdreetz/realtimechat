"""Disposable loopback fault injector for a private rt-gateway test.

On the test host, from desktop/:
    python3 tests/cut_asr.py --listen 8871 --gateway 8870 --seconds 120

Forward the test SSH tunnel to 127.0.0.1:8871 instead of the gateway.
Use synthetic speech in preview. No credentials or payloads are logged.
Exit status is zero if the cut occurred before shutdown, one otherwise.
"""
import argparse
import asyncio
import json
import signal
import weakref


_claimed = weakref.WeakSet()
_active = set()
_target = b"GET /v1/realtime?intent=transcription HTTP/1.1"


async def _write(writer, data):
    writer.write(data)
    await asyncio.wait_for(writer.drain(), 5)


async def _handshake(client, upstream, reader, writer, once):
    if once.is_set() or once in _claimed:
        return False
    header = await client.readuntil(b"\r\n\r\n")
    await _write(upstream, header)
    lines = header.split(b"\r\n")
    if lines[0] != _target or not any(
        line.lower().split(b":", 1)[0] == b"upgrade"
        and line.partition(b":")[2].strip().lower() == b"websocket"
        for line in lines[1:]
    ):
        return False
    reply = await reader.readuntil(b"\r\n\r\n")
    # Reserve on successful upgrade, before yielding. A second socket must
    # pass through even if it produces its first hypothesis sooner.
    inspect = (reply.startswith(b"HTTP/1.1 101 ") and not once.is_set()
               and once not in _claimed)
    if inspect:
        _claimed.add(once)
    await _write(writer, reply)
    return inspect


async def _frame(reader):
    # rt-gateway sends single, unmasked, uncompressed text frames. Preserve
    # the original bytes, including control frames and extended lengths.
    header = await reader.readexactly(2)
    size = header[1] & 127
    if size >= 126:
        extra = await reader.readexactly(2 if size == 126 else 8)
        size = int.from_bytes(extra, "big")
        header += extra
    if header[1] & 128 or size > 128 * 1024:
        raise ValueError("invalid gateway frame")
    payload = await reader.readexactly(size)
    cut = False
    if header[0] == 0x81:
        data = json.loads(payload)
        cut = (isinstance(data, dict) and data.get("type") == "transcript"
               and data.get("final") is False and isinstance(data.get("text"), str)
               and bool(data["text"].strip()))
    return header + payload, cut


async def _pipe(reader, writer, once=None):
    while True:
        if once is None:
            block = await asyncio.wait_for(reader.read(65536), 90)
            if not block:
                return
            await _write(writer, block)
        else:
            block, cut = await asyncio.wait_for(_frame(reader), 90)
            await _write(writer, block)
            if cut:
                # A bare TCP EOF after the partial, without a WS close frame.
                writer.close()
                once.set()
                return


async def relay(reader, writer, port, once):
    """Pass one connection to the loopback gateway. Share one asyncio.Event."""
    peer = writer.get_extra_info("peername")
    if not peer or peer[0] not in ("127.0.0.1", "::1") or len(_active) >= 32:
        writer.close()
        return
    _active.add(writer)
    writers = [writer]
    tasks = []
    try:
        back, upstream = await asyncio.wait_for(
            asyncio.open_connection("127.0.0.1", port), 5)
        writers.append(upstream)
        inspect = await asyncio.wait_for(
            _handshake(reader, upstream, back, writer, once), 8)
        tasks = [
            asyncio.create_task(_pipe(reader, upstream)),
            asyncio.create_task(_pipe(back, writer, once if inspect else None)),
        ]
        await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
        pass
    finally:
        for task in tasks:
            task.cancel()
        for stream in writers:
            stream.close()
        _active.discard(writer)
        await asyncio.gather(*tasks, return_exceptions=True)
        closed = asyncio.gather(*(w.wait_closed() for w in writers), return_exceptions=True)
        try:
            await asyncio.wait_for(closed, 2)
        except asyncio.TimeoutError:
            for stream in writers:
                stream.transport.abort()


async def main(args):
    once = asyncio.Event()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop.set)
    loop.call_later(args.seconds, stop.set)
    server = await asyncio.start_server(
        lambda r, w: relay(r, w, args.gateway, once), "127.0.0.1", args.listen)
    async with server:
        await stop.wait()
    return 0 if once.is_set() else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", type=int, required=True)
    parser.add_argument("--gateway", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=120)
    args = parser.parse_args()
    if (not 0 < args.listen < 65536 or not 0 < args.gateway < 65536
            or args.listen == args.gateway or not 0 < args.seconds <= 600):
        parser.error("Specify distinct valid ports and a duration from 1 to 600 seconds.")
    raise SystemExit(asyncio.run(main(args)))
