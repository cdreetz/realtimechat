"""One pinned spoken Calculator button request in private-server preview.

Debian 12:
    python3 tests/remote_named.py --write-clip /tmp/seven.pcm
Copy the PCM and retain the printed digest separately. On the Mac, with
RT_REMOTE_* set for the private loopback tunnel:
    python3 tests/remote_named.py --binary "$HELPER" --clip /tmp/seven.pcm --sha256 "$SHA"

Times start at the first 20 ms input frame. One helper, one speech stream,
one turn and one approval. No microphone capture, audio playback or live host.
"""
import argparse
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import tempfile
from time import monotonic


LABEL = "Press the seven button in Calculator."
ACTION = {"kind": "activate_control", "app": "calculator"}


class Check(Exception):
    """Only fixed reasons can enter the report."""


def require(condition, reason):
    if not condition:
        raise Check(reason)


def write_clip(path):
    # No Python network dependencies or provider environment on the build host.
    opts = dict(env={"PATH": "/usr/bin:/bin", "LANG": "C"}, stderr=subprocess.DEVNULL, timeout=6)
    wav = subprocess.check_output(["espeak-ng", "-v", "en-us", "-s", "148", "--stdout", LABEL], **opts)
    pcm = subprocess.check_output(
        ["sox", "-D", "-t", "wav", "-", "-t", "raw", "-c", "1", "-r", "24000",
         "-b", "16", "-e", "signed-integer", "-L", "-"], input=wav, **opts)
    require(48000 <= len(pcm) <= 6 * 48000 and len(pcm) % 2 == 0, "Invalid synthetic recording.")
    with path.open("xb") as stream:
        stream.write(pcm)
    return dict(status="written", label=LABEL, sha256=hashlib.sha256(pcm).hexdigest(), bytes=len(pcm))


def fixture(path, digest, frame):
    require(re.fullmatch("[0-9a-f]{64}", digest) and path.is_file()
            and 48000 <= path.stat().st_size <= 6 * 48000, "Invalid pinned clip.")
    raw = path.read_bytes()
    require(len(raw) % 2 == 0 and hashlib.sha256(raw).hexdigest() == digest, "Clip digest mismatch.")
    return raw + bytes(-len(raw) % frame + 50 * frame)


async def measure(ws, sample, result):
    from remote_action import PREVIEW, event, feed

    async def expect(kind, **fields):
        item = await event(ws)
        if item["type"] == "metric" and item["label"] == "Model start":
            result["model_starts"] += 1
            raise Check("Unexpected planner start.")
        require(item["type"] == kind and all(
            type(item.get(k)) is type(v) and item[k] == v for k, v in fields.items()
        ), f"Unexpected event while awaiting {fields.get('status', kind)}.")
        return item

    await expect("state", state="listening")
    start = monotonic()
    sender = asyncio.create_task(feed(ws, sample, start))
    try:
        await expect("clear_audio")
        await expect("state", state="hearing")
        await expect("metric", label="First transcript")
        while True:
            item = await expect("transcript")
            now = monotonic()
            text = " ".join(item["text"].lower().split())
            if item["final"] is True:
                result["final_ms"] = round(1000 * (now - start), 2)
                result["final_match"] = bool(re.fullmatch(
                    r"press the (?:seven|7) button in calculator[.!?]?", text))
                require(result["final_match"], "Final differed from the synthetic command.")
                require(result["first_partial_ms"] is not None, "No nonempty partial.")
                final = now
                break
            require(item["final"] is False, "Malformed partial.")
            if text and result["first_partial_ms"] is None:
                result["first_partial_ms"] = round(1000 * (now - start), 2)

        await expect("state", state="thinking")
        approval = await expect("action", status="approval", action=ACTION)
        now = monotonic()
        result.update(approvals=1, approval_ms=round(1000 * (now - start), 2),
                      final_to_approval_ms=round(1000 * (now - final), 2))
        op = approval["id"]
        require(approval["early"] is False and type(op) is int and 0 < op < 2**53,
                "Invalid or speculative approval.")
        require(approval["detail"] in {
            f"Preview only. Requested Calculator · button “{value}”. No controls were read."
            for value in ("seven", "7")
        }, "Missing named Calculator preview proof.")
        # The caller also checked ready.live is exactly false on this socket.
        await ws.send(json.dumps(dict(type="approve", id=op, allow=True)))
        action = dict(action=ACTION, id=op, early=False)
        await expect("action", **action, status="running", detail="")
        await expect("metric", label="First action")
        await expect("action", **action, status="done", detail=PREVIEW)
        result["completed"] = 1
        await expect("metric", label="First token")
        for done in (False, True):
            reply = await expect("reply", text=PREVIEW)
            require(reply["final"] is done and reply.get("interrupted", False) is False,
                    "Preview summary was not clean.")
        await expect("state", state="listening")
        await sender
    finally:
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)

    # Drain through an ordered barrier. A new turn, approval, model start,
    # recovery or audio packet queued during trailing quiet also fails.
    await ws.send(json.dumps(dict(type="stop")))
    await expect("mic", enabled=False)
    await expect("clear_audio")
    await expect("state", state="idle")


async def session(app, model, sample, result):
    import websockets
    from remote_action import enable_mic, event

    line = await asyncio.wait_for(app.stdout.readline(), 6)
    link = re.fullmatch(rb"(http://127\.0\.0\.1:[1-9][0-9]{0,4})/#token=([A-Za-z0-9]{32,128})\n", line)
    require(link, "Missing private helper link.")
    origin, token = (part.decode("ascii") for part in link.groups())
    async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                  open_timeout=3, close_timeout=1) as ws:
        await ws.send(json.dumps(dict(type="auth", token=token)))
        ready = await event(ws)
        require(ready["type"] == "ready" and ready["live"] is False and ready["remote"] is True
                and ready["agent"] is True and ready["voice"] is True and ready["local_asr"] is False
                and ready["server_tasks"] is False and ready["model"] == model,
                "Expected private speech and planner in preview.")
        await enable_mic(ws)  # disables TTS first
        await measure(ws, sample, result)


async def run(args, result):
    from continuous_voice import local_env
    from remote_action import FRAME

    sample = fixture(args.clip, args.sha256, FRAME)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    with tempfile.TemporaryDirectory() as home:
        env = local_env(home, remote=True)
        app = await asyncio.create_subprocess_exec(
            str(args.binary.resolve(strict=True)), "--launcher", env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            await asyncio.wait_for(session(app, env["RT_REMOTE_MODEL"], sample, result), 25)
        finally:
            app.stdin.close()
            try:
                await asyncio.wait_for(app.wait(), 4)
            except asyncio.TimeoutError:
                app.kill()
                await asyncio.wait_for(app.wait(), 2)
                raise Check("Helper did not exit on launcher EOF.") from None
        require(app.returncode == 0, "Preview helper exited abnormally.")


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write-clip", type=Path)
    mode.add_argument("--clip", type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--binary", type=Path)
    args = cli.parse_args()
    if args.clip and not (args.sha256 and args.binary):
        cli.error("--clip requires --sha256 and --binary")
    if args.write_clip and (args.sha256 or args.binary):
        cli.error("--write-clip is generation only")
    result = dict(label=LABEL, first_partial_ms=None, final_ms=None, final_match=None,
                  approval_ms=None, final_to_approval_ms=None, approvals=0, completed=0, model_starts=0)
    try:
        if args.write_clip:
            result = write_clip(args.write_clip)
        else:
            asyncio.run(run(args, result))
            result["status"] = "passed"
    except Check as exc:
        result.update(status="failed", reason=str(exc))
    except asyncio.TimeoutError:
        result.update(status="failed", reason="Preview timed out.")
    except Exception:
        result.update(status="failed", reason="Check the fixture, preview helper and private tunnel.")
    print(json.dumps(result, separators=(",", ":")))
    raise SystemExit(int(result["status"] == "failed"))
