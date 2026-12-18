"""Exercise the real --launcher preview helper against disposable private speech sockets.

From desktop/ run python3 tests/speech_recovery.py [path/to/realtime-desktop].
"""
import asyncio
from collections import Counter
from pathlib import Path
import sys
import tempfile

from remote import Gateway, OBJECTIVE, Panel, QUIET, TONE, run


STALE = bytes(b ^ 255 for b in TONE)
PREVIEW = "Preview only. No desktop changes."


class HeldDraft(Gateway):
    """Keep a real worker request outstanding across the idle speech interruption."""

    def __init__(self):
        super().__init__()
        self.drafting = asyncio.Event()
        self.release = asyncio.Event()

    async def chat(self, writer, body):
        assert not body["stream"], "Unexpected planner request from stale speech"
        if len(body["messages"]) == 2:
            self.drafting.set()
            await asyncio.wait_for(self.release.wait(), 5)
        await super().chat(writer, body)


class Controller(Panel):
    def __init__(self, ui):
        super().__init__(ui.ws, ui.gateway)
        self.ids = set()
        self.serial = 0
        self.blocked = False

    async def receive(self):
        event = await super().receive()
        if self.blocked:
            assert event.get("state") != "hearing", "Old utterance restarted before fresh silence"
            assert event["type"] != "preview" or not event["actions"]
        assert event.get("label") != "Model start"
        return event

    async def barrier(self):
        # Receipt from the controller, ordered after all previous input.
        self.serial += 1
        await self.send(type="heartbeat", id=self.serial)
        await self.expect("heartbeat", id=self.serial)

    async def frames(self, frame, count):
        for _ in range(count):
            await self.ws.send(frame)

    async def lost(self):
        await self.expect("speech_link", state="reconnecting")
        self.blocked = True

    async def replacement(self, old):
        await self.lost()
        await self.frames(STALE, 6)
        peer = await self.gateway.recognizer()
        await self.expect("speech_link", state="waiting")
        await asyncio.wait_for(old.closed.wait(), 2)
        return peer

    async def resume(self, peer):
        # Neither the old audio nor two short pauses separated by speech
        # constitute the required 600 ms of continuous new quiet.
        for _ in range(2):
            await self.frames(STALE, 6)
            await self.frames(QUIET, 29)
        await self.barrier()
        await asyncio.wait_for(peer.ping.wait(), 3)
        assert peer.inbox.empty() and not peer.audio.is_set()
        await self.frames(QUIET, 52)
        await self.expect("speech_link", state="ready")
        self.blocked = False
        await self.barrier()
        assert peer.inbox.empty() and not peer.audio.is_set()

    async def action(self, app, early):
        target = {"kind": "open_app", "app": app}
        first = await self.expect("action", status="running", early=early, action=target)
        ident = first["id"]
        assert ident not in self.ids
        self.ids.add(ident)
        await self.expect("action", status="done", early=early, action=target,
                          id=ident, detail=PREVIEW)

    async def fresh(self, peer):
        # Each new socket restarts its segment numbering, even if a commit
        # on the previous socket never received a response.
        await self.onset(peer)
        samples = await self.commit(peer)
        packets = [samples[i:i+960] for i in range(0, len(samples), 960)]
        assert packets.count(TONE) == 6 and set(packets) == {TONE, QUIET}
        await peer.transcript("Open calculator", True)
        await self.expect("transcript", text="Open calculator", final=True)
        await self.action("calculator", early=False)
        await self.expect("reply", text=PREVIEW, final=True)
        await self.barrier()

    async def stays_off(self, attempts):
        # Cover even the longest one-second retry interval. A terminal
        # authorization failure could count a request without a WS upgrade.
        self.blocked = True
        await self.frames(STALE, 8)
        await self.barrier()
        try:
            await asyncio.wait_for(self.gateway.asr.get(), 1.2)
        except asyncio.TimeoutError:
            pass
        else:
            raise AssertionError("A new ASR session started without an explicit mic grant")
        await self.barrier()
        assert self.gateway.asr_attempts == attempts
        self.blocked = False


async def idle_loss(ui, gateway):
    old = await ui.start()
    await ui.send(type="task", op="submit", objective=OBJECTIVE)
    await asyncio.wait_for(gateway.drafting.wait(), 3)
    old.writer.close()
    peer = await ui.replacement(old)
    gateway.release.set()
    while True:
        item, = (await ui.expect("tasks"))["items"]
        assert item["objective"] == OBJECTIVE
        if item["status"] == "done":
            assert item["output"] == "Reviewed result"
            break
        assert item["status"] in ("queued", "running")
    await ui.resume(peer)
    await ui.fresh(peer)
    return peer


async def pending_loss(ui, old):
    # Stop answering pings while keeping TCP open. The first clause already
    # executed. Neither it nor the unconfirmed second clause may be replayed.
    await ui.onset(old)
    for text in ("Open notes", "Open notes and open files"):
        await old.transcript(text, segment=2)
        await ui.expect("transcript", text=text, final=False)
    await ui.action("notes", early=True)
    await ui.commit(old, segment=2)
    old.ping.clear()
    old.blackhole = True
    await asyncio.wait_for(old.ping.wait(), 3)
    assert not old.closed.is_set()
    peer = await ui.replacement(old)
    try:
        await old.transcript("Open notes and open files", True, segment=2)
    except ConnectionError:
        pass  # An old final may already be impossible to deliver.
    await ui.resume(peer)
    await ui.fresh(peer)
    return peer


async def exercise(panel, gateway):
    ui = Controller(panel)
    await ui.send(type="tts", enabled=False)
    peer = await idle_loss(ui, gateway)
    peer = await pending_loss(ui, peer)

    # Abrupt loss before the endpoint, with a live but unsettled partial.
    await ui.onset(peer)
    await peer.transcript("Open terminal", segment=2)
    await ui.expect("transcript", text="Open terminal", final=False)
    peer.writer.transport.abort()
    peer = await ui.replacement(peer)
    await ui.resume(peer)
    await ui.fresh(peer)

    # Stop during backoff must cancel the retry and revoke the mic.
    assert gateway.asr_attempts == 4
    peer.writer.close()
    await ui.lost()
    await ui.stop(peer)
    await ui.stays_off(4)

    # A protocol violation and a denied reconnect are terminal. Only the
    # explicit user start below can create another recognition session.
    peer = await ui.start()
    await ui.onset(peer)
    await peer.transcript("Open terminal", segment=2)
    await ui.expect("mic", enabled=False)
    await ui.expect("error", message="Mismatched remote speech segment.")
    await asyncio.wait_for(peer.closed.wait(), 2)
    await ui.stays_off(5)
    peer = await ui.start()
    gateway.deny_asr = True
    peer.writer.close()
    await ui.lost()
    await ui.expect("mic", enabled=False)
    await ui.expect("error", message="Private speech authorization failed. Check the gateway token.")
    await ui.stays_off(7)
    assert len(ui.ids) == 4 and gateway.calls == Counter(draft=1, review=1)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        sys.exit("Enable assertions and supply at most one helper path.")
    binary = Path(sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop")
    with tempfile.TemporaryDirectory() as temp:
        async def main():
            await run(binary.resolve(), Path(temp), exercise, HeldDraft())
        asyncio.run(asyncio.wait_for(main(), 35))
    print("Private speech recovery passed idle, stalled and busy links, quiet gating, Stop and denial")
