"""No real desktop, processes, credentials or network in these contract tests."""
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import AsyncMock, Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_calculator_panel as live
from test_mac_voice_preview import reader, success, METRICS, RESULT

BASE = ["app.zip", "--sha256", "a" * 64]
MOVE = ["--move-calculator", "b" * 24, "--clip", "fixture.pcm"]
STEPS = b"VERIFIED open\nVERIFIED place\nVERIFIED followup\n"


def report(**changes):
    return success(**changes).replace(b"VOICE_PREVIEW ", b"PANEL_RESULT ")


def process(lines, status=0):
    return SimpleNamespace(stdout=reader(lines), wait=AsyncMock(return_value=status))


class PanelChecks(unittest.IsolatedAsyncioTestCase):
    def test_requires_explicit_live_and_pinned_input(self):
        self.assertTrue(live.arguments(BASE + ["--probe"]).probe)
        self.assertEqual(live.arguments(BASE + MOVE).move_calculator, "b" * 24)
        self.assertEqual(live.arguments(BASE + MOVE + ["--silence-ms", "40"]).silence_ms, 40)
        for extra in [[], MOVE[:2], MOVE + ["--probe"], ["--probe", "--clip", "abc"],
                      ["--move", "b" * 24, "--clip", "test"], ["--preview", "a" * 24],
                      ["--move-calculator", "https://example.invalid", "--clip", "fixture"],
                      MOVE + ["--silence-ms", "81"], ["--probe", "--silence-ms", "20"]]:
            with self.assertRaises(live.Check):
                live.arguments(BASE + extra)

    def test_live_filter_never_masks_unexpected_traffic(self):
        relay = SimpleNamespace(metrics=dict(METRICS, withheld=1), failed=asyncio.Event())
        live.voice.check_relay(relay, filtered=True)
        with self.assertRaises(live.Check):
            live.voice.check_relay(relay)
        for changes in [dict(withheld=17), dict(rejected=1), dict(asr_commits=2), dict(tts_bytes=0),
                        dict(chat_requests=2), dict(asr_finals=0), dict(asr_partials=1)]:
            relay.metrics = dict(METRICS, **changes)
            with self.assertRaises(live.Check):
                live.voice.check_relay(relay, filtered=True)

    async def test_readback_at_each_ui_receipt(self):
        observer, row = AsyncMock(), {}
        observer.check.return_value = {"top_right": True}
        await live.receipts(process(STEPS + report()), observer, row)
        self.assertEqual(observer.readback.await_args_list, [call(s) for s in ("open", "place", "followup")])
        self.assertEqual({k: row[k] for k in RESULT}, RESULT)

    async def test_late_still_fails_with_metrics_preserved(self):
        for suffix in [b"PANEL_ERROR late\n", b""]:
            row = {}
            with self.assertRaises(live.Check):
                await live.receipts(process(STEPS + report(place_ms=4713) + suffix,
                                            int(bool(suffix))), AsyncMock(), row)
            self.assertEqual(row["place_ms"], 4713)

    async def test_transient_identity_failure_still_fails_after_verified_receipts(self):
        observer, row = AsyncMock(), {}
        observer.check.side_effect = live.Check("identity changed")
        with self.assertRaisesRegex(live.Check, "identity"):
            await live.receipts(process(STEPS + report()), observer, row)
        self.assertEqual(observer.readback.await_count, 3)
        self.assertEqual(row["stage"], "final_readback")

    async def test_refuses_disagreement_reordering_and_undisclosed_fields(self):
        for lines in [STEPS + report() + b"secret\n", b"PANEL_ERROR secret\n", STEPS + report(secret=True),
                      STEPS + report(clean=False), STEPS + report(open_ms=7777), STEPS[14:] + report(),
                      STEPS + report()]:
            observer, row = AsyncMock(), {}
            observer.check.return_value = {"top_right": False}
            with self.assertRaises(live.Check) as raised:
                await live.receipts(process(lines), observer, row)
            self.assertNotIn("secret", str(raised.exception) + str(row))

    async def test_foreign_link_cannot_receive_clip(self):
        with patch.object(asyncio, "create_subprocess_exec", new_callable=AsyncMock) as spawn:
            for link in [b"http://other:123/#token=", b"http://127.0.0.1:99999/#token="]:
                with self.assertRaises(live.Check):
                    await live.panel(process(link + b"a" * 40 + b"\n"), Path("/"), {}, b"", {}, AsyncMock())
            spawn.assert_not_awaited()

    async def test_restoration_even_when_ui_fails(self):
        @asynccontextmanager
        async def child(*_):
            yield Mock()

        args = live.arguments(BASE + MOVE)
        observer, row = AsyncMock(), dict(initially_left=False)
        run = AsyncMock(side_effect=live.Check("Panel failure at stop"))
        with patch.object(live.host, "child", child), patch.object(live.host, "Observer", return_value=observer):
            with self.assertRaisesRegex(live.Check, "stop"):
                await live.host.exercise(args, None, {}, Path("/"), b"", row, (), live_session=run)
        observer.restore.assert_awaited_once_with()
        self.assertTrue(row["restoration_started"])


if __name__ == "__main__":
    unittest.main()
