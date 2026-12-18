"""Deterministic timing checks for the continuous speech harness. No models or sockets."""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import continuous_voice as voice


def event(probe, at, **data):
    with patch.object(voice, "monotonic", return_value=at):
        probe.update(json.dumps(data))


def ordinary(number=1):
    return voice.Turn(number, "two", 4, started=1, onset=1.04, fixture_end=2.625,
                      final=2, token=2.2, pcm=2.5, finished=2.4, size=9600,
                      answer="4", starts=[1.8], speculative=1, memory=(140, 200))


class ContinuousVoiceTests(unittest.TestCase):
    def test_managed_is_explicit_and_excludes_credentials_and_other_routes(self):
        path = str(Path(__file__).resolve())
        files = dict(RT_WHISPER_MODEL=path, RT_PIPER_PYTHON=sys.executable,
                     RT_PIPER_MODEL=path, RT_LLAMA_SERVER=sys.executable, RT_GGUF_MODEL=path)
        env = dict(files, OPENAI_API_KEY="secret", RT_CHAT_API_KEY="secret",
                   RT_WORKER_API_KEY="secret", HTTP_PROXY="private", RT_CHAT_MODEL="unused")
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaisesRegex(voice.Check, "RT_CHAT_BASE_URL"):
                voice.local_env(".")
            self.assertEqual(voice.local_env(".", managed=True), dict(files, HOME=".", RT_STATE_DIR="tasks"))
            for key in ("RT_LLAMA_SERVER", "RT_GGUF_MODEL"):
                with patch.dict(os.environ, {key: "relative"}), self.assertRaisesRegex(voice.Check, key):
                    voice.local_env(".", managed=True)
            for key in ("RT_CHAT_BASE_URL", "RT_WORKER_BASE_URL"):
                with patch.dict(os.environ, {key: "http://127.0.0.1:8087/v1"}):
                    with self.assertRaisesRegex(voice.Check, key):
                        voice.local_env(".", workers=False, managed=True)
            os.environ["RT_CHAT_BASE_URL"] = "http://127.0.0.1:8087/v1"
            external = voice.local_env(".", workers=False)
            self.assertNotIn("RT_LLAMA_SERVER", external)
            self.assertNotIn("RT_GGUF_MODEL", external)

    def test_managed_waits_for_both_models_and_rejects_later_degradation(self):
        events = [dict(type="tasks", items=[]),
                  dict(type="inference", foreground="loading", background="ready"),
                  dict(type="inference", foreground="warming", background="ready"),
                  dict(type="inference", foreground="ready", background="ready")]
        ws = SimpleNamespace(recv=AsyncMock(side_effect=[json.dumps(e) for e in events]))
        probe = voice.Probe(ws, 0, managed=True, workers=False)
        with patch.object(voice, "monotonic", side_effect=[2, 2.1, 2.2, 2.5, 3.0]):
            asyncio.run(probe.wait_models(1))
        self.assertEqual(probe.startup, dict(launch_to_panel=1000, launch_to_foreground=2000,
                                             launch_to_background=1200, launch_to_both=2000,
                                             panel_to_both=1000, observed_warming=500))
        event(probe, 4, type="inference", foreground="ready", background="ready")
        for role in ("foreground", "background"):
            for phase in ("loading", "warming", "restarting", "failed"):
                states = dict(foreground="ready", background="ready")
                states[role] = phase
                with self.assertRaisesRegex(voice.Check, role):
                    event(probe, 5, type="inference", **states)

    def test_managed_startup_never_bypasses_errors_or_missing_status(self):
        for update in (dict(type="inference", foreground="failed", background="loading"),
                       dict(type="inference", foreground="ready"),
                       dict(type="tasks", items=[dict(id=1, status="running")]),
                       dict(type="error", message="model failed")):
            ws = SimpleNamespace(recv=AsyncMock(return_value=json.dumps(update)))
            probe = voice.Probe(ws, 0, managed=True, workers=False)
            with self.assertRaises(voice.Check):
                asyncio.run(probe.wait_models(1))
            self.assertIsNone(probe.startup)

    def test_managed_proc_tree_separates_piper_monitors_and_servers(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(voice.os, "sysconf", return_value=4096):
            proc = Path(folder)

            def process(pid, mib, children="", argv=()):
                root = proc / str(pid)
                task = root / "task" / str(pid)
                task.mkdir(parents=True)
                (task / "children").write_text(children)
                (root / "statm").write_text(f"0 {mib * 256} 0")
                (root / "cmdline").write_bytes(b"\0".join(argv) + b"\0")

            process(1, 140, "2 3")
            thread = proc / "1/task/8"
            thread.mkdir()
            (thread / "children").write_text("4")
            process(2, 200, argv=(b"python", b"-I", b"-u", b"-c", b"RTPIPER1"))
            process(3, 4, "5", (b"app", b"--local-model-child", b"fg"))
            process(4, 6, "6", (b"app", b"--local-model-child", b"bg"))
            process(5, 1100)
            process(6, 900)
            turn = ordinary()
            turn.memory = voice.rss(1, managed=True, proc=proc)
            self.assertEqual(turn.memory, (140, 200, 1100, 900, 10))
            first = turn.row(3, voice.WorkerClock())
            turn.memory = (141, 201, 1400, 1100, 11)
            last = turn.row(3, voice.WorkerClock())
            summary = voice.memory_summary([first] * 8 + [last] * 4)
            self.assertEqual(summary["growth"], 2)
            self.assertEqual(summary["managed"]["foreground"]["growth"], 300)
            self.assertEqual(summary["managed"]["background"]["growth"], 200)
            self.assertEqual(summary["managed"]["monitors"]["growth"], 1)
            (proc / "4/task/4/children").write_text("")
            with self.assertRaisesRegex(voice.Check, "one server"):
                voice.rss(1, managed=True, proc=proc)
            (proc / "1/task/1/children").write_text("2")
            (thread / "children").write_text("")
            self.assertEqual(voice.rss(1, proc=proc), (140, 200))

    def test_job_submitted_between_turns_does_not_leak_into_previous_turn(self):
        probe = voice.Probe(None, 0)
        probe.active = ordinary()
        probe.pending = voice.Turn(2, "follow", 5, started=2.75)
        event(probe, 2.7, type="tasks", items=[dict(id=1, status="running")])
        with patch.object(voice, "report"):
            event(probe, 2.8, type="clear_audio")
        self.assertFalse(probe.rows[0]["worker_overlap"])
        event(probe, 3, type="tasks", items=[dict(id=1, status="done", output="ok")])
        self.assertEqual(probe.worker_clock.overlap_ms(probe.active.started, 3.5), 250)

    def test_overlaps_count_union_and_clip_each_stage_independently(self):
        clock = voice.WorkerClock()
        for start, end in [(0.8, 1.25), (1.8, 2.125), (2.375, 2.75)]:
            clock.update(start, True)
            clock.update(start + .05, True)  # another worker, still continuously busy
            clock.update(end, False)
        row = ordinary().row(3, clock)
        self.assertEqual(row["worker_overlap_ms"],
                         dict(fixture=825, final_to_token=125, final_to_pcm=250, token_to_pcm=125))
        turn = ordinary()
        turn.interrupt, turn.pcm = "token", 0
        self.assertIsNone(turn.row(3, clock)["worker_overlap_ms"]["final_to_pcm"])
        turn.pcm = 2.7  # arrived after the fixture while the next input was starting
        self.assertIsNone(turn.row(3, clock)["worker_overlap_ms"]["token_to_pcm"])

    def test_planner_order_distinguishes_reuse_from_committed_retry(self):
        for reuse in (True, False):
            probe = voice.Probe(None, 0)
            turn = ordinary()
            probe.active = turn
            turn.starts = []
            turn.speculative = 0
            turn.token = turn.final = 0
            event(probe, 1.4, type="metric", label="Model start")
            if reuse:
                event(probe, 1.8, type="metric", label="Model start")
            event(probe, 2, type="transcript", text="What is two plus two?", final=True)
            if not reuse:
                event(probe, 2, type="metric", label="Model start")
            event(probe, 2.2, type="metric", label="First token")
            row = turn.row(3, probe.worker_clock)
            self.assertEqual(row["planner_starts_ms"], [400, 800 if reuse else 1000])
            self.assertEqual(row["planner_attempts"], 2)
            self.assertEqual(row["speculative_attempts"], 2 if reuse else 1)
            self.assertEqual(row["plan_reused"], reuse)
            self.assertEqual(row["reuse_lead_ms"], 200 if reuse else None)
            self.assertEqual(row["last_start_to_token_ms"], 400 if reuse else 200)
            self.assertEqual(row["token_to_pcm_ms"], 300)
            with self.assertRaises(voice.Check):
                event(probe, 2.3, type="metric", label="Model start")

    def test_rss_growth_is_sampled_per_process_and_combined(self):
        rows = [dict(rss_mib=dict(app=a, piper=p)) for a, p in
                [(10, 10)] * 4 + [(100, 200)] * 4 + [(95, 225)] * 4]
        memory = voice.memory_summary(rows)
        self.assertEqual(memory["growth"], 20)
        self.assertEqual(memory["app"]["growth"], -5)
        self.assertEqual(memory["piper"]["growth"], 25)
        self.assertEqual(memory["peak"], 320)

    def test_control_requires_no_worker_url_and_rejects_background_work(self):
        path = str(Path(__file__).resolve())
        env = dict(RT_WHISPER_MODEL=path, RT_PIPER_PYTHON=path, RT_PIPER_MODEL=path,
                   RT_CHAT_BASE_URL="http://127.0.0.1:8087/v1")
        with patch.dict(os.environ, env, clear=True):
            self.assertNotIn("RT_WORKER_BASE_URL", voice.local_env(".", workers=False))
            with self.assertRaises(voice.Check):
                voice.local_env(".")
        probe = voice.Probe(None, 0, workers=False)
        with self.assertRaises(voice.Check):
            event(probe, 1, type="tasks", items=[dict(id=1, status="running")])

    def test_worker_assertion_stays_enabled_in_normal_mode(self):
        probe = voice.Probe(None, 0)
        probe.rows = [ordinary(i).row(3, probe.worker_clock) for i in range(1, 21)]
        with patch.object(voice, "report"):
            with self.assertRaisesRegex(voice.Check, "no concurrent worker"):
                voice.summarize(probe, 20, 1)
            probe.workers = False
            voice.summarize(probe, 20, 1)
            probe.rows[0]["hit"] = False
            with self.assertRaisesRegex(voice.Check, "arithmetic"):
                voice.summarize(probe, 20, 1)


if __name__ == "__main__":
    unittest.main()
