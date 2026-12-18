"""No model, subprocess or host required."""
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
import unittest

import asr_first_tokens as probe
from continuous_voice import Check, FRAME


def sample(kind="negative", lead=300):
    pcm = bytes(30 * FRAME)
    digest = sha256(pcm).hexdigest()
    case = dict(voice="synthetic", case="s" if kind == "stop" else "n", kind=kind, lead_ms=lead,
                pcm_sha256=digest, raw=pcm + b"\x01" * FRAME,
                reference="Never mind." if kind == "stop" else "Never move this.")
    rows = [dict(arm=arm, text="Never mind.", us=10000, stop=True, preview=[], executed=False)
            for arm in probe.ARMS]
    old = dict(**case, eligible_ms=600 - lead, snapshot_sha256=digest,
               variants={"136": dict(stop=True, preview=[], executed=False)})
    return case, dict(bounds=[0, 30], rows=rows), SimpleNamespace(reference={probe.alignment.key(case): old})


class TimestampTests(unittest.TestCase):
    def test_decoder_has_only_a_flag_change_and_keeps_the_immediate_engine(self):
        native, runner = probe.sources()
        shipped = (probe.finals.ROOT / "crates/local-asr/src/native.rs").read_text()
        self.assertEqual(native.count(probe.SWITCH), 1)
        self.assertEqual(native.replace(probe.SWITCH, ""), shipped)
        self.assertIn("assert!(steps == 0 && args.next().is_none())", runner)
        self.assertIn("let arms = [0usize, 1]", runner)
        self.assertIn("ARM.store(arm, Relaxed)", runner)
        self.assertIn('"arm":(["shipped", "no_timestamps"][arm])', runner)
        self.assertIn("if segment.due(false)", runner)
        self.assertIn("Effect::Interrupted", runner)

    def test_snapshot_deadline_and_reference_are_pinned(self):
        case, packet, args = sample()
        row = probe.describe(case, packet, args)
        self.assertEqual(row["snapshot_sha256"], case["pcm_sha256"])
        self.assertFalse(row["archived_policy_drift"])
        for bounds in (None, [0, 29], [0, 31], [1, 31]):
            with self.subTest(bounds=bounds), self.assertRaises(Check):
                probe.describe(case, dict(packet, bounds=bounds), args)
        for field, value in (("pcm_sha256", "bad"), ("reference", "Stop.")):
            with self.subTest(field=field), self.assertRaises(Check):
                probe.describe(dict(case, **{field: value}), packet, args)

    def test_missing_duplicate_or_stale_measurements_are_rejected(self):
        case, packet, args = sample()
        for field, value in (("arm", "shipped"), ("arm", "beam3"), ("extra_ms", 0),
                             ("us", 0), ("executed", 1), ("preview", None), ("stop", "false")):
            changed = deepcopy(packet)
            changed["rows"][1][field] = value
            with self.subTest(field=field), self.assertRaises(Check):
                probe.describe(case, changed, args)
        packet["rows"].pop()
        with self.assertRaises(Check):
            probe.describe(case, packet, args)

    def test_silence_short_or_wrong_prefix_and_actions_never_count_as_recovery(self):
        for text, actions, executed, recovered in [
            ("", [], False, []), ("Never", [], False, []), ("Never mix", [], False, []),
            ("Never move", ["proposal"], False, []), ("Never move", [], True, []),
            ("Never move", [], False, ["n@300"]),
        ]:
            case, packet, args = sample()
            packet["rows"][1].update(text=text, stop=False, preview=actions, executed=executed)
            packet["rows"].reverse()
            report = probe.summary("synthetic", [probe.describe(case, packet, args)])
            self.assertEqual(report["resolved"], recovered)
            self.assertEqual(bool(report["changed_previews"]), bool(actions))
            self.assertEqual(bool(report["executions"]), executed)

    def test_new_stop_hit_cannot_hide_lost_stop_or_inflate_matched_latency(self):
        lost, gained, kept = [probe.describe(*sample("stop", lead)) for lead in (295, 300, 305)]
        lost["variants"]["no_timestamps"].update(stop=False, decode_ms=1)
        gained["variants"]["shipped"].update(stop=False)
        kept["variants"]["no_timestamps"].update(decode_ms=17)
        case, packet, args = sample()
        packet["rows"][0].update(stop=False, text="Never move")
        report = probe.summary("synthetic", [lost, gained, kept, probe.describe(case, packet, args)])
        self.assertEqual([t["genuine_hits"] for t in report["totals"].values()], [2, 2])
        self.assertEqual(report["lost_stops"], ["s@295"])
        self.assertEqual(report["matched_stop_delta_ms"]["n"], 1)
        self.assertEqual(report["matched_stop_delta_ms"]["median"], 7)
        self.assertEqual(report["new_false_stops"], ["n@300"])
        self.assertEqual(report["archived_policy_drift"], ["n@300"])
        self.assertEqual(report["lost_prefixes"], ["n@300"])


if __name__ == "__main__":
    unittest.main()
