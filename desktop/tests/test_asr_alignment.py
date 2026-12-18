"""Synthetic boundary and scorer checks. No decoder or device required."""
from copy import deepcopy
from hashlib import sha256
import struct
from types import SimpleNamespace
import unittest

import asr_alignment as align
from continuous_voice import Check


def clip(frame=8, peak=49):
    pcm = bytearray(30 * align.FRAME)
    struct.pack_into("<h", pcm, frame * align.FRAME, peak)
    return bytes(pcm)


def sample(negative=True, frame=8):
    pcm = clip(frame)
    digest = sha256(pcm).hexdigest()
    case = dict(voice="synthetic", kind="negative" if negative else "stop",
                case="n" if negative else "s", lead_ms=300, pcm_sha256=digest,
                reference="Never move this." if negative else "Never mind.", raw=pcm + clip(0))
    rows = [dict(shift=s, actual=align.effective(pcm, s), text="Never mind.", stop=True, preview=[], executed=False,
                 us=10000) for s in align.SHIFTS]
    old = dict(**case, snapshot_sha256=digest, eligible_ms=300)
    return case, dict(bounds=[0, 30], rows=rows), SimpleNamespace(reference={align.key(case): old})


class AlignmentTests(unittest.TestCase):
    def test_silence_guard_keeps_four_complete_frames(self):
        for shift in range(1, 5):
            for peak in (-49, 49, -32768):
                self.assertEqual(align.effective(clip(shift + 4, peak), -shift), -shift)
                self.assertEqual(align.effective(clip(shift + 3, peak), -shift), 0)
            self.assertEqual(align.effective(clip(10, 48), -shift), 0)
            self.assertEqual(align.effective(bytes(30 * align.FRAME), -shift), 0)
            self.assertEqual(align.effective(clip(0), shift), shift)

    def test_only_decoder_input_changes_after_parameter_selection(self):
        native, runner = align.sources()
        shipped = (align.finals.ROOT / "crates/local-asr/src/native.rs").read_text()
        self.assertEqual(native.replace("crate::aligned(mono).as_ref()", "mono"), shipped)
        self.assertLess(native.index("params.set_max_tokens("), native.index("crate::aligned(mono)"))
        self.assertIn("if segment.due(false)", runner)
        self.assertIn("Effect::Interrupted", runner)

    def test_later_speech_cannot_shift_a_captured_boundary(self):
        case, packet, args = sample()
        report = align.describe(case, packet, args)
        self.assertEqual(report["snapshot_sha256"], case["pcm_sha256"])
        self.assertEqual(report["eligible_ms"], 300)
        self.assertEqual(len(report["variants"]), 9)
        for changed in ([0, 29], [0, 31], [1, 31]):
            with self.assertRaises(Check):
                align.describe(case, dict(packet, bounds=changed), args)
        with self.assertRaises(Check):
            align.describe(dict(case, pcm_sha256="0" * 64), packet, args)

    def test_reject_stale_or_unsafe_probe_results(self):
        case, packet, args = sample()
        for field, value in (("actual", -2), ("shift", 1), ("shift", -5),
                             ("stop", 1), ("us", 0), ("executed", None)):
            changed = deepcopy(packet)
            changed["rows"][0][field] = value
            with self.subTest(field=field), self.assertRaises(Check):
                align.describe(case, changed, args)
        packet["rows"].pop()
        with self.assertRaises(Check):
            align.describe(case, packet, args)

    def test_blank_truncated_or_noop_output_cannot_claim_recovery(self):
        for text, actual, resolved in [
            ("", -1, []), ("Never", -1, []), ("Never mix", -1, []),
            ("Never move", -1, ["n@300"]), ("Never move", 0, []),
        ]:
            case, packet, args = sample(frame=8 if actual else 0)
            packet["rows"][1].update(text=text, stop=False)
            row = align.describe(case, packet, args)
            result = align.summary("synthetic", [row], -20)
            self.assertEqual(result["resolved"], resolved)
            self.assertEqual(result["unchanged_input_drift"], [] if actual else ["n@300"])

    def test_true_stop_losses_false_stops_and_actions_are_independent(self):
        n, s = (align.describe(*sample(negative)) for negative in (True, False))
        n["variants"][0].update(stop=False, prefix_words=2)
        n["variants"][40].update(preview=["proposal"], executed=True)
        s["variants"][40].update(stop=False, decode_ms=14)
        result = align.summary("synthetic", [n, s], 40)
        self.assertEqual(result["lost_stops"], ["s@300"])
        self.assertEqual(result["new_false_stops"], ["n@300"])
        self.assertEqual(result["changed_previews"], ["n@300"])
        self.assertEqual(result["executions"], ["n@300"])
        self.assertEqual(result["lost_prefixes"], ["n@300"])
        self.assertEqual(result["stop_decode_ms"]["p95"], 14)
        self.assertEqual(result["delta_ms"]["median"], 2)


if __name__ == "__main__":
    unittest.main()
