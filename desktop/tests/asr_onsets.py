"""Offline first-hypothesis test. Run on a prepared Prime host from desktop/.

python3 tests/asr_onsets.py --cpu --model /models/ggml-small.en.bin --voice piper
python3 tests/asr_onsets.py --cuda --build-only /tmp/rt-asr-onsets
python3 tests/asr_onsets.py --cuda --probe /tmp/rt-asr-onsets \
    --model /models/ggml-small.en.bin --voice piper espeak --pads 136 192 256 384 1500

Only synthetic PCM reaches the probe. Every setting uses the exact same VAD
snapshot and the unmodified Stop policy. Follow with paced remote_stop.py and
corrected_voice.py before considering a change. A first-partial miss does not
measure a later partial, final, end-to-end latency or eventual action.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import asr_finals as finals


def build(path, cuda):
    src = finals.ROOT / "crates/local-asr/src"
    native = (src / "native.rs").read_text()
    anchor = "let initial = margin(mono.len(), done, self.cuda);"
    if native.count(anchor) != 1 or "set_initial_prompt" in native:
        raise RuntimeError("Review the onset probe against the changed production decoder")
    # Preserve the actual decoder verbatim on the baseline and every retry.
    native = native.replace(anchor, anchor + """
        let pad = crate::PAD.load(crate::Relaxed);
        let initial = if done || pad == 136 { initial } else { pad };
    """)
    runner = (src / "lib.rs").read_text() + "\n" + Path(__file__).with_suffix(".rs").read_text()
    finals.link(path, cuda, native, runner)


def fixtures(voice, jitter):
    from continuous_voice import FRAME, SILENCE, audio, require
    import corrected_voice as corrected
    import heldout_voice as held
    from remote_stop import CLIPS

    extra = [held.Case("stop", phrase) for phrase, _ in CLIPS] + [
        held.Case("negative", "Never make a copy of this."),
        held.Case("negative", "Never mix those colors."),
        held.Case("negative", "Never move the calculator."),
        held.Case("negative", "I never mind waiting."),
        held.Case("command", "Open notes.", actions=("open_app.notes",)),
        held.Case("command", "Focus the browser.", actions=("focus_app.browser",)),
    ]
    # Piper is seeded once. Preserve *all* original fragments in order before
    # adding the controls, even though only a few are sent for inference.
    with patch.object(held, "CASES", corrected.CASES + tuple(extra)):
        synth = held.piper_audio() if voice == "piper" else audio
    trials = [(f"t{i}", corrected.CASES[i - 1]) for i in (11, 6, 7, 12)]
    trials += [(f"control{i}", case) for i, case in enumerate(extra)]
    for key, case in trials:
        # Keep the eSpeak Stop recordings identical to remote_stop.py.
        if voice == "espeak" and case.kind == "stop":
            frames = audio(case.text)
        else:
            frames, _ = held.synthesize(case, synth)
        pcm = b"".join(frames)
        digest = sha256(pcm).hexdigest()
        if voice == "piper" and key == "t11":
            require(digest == "d55d196658e9debecd55a6e084e7234b930404b942ff8621879266914c5f68a2",
                    "Piper t11 digest differs from correction-cpu-piper.jsonl")
        pinned = digest == dict(CLIPS)[case.text] if voice == "espeak" and case.kind == "stop" else None
        leads = [300]
        if key == "t11" or case.kind == "stop":
            leads.append(0)
            if jitter:
                # ±10 ms would have identical phase in 20 ms frames.
                leads.extend([295, 305])
        for lead in leads:
            raw = bytes(lead * 48) + pcm + SILENCE * 40
            yield dict(voice=voice, case=key, kind=case.kind, lead_ms=lead,
                       reference=case.text.replace("|", " "), pcm_sha256=digest, pinned=pinned,
                       raw=raw + bytes(-len(raw) % FRAME))


def describe(case, result, args):
    from continuous_voice import FRAME, require
    from score_voice import words

    raw = case.pop("raw")
    bounds = result["bounds"]
    variants = {}
    if bounds is None:
        require(not result["rows"], "unexpected decode on an ineligible segment")
        return dict(**case, eligible_ms=None, variants=variants)
    first, end = bounds
    require(0 <= first < end <= len(raw) // FRAME and end - first == 30,
            "unexpected first snapshot duration")
    reference = words(case["reference"])
    for trial in result["rows"]:
        pad = trial["pad"]
        require(pad not in variants, "duplicate onset arm")
        heard = words(trial["text"])
        variants[pad] = dict(text=trial["text"], ms=trial["us"] / 1000,
                             prefix=bool(heard) and heard == reference[:len(heard)],
                             stop=trial["stop"], preview=trial["preview"], executed=trial["executed"])
    require(set(variants) == set(args.pads), "missing decoder comparison")
    return dict(**case, eligible_ms=end * 20 - case["lead_ms"],
                snapshot_sha256=sha256(raw[first * FRAME:end * FRAME]).hexdigest(), variants=variants)


def summarize(voice, rows, pads):
    from asr_sweep import timing
    from continuous_voice import report

    eligible = [r for r in rows if r["variants"]]
    for pad in pads:
        pairs = [(r["kind"], r["variants"][136], r["variants"][pad]) for r in eligible]
        stops = [(b, a) for k, b, a in pairs if k == "stop"]
        report(summary=True, voice=voice, pad=pad, cases=len(rows), eligible=len(pairs),
               true_stop_cases=sum(r["kind"] == "stop" for r in rows),
               stopped=sum(a["stop"] for b, a in stops),
               lost_stops=sum(b["stop"] and not a["stop"] for b, a in stops),
               false_stops=sum(a["stop"] for k, b, a in pairs if k != "stop"),
               new_false_stops=sum(a["stop"] and not b["stop"] for k, b, a in pairs if k != "stop"),
               negative_previews=sum(bool(a["preview"]) for k, b, a in pairs if k == "negative"),
               changed_previews=sum(b["preview"] != a["preview"] for _, b, a in pairs),
               executions=sum(a["executed"] for _, b, a in pairs),
               prefixes=sum(a["prefix"] for _, b, a in pairs),
               lost_prefixes=sum(b["prefix"] and not a["prefix"] for _, b, a in pairs),
               blank=sum(not a["text"].strip() for _, b, a in pairs),
               decode_ms=timing([a["ms"] for _, b, a in pairs]),
               delta_ms=timing([a["ms"] - b["ms"] for _, b, a in pairs]))


def run(probe, args):
    from continuous_voice import report
    mode = "cuda" if args.cuda else "cpu"
    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if args.cuda:
        env.update({k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH") if k in os.environ})
    command = [str(probe), str(args.model), mode, *map(str, args.pads)]
    report(offline=True, backend=mode, pads=args.pads, jitter=args.jitter)
    for voice in args.voice:
        cases = list(fixtures(voice, args.jitter))
        rows = finals.stream_cases(command, env, cases, args, describe)
        summarize(voice, rows, args.pads)
    report(status="completed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    hw = parser.add_mutually_exclusive_group(required=True)
    hw.add_argument("--cpu", action="store_true")
    hw.add_argument("--cuda", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--probe", type=Path)
    mode.add_argument("--build-only", type=Path)
    parser.add_argument("--model", type=Path, default=os.getenv("RT_WHISPER_MODEL"))
    parser.add_argument("--voice", nargs="+", choices=("espeak", "piper"), default=["piper"])
    parser.add_argument("--pads", nargs="+", type=int, default=[136, 256, 384])
    parser.add_argument("--jitter", action="store_true", help="Also shift frame alignment by ±5 ms")
    parser.set_defaults(timeout_seconds=300, stall_seconds=60)
    args = parser.parse_args()
    if (args.pads[0] != 136 or len(set(args.pads)) != len(args.pads)
            or not set(args.pads) <= {136, 192, 256, 384, 768, 1500}):
        parser.error("Start with 136, then select distinct margins from 192 256 384 768 1500.")
    if args.build_only:
        build(args.build_only.resolve(), args.cuda)
    elif not (args.model and args.model.is_absolute() and args.model.is_file()):
        parser.error("Provide an absolute Whisper model path.")
    elif args.probe:
        run(args.probe.resolve(strict=True), args)
    else:
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "rt-asr-onsets"
            build(binary, args.cuda)
            run(binary, args)
