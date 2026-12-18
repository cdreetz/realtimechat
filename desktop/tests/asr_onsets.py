"""Offline first-hypothesis test. Run on a prepared Prime host from desktop/.

python3 tests/asr_onsets.py --cpu --model /models/ggml-small.en.bin --voice piper
python3 tests/asr_onsets.py --cuda --build-only /tmp/rt-asr-onsets
python3 tests/asr_onsets.py --cuda --probe /tmp/rt-asr-onsets \
    --model /models/ggml-small.en.bin --voice piper espeak --pads 136 192 256 384 1500
python3 tests/asr_onsets.py --cpu --model /models/ggml-small.en.bin \
    --voice piper espeak --separation --pads 136 --jitter

Only synthetic PCM reaches the probe. Every setting uses the exact same VAD
snapshot and the unmodified Stop policy. Follow with paced remote_stop.py and
corrected_voice.py before considering a change. A first-partial miss does not
measure a later partial, final, end-to-end latency or eventual action.

--separation uses a freshly built probe. It holds the start of each original
600 ms VAD snapshot fixed and extends the right edge by up to 320 ms, in
20 ms increments. Each prefix is an independent offline counterfactual,
including those after a would-be Stop. Intervals measure input samples,
excluding decoding time. No live Stop waits for this evidence.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import asr_finals as finals


HORIZON_MS = 320
MIN_STABLE = 3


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


def describe_separation(case, result, args):
    from continuous_voice import FRAME, require
    from score_voice import words

    raw = case.pop("raw")
    fields = {key: case[key] for key in ("voice", "case", "kind", "lead_ms", "pcm_sha256")}
    variants = {pad: [] for pad in args.pads}
    if result["bounds"] is None:
        require(not result["rows"], "decoded an ineligible prefix")
        return dict(**fields, eligible_ms=None, variants=variants)
    start, end = result["bounds"]
    require(start >= 0 and end - start == 30, "unexpected VAD snapshot")
    for trial in result["rows"]:
        pad, extra = trial["pad"], trial.get("extra_ms")
        require(pad in variants and extra == len(variants[pad]) * 20 and extra <= HORIZON_MS,
                "invalid separation grid or outdated binary")
        through = end + extra // 20
        require(through * FRAME <= len(raw), "invalid prefix length")
        prefix = raw[start * FRAME:through * FRAME]
        tokens = words(trial["text"])
        # Labels never enter recognition. Require the distinguishing second
        # word and the actual policy outcome, not just differing transcripts.
        move = tokens[:2] == ["never", "move"]
        mind = tokens in (["never", "mind"], ["nevermind"])
        variants[pad].append(dict(extra_ms=extra, snapshot_sha256=sha256(prefix).hexdigest(),
                                  decode_ms=trial["us"] / 1000, stop=trial["stop"],
                                  cue="move" if move else "mind" if mind else "other",
                                  action=trial["executed"], preview=bool(trial["preview"])))
    require(all(variants.values()) and len({len(rows) for rows in variants.values()}) == 1,
            "incomplete margin comparison")
    return dict(**fields, eligible_ms=end * 20 - fields["lead_ms"], variants=variants)


def separation(negative, positive, pad):
    """First verified suffix, never the first fleeting disagreement."""
    a, b = negative["variants"][pad], positive["variants"][pad]
    summary = dict(summary=True, voice=negative["voice"], lead_ms=negative["lead_ms"], pad=pad,
                   eligible_ms=[negative["eligible_ms"], positive["eligible_ms"]],
                   status="inconclusive", stable_extra_ms=None, stable_clip_ms=None,
                   horizon_ms=HORIZON_MS, observations=[len(a), len(b)])
    if not a or not b:
        return dict(**summary, reason="no_initial_partial")
    summary.update(false_stop_at_zero=a[0]["stop"], genuine_stop_at_zero=b[0]["stop"],
                   first_genuine_stop_extra_ms=next((p["extra_ms"] for p in b if p["stop"]), None))
    if negative["eligible_ms"] != positive["eligible_ms"]:
        return dict(**summary, reason="different_vad_offsets")
    pairs = list(zip(a, b))
    summary["first_distinct_pcm_extra_ms"] = next(
        (n["extra_ms"] for n, p in pairs if n["snapshot_sha256"] != p["snapshot_sha256"]), None)
    if min(a[-1]["extra_ms"], b[-1]["extra_ms"]) < HORIZON_MS:
        return dict(**summary, reason="endpoint_before_horizon")
    confirmed = [n["snapshot_sha256"] != p["snapshot_sha256"]
                 and n["cue"] == "move" and not n["stop"] and p["cue"] == "mind" and p["stop"]
                 and not n["action"] and not p["action"] and not n["preview"] and not p["preview"]
                 for n, p in pairs]
    if not any(confirmed):
        return dict(**summary, reason="never_separated")
    # Count only the uninterrupted run through the fixed right edge. Three
    # adjacent observations span 40 ms, not three independent recordings.
    first = 1 + max((i for i, hit in enumerate(confirmed) if not hit), default=-1)
    if len(pairs) - first < MIN_STABLE:
        return dict(**summary, reason="transient_or_too_late")
    delta = a[first]["extra_ms"]
    summary.update(status="separated", stable_extra_ms=delta,
                   stable_clip_ms=negative["eligible_ms"] + delta)
    return summary


def run(probe, args):
    from continuous_voice import report
    mode = "cuda" if args.cuda else "cpu"
    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if args.cuda:
        env.update({k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH") if k in os.environ})
    command = [str(probe), str(args.model), mode]
    if args.separation:
        command.append("--separation")
        report(experiment="same_preroll", step_ms=20, horizon_ms=HORIZON_MS, min_stable=MIN_STABLE)
    command.extend(map(str, args.pads))
    report(offline=True, backend=mode, pads=args.pads, jitter=args.jitter)
    for voice in args.voice:
        cases = list(fixtures(voice, args.jitter))
        if args.separation:
            # Filter only after seeded synthesis so both pinned recordings
            # match the original onset probe. Fresh-mic rows lack preroll.
            paired = [c for c in cases if c["lead_ms"] and
                      (c["case"] == "t11" or (c["kind"] == "stop" and c["reference"] == "Never mind."))]
            rows = finals.stream_cases(command, env, paired, args, describe_separation)
            ordered = {(r["kind"], r["lead_ms"]): r for r in rows}
            for lead in ([300, 295, 305] if args.jitter else [300]):
                for pad in args.pads:
                    report(**separation(ordered["negative", lead], ordered["stop", lead], pad))
            continue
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
    parser.add_argument("--separation", action="store_true",
                        help="Offline 20 ms prefix sweep of t11 and the genuine Never mind recording")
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
