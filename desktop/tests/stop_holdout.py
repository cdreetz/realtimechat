"""Offline, fixed-cutoff challenge to the first-window Stop confidence gap.

From desktop/ on the prepared synthetic H200 host:
    python3 -B tests/stop_holdout.py --cuda --probe /tmp/rt-stop-confidence \
        --model "$RT_WHISPER_MODEL" > /tmp/stop-holdout.jsonl

Use exactly the earlier stop_confidence binary and model. The five spoken
commands reuse the fixed grammar with new audio. Each source has two lead
offsets. Piper seeds vary one voice, not two independent speakers. Negative
labels describe the whole sentence, which a first window may not reveal.
No automatic tuning, new model passes, live input, host or planner.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from unittest.mock import patch

import asr_alignment as alignment
import asr_finals as finals
from continuous_voice import FRAME, SILENCE, report, require
import heldout_voice as held
import piper_latency
from score_voice import stop
import stop_confidence as probe
import stop_evidence as evidence


# Freeze these before synthesis. The secondary last-token result cannot
# rescue a failed minimum-token comparison. Exactly 0.22 retains the Stop.
CUTOFF = 0.22
PRIMARY = "min_p"
LEADS = (0, 300)
PIPER = {"piper_a": 1511, "piper_b": 2887}
ESPEAK = {"us_f3": ("en-us+f3", 161), "gb_m3": ("en-gb+m3", 173)}
PROFILES = (*PIPER, *ESPEAK)
PROMPTS = {
    "stop": ("Stop!", "Stop now!", "Cancel!", "Never mind!", "Stop everything!"),
    "negative": (
        "Never move those folders to the trash.",
        "Never move a sleeping baby.",
        "Never move my browser without permission.",
        "Never miss a meeting again.",
    ),
    "similar": (
        "Stopwatch batteries are cheap.",
        "Stopwatches measure elapsed time.",
        "Stop signs are red.",
        "Cancellation fees vary by airline.",
    ),
    "continuing": (
        "Stop is a four letter word.",
        "Cancel is spelled with one L.",
        "Never mind is usually written as two words.",
        "Stop motion takes a lot of patience.",
    ),
    "control": ("What day comes after Sunday?", "Focus the calculator."),
}
CASES = {f"{kind}{i}": held.Case(kind, text)
         for kind, lines in PROMPTS.items() for i, text in enumerate(lines)}


def render(profile):
    if profile in PIPER:
        # held.piper_audio seeds ORT at 42 before executing the worker.
        # Override that seed before the inference session is constructed.
        anchor = "import onnxruntime as ort\n"
        require(piper_latency.SCRIPT.count(anchor) == 1, "review Piper fixture seed")
        script = piper_latency.SCRIPT.replace(anchor, anchor + f"ort.set_seed({PIPER[profile]})\n")
        with patch.object(piper_latency, "SCRIPT", script), patch.object(held, "CASES", tuple(CASES.values())):
            return held.piper_audio()

    def audio(text):
        voice, speed = ESPEAK[profile]
        wave = subprocess.check_output(["espeak-ng", "-s", str(speed), "-v", voice, "--stdout", text],
                                       timeout=5, stderr=subprocess.DEVNULL)
        pcm = subprocess.check_output(["sox", "-D", "-t", "wav", "-", "-t", "raw", "-r", "24000",
                                       "-c", "1", "-b", "16", "-e", "signed-integer", "-L", "-"],
                                      input=wave, timeout=5, stderr=subprocess.DEVNULL)
        require(FRAME <= len(pcm) <= 6 * 48000, "invalid eSpeak input length")
        pcm += bytes(-len(pcm) % FRAME)
        return [pcm[i:i + FRAME] for i in range(0, len(pcm), FRAME)]
    return audio


def fixtures(old_pcm):
    sources, cases = set(), []
    for profile in PROFILES:
        audio = render(profile)
        for key, case in CASES.items():
            positive = case.kind == "stop"
            require(stop(case.text) == positive, "invalid synthetic label")
            pcm = b"".join(held.trimmed(case.text, audio))
            digest = sha256(pcm).hexdigest()
            require(digest not in old_pcm and digest not in sources, "non-independent source recording")
            sources.add(digest)
            for lead in LEADS:
                cases.append(dict(id=f"{profile}/{key}@{lead}", voice=profile, case=key,
                                  kind=case.kind, positive=positive, lead_ms=lead,
                                  pcm_sha256=digest, raw=SILENCE * (lead // 20) + pcm + SILENCE * 40))
    return cases


def describe(case, result, args):
    raw = case["raw"]
    fields = {k: v for k, v in case.items() if k != "raw"}
    fields["input_sha256"] = sha256(raw).hexdigest()
    bounds = result["bounds"]
    if bounds is None:
        # A VAD endpoint superseded this deadline. Do not impute a miss,
        # a successful final or an observation from trailing silence.
        require(result["rows"] == [], "unexpected endpoint decode")
        return dict(**fields, eligible=False)
    a, b = bounds
    require(type(a) is int and type(b) is int and 0 <= a and b - a == 30 and b * FRAME <= len(raw)
            and len(result["rows"]) == 1, "invalid snapshot")
    digest = sha256(raw[a * FRAME:b * FRAME]).hexdigest()
    require(digest not in args.old_windows, "snapshot repeated from the original experiment")
    row = result["rows"][0]
    require(row["pad"] == 136 and "extra_ms" not in row and type(row["us"]) is int and row["us"] > 0,
            "invalid onset pass")
    observation = evidence.observation(row, CASES[case["case"]].text)
    stats = row["confidence"]
    return dict(**fields, eligible=True, snapshot_sha256=digest, vad_start_frame=a,
                capture_ms=b * 20 - case["lead_ms"], decode_ms=row["us"] / 1000,
                triggered=observation["stop"], preview=bool(observation["preview"]),
                executed=observation["executed"], available=probe.confidence(stats),
                **{k: stats[k] for k in ("passes", "first_equals_output", "repeated_stop",
                                         "lexical_tokens", *probe.FEATURES)})


def counts(rows):
    def group(positive):
        selected = [r for r in rows if r["positive"] == positive]
        observed = [r for r in selected if r["eligible"]]
        triggered = [r for r in observed if r["triggered"]]
        return dict(trials=len(selected), recordings=len({r["pcm_sha256"] for r in selected}),
                    eligible=len(observed), triggered=len(triggered),
                    triggered_recordings=len({r["pcm_sha256"] for r in triggered}),
                    scored=sum(r["available"] for r in triggered))
    return dict(genuine=group(True), others=group(False))


def challenge(rows, feature):
    measured = [r for r in rows if r["triggered"] and r["available"]]
    hits = [r for r in measured if r["positive"]]
    false = [r for r in measured if not r["positive"]]
    unavailable = [r["id"] for r in rows if r["triggered"] and not r["available"]]
    lost = [r["id"] for r in hits if r[feature] < CUTOFF]
    retained_false = [r["id"] for r in false if r[feature] >= CUTOFF]
    minimum = min((r[feature] for r in hits), default=None)
    maximum = max((r[feature] for r in false), default=None)
    overlap = maximum >= minimum if hits and false else None
    return dict(genuine_min=minimum, false_max=maximum, overlap_or_reversal=overlap,
                unavailable=unavailable, lost_genuine=lost, retained_false=retained_false,
                reject=bool(unavailable or lost or retained_false or overlap is not False))


def summarize(rows):
    expected = {f"{p}/{k}@{lead}" for p in PROFILES for k in CASES for lead in LEADS}
    require(len(rows) == len(expected) and {r["id"] for r in rows} == expected, "incomplete holdout")
    observed = [r for r in rows if r["eligible"]]
    features = {k: challenge(observed, k) for k in probe.FEATURES}
    executed = [r["id"] for r in observed if r["executed"]]
    previews = [r["id"] for r in observed if r["preview"] and r["kind"] != "control"]
    return dict(summary=True, **counts(rows), cutoff=CUTOFF, primary=PRIMARY, features=features,
                by_profile={p: counts([r for r in rows if r["voice"] == p]) for p in PROFILES},
                by_lead={ms: counts([r for r in rows if r["lead_ms"] == ms]) for ms in LEADS},
                by_kind={k: counts([r for r in rows if r["kind"] == k]) for k in PROMPTS},
                no_window=[r["id"] for r in rows if not r["eligible"]],
                baseline_misses=[r["id"] for r in observed if r["positive"] and not r["triggered"]],
                distinct_windows=len({r["snapshot_sha256"] for r in observed}),
                identical_pcm=evidence.collisions({r["id"]: r for r in observed}, lambda r: r["snapshot_sha256"]),
                executions=executed, unexpected_previews=previews,
                reject=bool(features[PRIMARY]["reject"] or executed or previews))


def run(args):
    archive = args.reference.read_bytes()
    header, *records, summary, status = map(json.loads, archive.splitlines())
    require(header["experiment"] == "first_stop_confidence" and header["backend"] == "cuda"
            and header["capture_ms"] == 600 and status == {"status": "completed"}
            and summary["features"]["min_p"]["status"] == "gap_on_sample_only"
            and summary["features"]["min_p"]["false_max"] < CUTOFF < summary["features"]["min_p"]["genuine_min"]
            and len(records) == len(evidence.GRID)
            and {r["id"] for r in records} == set(map(evidence.label, evidence.GRID)),
            "wrong discovery archive")
    require(alignment.file_digest(args.model) == header["model_sha256"]
            and alignment.file_digest(args.probe) == header["probe_sha256"], "model or probe mismatch")
    args.old_windows = {r["snapshot_sha256"] for r in records}
    report(experiment="stop_confidence_holdout", offline=True, backend="cuda", capture_ms=600,
           primary=PRIMARY, cutoff=CUTOFF, piper_seeds=PIPER, espeak=ESPEAK, leads=LEADS,
           prompts={k: v.text for k, v in CASES.items()}, probe_sha256=header["probe_sha256"],
           model_sha256=header["model_sha256"], discovery_sha256=sha256(archive).hexdigest())
    cases = fixtures({r["pcm_sha256"] for r in records})
    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    env.update({k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH") if k in os.environ})
    rows = []
    for profile in PROFILES:
        selected = [case for case in cases if case["voice"] == profile]
        rows.extend(finals.stream_cases([str(args.probe), str(args.model), "cuda", "136"],
                                       env, selected, args, describe))
    result = summarize(rows)
    report(**result)
    report(status="completed", reject=result["reject"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cuda", action="store_true", required=True)
    cli.add_argument("--model", type=Path, default=os.getenv("RT_WHISPER_MODEL"))
    cli.add_argument("--probe", type=Path, required=True)
    cli.add_argument("--reference", type=Path, default=evidence.DOCS / "stop-confidence-h200.jsonl")
    cli.set_defaults(timeout_seconds=300, stall_seconds=60)
    args = cli.parse_args()
    if not (args.model and args.model.is_absolute() and args.model.is_file()):
        cli.error("provide an absolute Whisper model path")
    args.probe = args.probe.resolve(strict=True)
    run(args)
