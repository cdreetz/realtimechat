"""Inspect lexical token probabilities on the frozen synthetic 600 ms cuts.

From desktop/ on provisioned Prime hosts:
    python3 -B tests/stop_confidence.py --cuda --build-only /tmp/rt-stop-confidence
    python3 -B tests/stop_confidence.py --cuda --probe /tmp/rt-stop-confidence \
        --model "$RT_WHISPER_MODEL" > /tmp/stop-confidence.jsonl

Use the exact model from fresh-onset-h200.jsonl. No additional passes,
prompts, microphone or desktop. This diagnostic never changes Stop policy.
Results describe generated decoder tokens, not calibrated intent confidence.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path

import asr_alignment as alignment
import asr_finals as finals
import asr_fresh as fresh
import asr_onsets as onsets
import stop_evidence as evidence


FEATURES = ("min_p", "last_p")
SET_EOT = "crate::EOT.store(context.token_eot(), crate::Relaxed);\n        "
CAPTURE = "crate::capture(&self.state, text.trim(), padding)?;\n        "


def sources():
    """Observe the normal decode in a disposable source copy only."""
    src = finals.ROOT / "crates/local-asr/src"
    native = (src / "native.rs").read_text()
    driver = Path(onsets.__file__).with_suffix(".rs").read_text()
    init = "let state = context"
    done = "Ok(text.trim().to_owned())"
    warm = "model.transcribe_segment(&[0; 14400], false)?;"
    output = "rows.push(row);"
    if (native.count(init) != 1 or native.count(done) != 1 or native.count(".full(params, mono)") != 1
            or driver.count(warm) != 1 or driver.count(output) != 1 or driver.count("fn first(") != 1):
        raise RuntimeError("Review the confidence probe against the current decoder and onset driver")
    native = native.replace(init, SET_EOT + init).replace(done, CAPTURE + done)
    driver = driver.replace(warm, warm + '\n    let _ = take_confidence("");')
    driver = driver.replace(output, 'row["confidence"] = take_confidence(&text);\n                ' + output)
    return native, "\n".join(((src / "lib.rs").read_text(), driver, Path(__file__).with_suffix(".rs").read_text()))


def confidence(measurement):
    check = evidence.check
    calls, n = measurement["passes"], measurement["lexical_tokens"]
    check(type(calls) is int and 1 <= calls <= 2 and type(n) is int and n >= 0
          and all(type(measurement[k]) is bool for k in ("first_equals_output", "repeated_stop")),
          "malformed observation")
    for name in FEATURES:
        p = measurement[name]
        check((p is None) if not n else (type(p) in (float, int) and math.isfinite(p) and 0 <= p <= 1),
              "missing or invalid probability")
    check(not n or measurement["min_p"] <= measurement["last_p"], "inconsistent probabilities")
    return calls == 1 and n > 0 and measurement["first_equals_output"] and not measurement["repeated_stop"]


def describe(case, result, args):
    from continuous_voice import FRAME, require

    key = alignment.key(case)
    old = args.reference[key]
    raw = case["raw"]
    a, b = result["bounds"]
    baseline = old["shipped"]
    require(all(case[k] == old[k] for k in ("kind", "reference", "pcm_sha256"))
            and old["input_sha256"] == sha256(raw).hexdigest()
            and a == old["vad_start_frame"] and b == baseline["end"] and b - a == 30
            and 0 <= a and b * FRAME <= len(raw)
            and sha256(raw[a * FRAME:b * FRAME]).hexdigest() == baseline["snapshot_sha256"],
            "archived PCM or deadline mismatch")
    require(len(result["rows"]) == 1, "expected a single onset observation")
    row = result["rows"][0]
    require(row["pad"] == 136 and "extra_ms" not in row and type(row["us"]) is int and row["us"] > 0
            and all(row[k] == baseline[k] for k in ("text", "stop", "preview", "executed"))
            and evidence.observation(row, case["reference"]) == evidence.observation(baseline, case["reference"]),
            "decoder or policy drift")
    stats = row["confidence"]
    available = confidence(stats)
    return dict(id=evidence.label(key), pcm_sha256=old["pcm_sha256"],
                snapshot_sha256=baseline["snapshot_sha256"], capture_ms=baseline["capture_ms"],
                positive=old["kind"] == "stop", triggered=row["stop"], available=available,
                decode_ms=row["us"] / 1000, **{k: stats[k] for k in (
                    "passes", "lexical_tokens", "first_equals_output", "repeated_stop", *FEATURES)})


def ranges(rows, feature):
    """Report overlap only. A boundary from these clips would be in-sample."""
    hits = [r for r in rows if r["positive"] and r["triggered"]]
    false = [r for r in rows if not r["positive"] and r["triggered"]]
    missing = [r["id"] for r in hits + false if not r["available"]]
    if missing or not hits or not false:
        return dict(status="incomplete", unavailable=missing)
    low = min(r[feature] for r in hits)
    high = max(r[feature] for r in false)
    return dict(status="gap_on_sample_only" if high < low else "overlap_or_reversal",
                genuine_min=low, false_max=high,
                false_at_or_above_lowest_hit=[r["id"] for r in false if r[feature] >= low],
                genuine_at_or_below_highest_false=[r["id"] for r in hits if r[feature] <= high])


def summary(rows):
    check = evidence.check
    check(len(rows) == len(evidence.GRID) and {r["id"] for r in rows} == set(map(evidence.label, evidence.GRID)),
          "incomplete regression set")
    def group(positive):
        selected = [r for r in rows if r["positive"] == positive]
        fired = [r for r in selected if r["triggered"]]
        return dict(trials=len(selected), triggered=len(fired), recordings=len({r["pcm_sha256"] for r in fired}))

    return dict(summary=True, genuine=group(True), others=group(False),
                retried=[r["id"] for r in rows if r["passes"] > 1],
                repeated_stops=[r["id"] for r in rows if r["repeated_stop"]],
                features={name: ranges(rows, name) for name in FEATURES})


def run(args):
    from continuous_voice import report, require

    data = (evidence.DOCS / "fresh-onset-h200.jsonl").read_bytes()
    archive = [json.loads(line) for line in data.splitlines()]
    args.reference = evidence.indexed(archive, evidence.GRID)
    digest = alignment.file_digest(args.model)
    require(digest == archive[0]["model_sha256"], "different Whisper model")
    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    env.update({k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH") if k in os.environ})
    report(experiment="first_stop_confidence", offline=True, backend="cuda", capture_ms=600,
           archive_sha256=sha256(data).hexdigest(), model_sha256=digest,
           probe_sha256=alignment.file_digest(args.probe))
    rows = []
    for voice in evidence.VOICES:
        rows.extend(finals.stream_cases([str(args.probe), str(args.model), "cuda", "136"], env,
                                       fresh.fixtures(voice), args, describe))
    report(**summary(rows))
    report(status="completed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--cuda", action="store_true", required=True)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--build-only", type=Path)
    mode.add_argument("--probe", type=Path)
    cli.add_argument("--model", type=Path, default=os.getenv("RT_WHISPER_MODEL"))
    cli.set_defaults(timeout_seconds=300, stall_seconds=60)
    args = cli.parse_args()
    if args.build_only:
        finals.link(args.build_only.resolve(), True, *sources())
    elif not (args.model and args.model.is_absolute() and args.model.is_file()):
        cli.error("provide an absolute Whisper model path")
    else:
        args.probe = args.probe.resolve(strict=True)
        run(args)
