"""Offline first-partial A/B on the same 600 ms VAD snapshots.

From desktop/ on a prepared build host, then on the inference host:
    python3 tests/asr_first_tokens.py --cuda --build-only /tmp/rt-first-tokens
    python3 tests/asr_first_tokens.py --cuda --probe /tmp/rt-first-tokens \
        --model "$RT_WHISPER_MODEL" --archive docs/correction-onsets-h200.jsonl

Only the second arm disables timestamp tokens. Both use the shipped context,
token limit, repeat handling and native immediate Stop policy. Each result is
independent. No later samples, confirmation pass, microphone, host or planner.
These timings measure an offline decode, excluding capture and network time.
A completed measurement can reveal regressions. It never authorizes promotion.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import tempfile

import asr_alignment as alignment
import asr_finals as finals
import asr_onsets as onsets


ARMS = ("shipped", "no_timestamps")
SWITCH = """
        if crate::ARM.load(crate::Relaxed) == 1 {
            params.set_no_timestamps(true);
        }"""


def sources():
    """Instrument only the disposable Rust decoder and first-window driver."""
    src = finals.ROOT / "crates/local-asr/src"
    native = (src / "native.rs").read_text()
    driver = Path(onsets.__file__).with_suffix(".rs").read_text()
    anchor = "let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });"
    grid = "let pads: Vec<usize> = args.map(|s| s.parse().unwrap()).collect();"
    # The opt-in long-final setting must not alter either first-partial arm.
    long_final = """if no_timestamps {
            params.set_no_timestamps(true);
        }"""
    if (native.count(anchor) != 1 or native.count("set_no_timestamps") != 1
            or native.count(long_final) != 1 or "set_initial_prompt" in native
            or native.count("params.set_max_tokens(") != 1 or driver.count(grid) != 1
            or driver.count('"pad":pad') != 1 or driver.count("PAD.store(pad, Relaxed);") != 1):
        raise RuntimeError("Review the probe against the changed decoder or onset driver")
    # Reuse the onset probe's alternating order, VAD and engine. Its numeric
    # selector only switches decoder flags here. No margin override is linked.
    driver = driver.replace(grid, """
    assert!(steps == 0 && args.next().is_none());
    let pads = [0usize, 1];""").replace("PAD", "ARM").replace("pad", "arm")
    driver = driver.replace("AtomicUsize::new(136)", "AtomicUsize::new(0)")
    driver = driver.replace('"arm":arm', '"arm":(["shipped", "no_timestamps"][arm])')
    return native.replace(anchor, anchor + SWITCH), (src / "lib.rs").read_text() + "\n" + driver


def describe(case, result, args):
    from continuous_voice import FRAME, require
    from score_voice import words

    bounds = result["bounds"]
    require(isinstance(bounds, list) and len(bounds) == 2 and all(type(i) is int for i in bounds),
            "missing first window")
    a, b = bounds
    raw = case["raw"]
    require(0 <= a and b - a == 30 and b * FRAME <= len(raw), "unexpected first deadline")
    fields = {k: case[k] for k in ("voice", "case", "kind", "lead_ms", "pcm_sha256")}
    fields.update(snapshot_sha256=sha256(raw[a * FRAME:b * FRAME]).hexdigest(),
                  eligible_ms=b * 20 - case["lead_ms"])
    expected = words(case["reference"])
    variants = {}
    for row in result["rows"]:
        arm = row.get("arm")
        require(arm in ARMS and arm not in variants and "extra_ms" not in row,
                "duplicate arm or wrong probe")
        require(type(row["stop"]) is bool and type(row["executed"]) is bool
                and type(row["us"]) is int and row["us"] > 0 and isinstance(row["preview"], list),
                "invalid observation")
        heard = words(row["text"])
        variants[arm] = dict(stop=row["stop"], preview=row["preview"], executed=row["executed"],
                             decode_ms=row["us"] / 1000, blank=not heard,
                             prefix_words=len(heard) if heard == expected[:len(heard)] else 0)
    require(len(variants) == len(ARMS), "incomplete token comparison")
    drift = None
    if args.reference is not None:
        old = args.reference.get(alignment.key(case))
        require(old and all(old[k] == v for k, v in fields.items())
                and words(old["reference"]) == expected, "different archived PCM, label or deadline")
        baseline = old["variants"]["136"]
        drift = any(baseline[k] != variants["shipped"][k] for k in ("stop", "preview", "executed"))
    return dict(**fields, archived_policy_drift=drift, variants=variants)


def summary(voice, rows):
    from compare_continuous import stats

    pairs = [(r, r["variants"]["shipped"], r["variants"]["no_timestamps"]) for r in rows]

    def cases(predicate):
        return [f"{r['case']}@{r['lead_ms']}" for r, b, c in pairs if predicate(r, b, c)]

    totals = {}
    for arm in ARMS:
        stops = [r["variants"][arm] for r in rows if r["kind"] == "stop"]
        totals[arm] = dict(genuine_cases=len(stops), genuine_hits=sum(s["stop"] for s in stops),
                           false_stops=cases(lambda r, *_: r["kind"] != "stop" and r["variants"][arm]["stop"]),
                           blank=sum(r["variants"][arm]["blank"] for r in rows),
                           prefixes=sum(r["variants"][arm]["prefix_words"] > 0 for r in rows),
                           decode_ms=stats(r["variants"][arm]["decode_ms"] for r in rows),
                           stop_decode_ms=stats(s["decode_ms"] for s in stops))
    return dict(summary=True, voice=voice, trials=len(rows), totals=totals,
                archived_policy_drift=cases(lambda r, *_: r["archived_policy_drift"]),
                lost_stops=cases(lambda r, b, c: r["kind"] == "stop" and b["stop"] and not c["stop"]),
                new_false_stops=cases(lambda r, b, c: r["kind"] != "stop" and not b["stop"] and c["stop"]),
                resolved=cases(lambda r, b, c: r["kind"] != "stop" and b["stop"] and not c["stop"]
                               and c["prefix_words"] >= 2 and not c["preview"] and not c["executed"]),
                lost_prefixes=cases(lambda _, b, c: b["prefix_words"] > c["prefix_words"]),
                changed_previews=cases(lambda _, b, c: b["preview"] != c["preview"]),
                executions=cases(lambda _, b, c: b["executed"] or c["executed"]),
                delta_ms=stats(round(c["decode_ms"] - b["decode_ms"], 3) for _, b, c in pairs),
                matched_stop_delta_ms=stats(round(c["decode_ms"] - b["decode_ms"], 3)
                                            for r, b, c in pairs if r["kind"] == "stop"
                                            and b["stop"] and c["stop"]))


def run(probe, args):
    from continuous_voice import report, require

    mode = "cuda" if args.cuda else "cpu"
    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if args.cuda:
        env.update({k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH") if k in os.environ})
    args.reference = alignment.archive(args.archive) if args.archive else None
    report(experiment="first_partial_timestamps", offline=True, backend=mode, capture_ms=600,
           arms=ARMS, archive_checked=args.reference is not None,
           model_sha256=alignment.file_digest(args.model), probe_sha256=alignment.file_digest(probe))
    for voice in args.voice:
        cases = list(onsets.fixtures(voice, jitter=True))
        require(len(cases) == len(set(map(alignment.key, cases))) == 33
                and sum(c["kind"] == "stop" for c in cases) == 20
                and not any(c["pinned"] is False for c in cases), "unexpected onset fixtures")
        rows = finals.stream_cases([str(probe), str(args.model), mode], env, cases, args, describe)
        report(**summary(voice, rows))
    report(status="completed")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    hw = cli.add_mutually_exclusive_group(required=True)
    hw.add_argument("--cpu", action="store_true")
    hw.add_argument("--cuda", action="store_true")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--build-only", type=Path)
    mode.add_argument("--probe", type=Path)
    cli.add_argument("--model", type=Path, default=os.getenv("RT_WHISPER_MODEL"))
    cli.add_argument("--archive", type=Path, help="match the 136-margin onset archive")
    cli.add_argument("--voice", nargs="+", choices=("piper", "espeak"), default=["piper", "espeak"])
    cli.set_defaults(timeout_seconds=300, stall_seconds=60)
    args = cli.parse_args()
    if args.build_only:
        finals.link(args.build_only.resolve(), args.cuda, *sources())
    elif not (args.model and args.model.is_absolute() and args.model.is_file()):
        cli.error("provide an absolute Whisper model path")
    elif args.probe:
        run(args.probe.resolve(strict=True), args)
    else:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rt-first-tokens"
            finals.link(path, args.cuda, *sources())
            run(path, args)
