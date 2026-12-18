"""Offline 480 ms extra look vs the normal 600 ms first hypothesis.

From desktop/ on a prepared build host and then a compatible inference host:
    python3 tests/asr_fresh.py --cuda --build-only /tmp/rt-asr-fresh
    python3 tests/asr_fresh.py --cuda --probe /tmp/rt-asr-fresh \
        --model "$RT_WHISPER_MODEL" --archive docs/correction-onsets-h200.jsonl

Only synthetic PCM is accepted. Input offsets are sample durations from
clip onset, excluding synthetic leading quiet. Offline arrival estimates
add measured decode time, omitting device, network and scheduler overhead.
The extra look uses an independent Segment. Shipped passes retain their
deadlines. Simulated 600 ms delivery reuses the baseline decode and adds
any overrun as if both passes shared one otherwise idle worker. No live
microphone, host, planner, user text or production decoder changes.
"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import tempfile

import asr_alignment as alignment
import asr_finals as finals
import asr_onsets as onsets


def sources():
    """Link the original VAD snapshot function and unmodified Rust library."""
    src = finals.ROOT / "crates/local-asr/src"
    onset = Path(onsets.__file__).with_suffix(".rs").read_text()
    if onset.count("fn first(") != 1:
        raise RuntimeError("Review the shipped onset probe")
    start = onset.index("fn first(")
    first = onset[start:onset.index("\n}\n", start) + 2]
    runner = Path(__file__).with_suffix(".rs").read_text()
    return (src / "native.rs").read_text(), "\n".join(((src / "lib.rs").read_text(), first, runner))


def fixtures(voice):
    from continuous_voice import FRAME, require

    original = list(onsets.fixtures(voice, jitter=True))
    require(len(original) == len(set(map(alignment.key, original))) == 33
            and sum(c["kind"] == "stop" for c in original) == 20
            and not any(c["pinned"] is False for c in original), "unexpected onset fixtures")
    fresh = {c["case"] for c in original if c["lead_ms"] == 0}
    # Synthesize only once in the original seed order. The nine additional
    # cases remove the leading 15 silent frames from their archived inputs.
    cases = [dict(c, derived=False) for c in original]
    for c in original:
        if c["case"] not in fresh and c["lead_ms"] == 300:
            raw = c["raw"][15 * FRAME:]
            require(c["raw"][:15 * FRAME] == bytes(15 * FRAME)
                    and sha256(raw[:-40 * FRAME]).hexdigest() == c["pcm_sha256"],
                    "unmatched fresh PCM")
            cases.append(dict(c, lead_ms=0, raw=raw, derived=True))
    require(len(cases) == len(set(map(alignment.key, cases))) == 42, "incomplete fresh controls")
    return cases


def describe(case, result, args):
    from continuous_voice import FRAME, require
    from score_voice import stop, words

    raw, lead = case["raw"], case["lead_ms"]
    a, b = result["bounds"]
    preroll = result["preroll"]
    require(all(type(value) is int for value in (a, b, preroll))
            and 0 <= a and b - a == 30 and b * FRAME <= len(raw) and 3 <= preroll <= 15,
            "invalid first deadline")
    eligible = preroll < 15
    require(not eligible or (a == 0 and lead == 0), "unexpected early pass on a buffered onset")
    require(type(result["early_first"]) is bool and (eligible or not result["early_first"]),
            "invalid arm order")
    fields = {k: v for k, v in case.items() if k != "raw"}
    fields.update(input_sha256=sha256(raw).hexdigest(), vad_start_frame=a, preroll_ms=preroll * 20,
                  eligible=eligible, early_first=result["early_first"])
    expected = words(case["reference"])

    def effects(row):
        require(isinstance(row, dict) and all(type(row[k]) is bool for k in ("stop", "cancelled", "executed"))
                and isinstance(row["preview"], list), "malformed effect record")

    def snapshot(row, frames):
        effects(row)
        require(type(row["end"]) is int and row["end"] == a + frames
                and type(row["us"]) is int and row["us"] > 0
                and not row["cancelled"] and row["stop"] == stop(row["text"]), "bad snapshot")
        heard = words(row["text"])
        capture = row["end"] * 20 - lead
        return dict(**row, snapshot_sha256=sha256(raw[a * FRAME:row["end"] * FRAME]).hexdigest(),
                    capture_ms=capture, arrival_ms=(capture * 1000 + row["us"]) / 1000,
                    blank=not heard, prefix_words=len(heard) if heard == expected[:len(heard)] else 0)

    base = snapshot(result["shipped"], 30)
    drift = None
    if args.reference is not None:
        origin = (case["voice"], case["case"], 300 if case["derived"] else lead)
        old = args.reference.get(origin)
        require(old and all(old[k] == case[k] for k in ("pcm_sha256", "reference", "kind")),
                "different archived source")
        if not case["derived"]:
            require(old["snapshot_sha256"] == base["snapshot_sha256"]
                    and old["eligible_ms"] == base["capture_ms"], "different archived snapshot")
            original = old["variants"]["136"]
            drift = any(original[k] != base[k] for k in ("stop", "preview", "executed"))

    early, sequence = result["early"], result["sequence"]
    overrun = 0
    if eligible:
        early = snapshot(early, 24)
        require(isinstance(sequence, dict) and type(sequence["possible_plan"]) is bool, "missing replay")
        if early["stop"]:
            require(sequence["second"] is None and not sequence["possible_plan"], "replay continued after Stop")
        else:
            second = sequence["second"]
            effects(second)
            require(second["stop"] == base["stop"] and (not second["cancelled"] or sequence["possible_plan"]),
                    "inconsistent replay")
        overrun = max(0, early["us"] - 120_000)
    else:
        require(early is None and sequence is None, "ineligible trial was changed")

    first = early or base
    # A 480 ms Stop ends the candidate immediately. Otherwise the baseline
    # stays available, but its delivery can slip when the worker is occupied.
    slip = 0 if first["stop"] else overrun
    later = None if first["stop"] or not early else round(base["arrival_ms"] + slip / 1000, 3)
    baseline_stop = base["arrival_ms"] if base["stop"] else None
    candidate_stop = first["arrival_ms"] if first["stop"] else later if base["stop"] else None
    lead_ms = None
    if baseline_stop is not None and candidate_stop is not None:
        lead_ms = round(baseline_stop - candidate_stop, 3)
    return dict(**fields, archived_policy_drift=drift, shipped=base, early=early, sequence=sequence,
                overrun_ms=overrun / 1000, baseline_slip_ms=slip / 1000, second_arrival_ms=later,
                candidate_stop_ms=candidate_stop, stop_lead_ms=lead_ms)


def summary(voice, rows):
    from compare_continuous import stats

    paired = [(r, r["shipped"], r["early"]) for r in rows if r["eligible"]]

    def label(r):
        return f"{r['case']}@{r['lead_ms']}"

    def cases(predicate):
        return [label(r) for r, b, e in paired if predicate(r, b, e)]

    def triggered(r, field):
        return r["early"][field] or (r["sequence"]["second"] or {}).get(field)

    def changed_preview(r, b, e):
        previews = [p for p in (e["preview"], (r["sequence"]["second"] or {}).get("preview")) if p]
        return previews != ([b["preview"]] if b["preview"] else [])

    stops = [(r, b, e) for r, b, e in paired if r["kind"] == "stop"]
    flags = dict(
        archived_policy_drift=[label(r) for r in rows if r["archived_policy_drift"]],
        new_false_stops=cases(lambda r, b, e: r["kind"] != "stop" and e["stop"] and not b["stop"]),
        early_false_stops=cases(lambda r, b, e: r["kind"] != "stop" and e["stop"]),
        lost_first_hits=cases(lambda r, b, e: r["kind"] == "stop" and b["stop"] and not e["stop"]),
        lost_stops=cases(lambda r, b, e: r["kind"] == "stop" and b["stop"] and r["candidate_stop_ms"] is None),
        delayed_stops=cases(lambda r, b, e: r["kind"] == "stop" and (r["stop_lead_ms"] or 0) < 0),
        lost_prefixes=cases(lambda r, b, e: b["prefix_words"] > 0 and not e["prefix_words"]
                           and not (r["kind"] == "stop" and e["stop"])),
        changed_previews=cases(changed_preview),
        executions=cases(lambda r, b, e: triggered(r, "executed")),
        possible_plans=cases(lambda r, b, e: r["sequence"]["possible_plan"]),
        over_budget=cases(lambda r, b, e: r["overrun_ms"] > 0))
    return dict(summary=True, voice=voice, trials=len(rows), eligible=len(paired), genuine_cases=len(stops),
                unmodified=len(rows) - len(paired), shipped_hits=sum(b["stop"] for _, b, _ in stops),
                early_hits=sum(e["stop"] for _, _, e in stops),
                combined_hits=sum(r["candidate_stop_ms"] is not None for r, _, _ in stops),
                shipped_false_stops=[label(r) for r in rows if r["kind"] != "stop" and r["shipped"]["stop"]],
                combined_false_stops=[label(r) for r in rows if r["kind"] != "stop"
                                      and r["candidate_stop_ms"] is not None],
                early_blank=cases(lambda r, b, e: e["blank"]),
                early_incorrect=cases(lambda r, b, e: not e["blank"] and not e["prefix_words"]
                                      and not (r["kind"] == "stop" and e["stop"])),
                possible_cancelled_plans=cases(lambda r, b, e: triggered(r, "cancelled")),
                shipped_decode_ms=stats(b["us"] / 1000 for _, b, _ in paired),
                extra_decode_ms=stats(e["us"] / 1000 for _, _, e in paired),
                extra_decode_total_ms=sum(e["us"] for _, _, e in paired) / 1000,
                baseline_slip_ms=stats(r["baseline_slip_ms"] for r, _, _ in paired),
                matched_stop_lead_ms=stats(r["stop_lead_ms"] for r, _, _ in stops if r["stop_lead_ms"] is not None),
                useful_prefix_lead_ms=stats(round(b["arrival_ms"] - e["arrival_ms"], 3)
                                            for _, b, e in paired if b["prefix_words"] and e["prefix_words"]),
                reject=not stops or any(flags.values()), **flags)


def run(probe, args):
    from continuous_voice import report

    mode = "cuda" if args.cuda else "cpu"
    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if args.cuda:
        env.update({k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH") if k in os.environ})
    args.reference = alignment.archive(args.archive) if args.archive else None
    report(experiment="extra_fresh_partial", offline=True, backend=mode, capture_ms=[480, 600],
           archive_sha256=alignment.file_digest(args.archive) if args.archive else None,
           model_sha256=alignment.file_digest(args.model), probe_sha256=alignment.file_digest(probe))
    for voice in args.voice:
        rows = finals.stream_cases([str(probe), str(args.model), mode], env, fixtures(voice), args, describe)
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
    cli.add_argument("--archive", type=Path, help="match the original 136-margin onset archive")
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
            path = Path(directory) / "rt-asr-fresh"
            finals.link(path, args.cuda, *sources())
            run(path, args)
