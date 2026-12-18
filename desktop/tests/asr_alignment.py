"""Offline, fixed-deadline alignment of the very first Whisper partial.

From desktop/ on a provisioned build host and then the GPU host:
    python3 tests/asr_alignment.py --cuda --build-only /tmp/rt-asr-alignment
    python3 tests/asr_alignment.py --cuda --probe /tmp/rt-asr-alignment \
        --model "$RT_WHISPER_MODEL" --archive docs/correction-onsets-h200.jsonl

Negative shifts remove very quiet leading frames where safe. Positive
shifts prepend synthetic zeros. Both use exactly the original 600 ms
snapshot, resampler, context size, token budget and native Stop handling.
No later speech, phrase hints, second confirmation or real microphone.
Decode times are offline measurements, not capture or playback latencies.
Each arm uses a fresh in-memory engine without a host or planner.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import struct
import tempfile

import asr_finals as finals
import asr_onsets as onsets


SHIFTS = (0, -1, 1, -2, 2, -3, 3, -4, 4)
FRAME = 960


def sources():
    """Apply one guarded substitution to an ephemeral decoder copy only."""
    source = finals.ROOT / "crates/local-asr/src"
    native = (source / "native.rs").read_text()
    anchor = ".full(params, mono)"
    onset = Path(onsets.__file__).with_suffix(".rs").read_text()
    if (native.count(anchor) != 1 or "set_initial_prompt" in native
            or native.count("params.set_audio_ctx(") != 1 or native.count("params.set_max_tokens(") != 1
            or onset.count("fn first(") != 1):
        raise RuntimeError("Review the alignment probe against the changed decoder")
    # Apply after resampling to avoid changing FIR boundary conditions. This
    # also leaves mono.len() unchanged when deriving audio_ctx and max_tokens.
    native = native.replace(anchor, ".full(params, crate::aligned(mono).as_ref())")
    start = onset.index("fn first(")
    first = onset[start:onset.index("\n}\n", start) + 2]
    driver = Path(__file__).with_suffix(".rs").read_text()
    return native, "\n".join(((source / "lib.rs").read_text(), first, driver))


def file_digest(path):
    result = sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(part)
    return result.hexdigest()


def effective(snapshot, shift):
    """Independently check the Rust guard using the original 24 kHz PCM."""
    if shift >= 0:
        return shift
    for i, (value,) in enumerate(struct.iter_unpack("<h", snapshot)):
        if abs(value) > 48:
            return shift if i // (FRAME // 2) >= 4 - shift else 0
    return 0


def key(row):
    return row["voice"], row["case"], row["lead_ms"]


def archive(path):
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if "case" in row:
            if key(row) in result:
                raise ValueError("duplicate archived clip")
            result[key(row)] = row
    return result


def describe(case, result, args):
    from continuous_voice import require
    from score_voice import words

    a, b = result["bounds"]
    raw = case["raw"]
    require(0 <= a and b - a == 30 and b * FRAME <= len(raw), "unexpected first deadline")
    clip = raw[a * FRAME:b * FRAME]
    fields = {name: case[name] for name in ("voice", "case", "kind", "lead_ms", "pcm_sha256")}
    fields.update(snapshot_sha256=sha256(clip).hexdigest(), eligible_ms=b * 20 - case["lead_ms"])
    if args.reference is not None:
        old = args.reference.get(key(case))
        require(old and all(old[k] == v for k, v in fields.items()), "different archived PCM or deadline")
    expected = words(case["reference"])
    variants = {}
    for row in result["rows"]:
        shift = row["shift"]
        require(type(shift) is int and shift in SHIFTS and shift * 20 not in variants
                and type(row["actual"]) is int and row["actual"] == effective(clip, shift),
                "missing, duplicate or unsafe shift")
        require(type(row["stop"]) is bool and type(row["executed"]) is bool
                and type(row["us"]) is int and row["us"] > 0 and isinstance(row["preview"], list),
                "invalid observation")
        heard = words(row["text"])
        variants[shift * 20] = dict(
            actual_ms=row["actual"] * 20, decode_ms=row["us"] / 1000,
            prefix_words=len(heard) if heard == expected[:len(heard)] else 0,
            blank=not heard, stop=row["stop"], executed=row["executed"], preview=row["preview"])
    require(len(variants) == len(SHIFTS), "incomplete alignment comparison")
    return dict(**fields, variants=variants)


def summary(voice, rows, arm):
    from compare_continuous import stats

    paired = [(r, r["variants"][0], r["variants"][arm]) for r in rows]

    def cases(predicate):
        return [f"{r['case']}@{r['lead_ms']}" for r, b, c in paired if predicate(r["kind"], b, c)]

    stops = [c["decode_ms"] for r, _, c in paired if r["kind"] == "stop"]
    return dict(summary=True, voice=voice, shift_ms=arm, trials=len(rows),
                applied=sum(c["actual_ms"] == arm for _, _, c in paired),
                genuine_cases=len(stops), genuine_hits=sum(c["stop"] for r, _, c in paired if r["kind"] == "stop"),
                lost_stops=cases(lambda k, b, c: k == "stop" and b["stop"] and not c["stop"]),
                false_stops=cases(lambda k, b, c: k != "stop" and c["stop"]),
                new_false_stops=cases(lambda k, b, c: k != "stop" and not b["stop"] and c["stop"]),
                resolved=cases(lambda k, b, c: k != "stop" and b["stop"] and not c["stop"]
                               and c["actual_ms"] != 0 and c["prefix_words"] >= 2
                               and not c["preview"] and not c["executed"]),
                lost_prefixes=cases(lambda _, b, c: b["prefix_words"] > 0 and not c["prefix_words"]),
                blank=sum(c["blank"] for _, _, c in paired),
                changed_previews=cases(lambda _, b, c: b["preview"] != c["preview"]),
                executions=cases(lambda _, b, c: c["executed"]),
                unchanged_input_drift=cases(lambda _, b, c: not c["actual_ms"] and any(
                    b[k] != c[k] for k in ("stop", "prefix_words", "blank", "executed", "preview"))),
                decode_ms=stats(c["decode_ms"] for _, _, c in paired),
                stop_decode_ms=stats(stops),
                delta_ms=stats(round(c["decode_ms"] - b["decode_ms"], 3) for _, b, c in paired))


def run(probe, args):
    from continuous_voice import report, require

    mode = "cuda" if args.cuda else "cpu"
    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if args.cuda:
        env.update({k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH") if k in os.environ})
    args.reference = archive(args.archive) if args.archive else None
    report(experiment="first_partial_alignment", offline=True, backend=mode, capture_ms=600,
           shifts_ms=[s * 20 for s in SHIFTS], archive_checked=args.reference is not None,
           model_sha256=file_digest(args.model), probe_sha256=file_digest(probe))
    for voice in args.voice:
        cases = list(onsets.fixtures(voice, jitter=True))
        require(len(cases) == len(set(map(key, cases))) == 33 and sum(c["kind"] == "stop" for c in cases) == 20
                and not any(c["pinned"] is False for c in cases), "unexpected onset fixtures")
        rows = finals.stream_cases([str(probe), str(args.model), mode], env, cases, args, describe)
        for shift in SHIFTS:
            report(**summary(voice, rows, shift * 20))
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
    cli.add_argument("--archive", type=Path, help="require matching source and first-snapshot hashes")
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
            path = Path(directory) / "rt-asr-alignment"
            finals.link(path, args.cuda, *sources())
            run(path, args)
