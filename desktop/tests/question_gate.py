"""Replay synthetic private-service ASR traces without a provider or desktop.

From desktop/ using the original espeak-ng, sox and speech test Python environment:
    cargo build --locked --release -p rt-engine --example question_gate
    python3 tests/question_gate.py > /tmp/question-gate.jsonl

Phase 0 and ranges cover 16 possible timer alignments of the same recording.
lead_ms is the head start of exact-text reused plans, zero on misses. This
simulation cannot measure provider queueing, cancellation, audio latency or
accuracy. It resets VAD per clip and sends 20 ms frames on an ideal clock.
The saved partials and final are timed from the client. Capture jitter,
transport and initial noise estimates can differ from the real session.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import corrected_voice
import heldout_voice
from continuous_voice import FRAME, Check, report, require


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = {
    "qwen": ("planner-hosted-espeak-qwen", corrected_voice.CASES),
    "oss": ("planner-hosted-espeak-oss", corrected_voice.CASES),
    "wide": ("correction-wide-h200-espeak", heldout_voice.CASES),
}


def load(sample, cache):
    name, cases = SAMPLES[sample]
    path = ROOT / "docs" / (name + ".jsonl")
    require(path.stat().st_size <= 2_000_000, "oversized recording")
    header, *data = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [r for r in data if "turn" in r]
    require(header["voice"] == "espeak" and header["fixtures"] == len(cases) == len(rows)
            and data[-2].get("summary") and data[-2]["turns"] == len(rows),
            "unexpected or incomplete recording")
    if cases not in cache:
        cache[cases] = [b"".join(heldout_voice.synthesize(c)[0]) for c in cases]
    clips = cache[cases]
    for i, (r, case, pcm) in enumerate(zip(rows, cases, clips), 1):
        require(r["turn"] == i and r["kind"] == case.kind
                and r["reference"] == case.text.replace("|", " "), "fixture drift")
        require(sha256(pcm).hexdigest() == r["pcm_sha256"],
                f"{sample} turn {i}: PCM mismatch, check eSpeak and SoX versions")
    digest = sha256(b"".join(clips)).hexdigest()
    require(digest == header["pcm_sha256"], "session PCM mismatch")
    return rows, clips, digest


def simulate(binary, row, pcm, quiet_ms=160, any_ending=False):
    parts = [[int(at), text] for at, text in row["partials"]]
    last_frame = (len(pcm) // FRAME - 1) * 20
    if row["kind"] == "restart":
        require(not row["heard"] and row["final_ms"] is None, "unexpected restart final")
        # Explicit Stop is issued immediately after the last fixture frame.
        heard, terminal = None, last_frame
    else:
        heard, = row["heard"]
        terminal = int(row["final_ms"])
    require(all(0 <= at <= terminal and isinstance(text, str) for at, text in parts),
            "partial outside fixture")
    line = json.dumps(dict(partials=parts, heard=heard, terminal=terminal,
                           quiet_ms=quiet_ms, any_ending=any_ending)).encode() + b"\n"
    result = json.loads(subprocess.check_output([binary], input=line + pcm, timeout=5))
    end = result["end_ms"]
    if heard is None:
        aligned = end is None
    else:
        aligned = end is not None and last_frame <= end <= terminal
    pairs = result.pop("pairs")
    require(len(pairs) == 16 and result["quiet_ms"] == quiet_ms
            and result.get("any_ending", False) is any_ending, "unexpected replay policy")
    if row["kind"] in ("question", "follow"):
        require(all(p["rounds"] == 1 for p in pairs), "missing conversational plan")
    # Diagnostic ceiling only. Never feed future exact-match information to
    # the scheduler. A matching earlier partial followed by a revision is stale.
    exact = 0
    for at, text in reversed(parts):
        if heard is None or text.strip() != heard.strip():
            break
        exact = terminal - at
    return dict(**result, aligned=aligned, exact_suffix_ms=exact, terminal_ms=terminal,
                last_frame_ms=last_frame, pairs=pairs)


def span(numbers):
    values = list(numbers)
    return [min(values), max(values)]


def metrics(pairs):
    def aggregate(arm):
        runs = [p[arm] for p in pairs]
        reuse = sum(r["reuse"] for r in runs)
        return dict(attempts=sum(r["attempts"] for r in runs), reused=reuse,
                    discarded=sum(len(r["starts_ms"]) for r in runs) - reuse,
                    lead_ms=sum(r["lead_ms"] for r in runs))

    base, gate = aggregate("base"), aggregate("gate")
    changes = [p["gate"]["lead_ms"] - p["base"]["lead_ms"] for p in pairs]
    delta = dict(attempts=gate["attempts"] - base["attempts"], lead_ms=sum(changes),
                 reused=gate["reused"] - base["reused"],
                 gained=sum(p["gate"]["reuse"] > p["base"]["reuse"] for p in pairs),
                 lost=sum(p["gate"]["reuse"] < p["base"]["reuse"] for p in pairs),
                 later=sum(d < 0 and p["gate"]["reuse"] for d, p in zip(changes, pairs)),
                 worst_loss_ms=max(0, -min(changes)))
    return dict(base=base, gate=gate, delta=delta)


def summarize(sample, rows, group):
    phases = [metrics([r["pairs"][index] for r in rows]) for index in range(16)]
    ranges = {k: span(p["delta"][k] for p in phases) for k in phases[0]["delta"]}
    observed = dict(attempts=sum(r["observed_attempts"] for r in rows))
    if group == "dialogue":
        observed.update(reused=sum(r["observed_reuse"] for r in rows),
                        lead_ms=round(sum(r["observed_lead_ms"] or 0 for r in rows), 2))
    report(summary=True, sample=sample, group=group, turns=len(rows), observed=observed,
           inconclusive=[r["turn"] for r in rows if not r["aligned"]],
           phase0=phases[0], delta_ranges=ranges)


def run(binary, samples, quiet_ms=160, any_ending=False):
    cache = {}
    # Validate every clip before reporting any scores.
    recordings = [(s, *load(s, cache)) for s in samples]
    inconclusive = 0
    for sample, rows, clips, digest in recordings:
        report(sample=sample, pcm_sha256=digest, hash_matches=len(rows), simulated=True)
        groups = {"dialogue": [], "other": []}
        for row, pcm in zip(rows, clips):
            sim = simulate(binary, row, pcm, quiet_ms, any_ending)
            pairs = sim.pop("pairs")
            sim.update(sample=sample, turn=row["turn"], kind=row["kind"],
                       observed_attempts=row["planner_attempts"], observed_reuse=row.get("plan_reused"),
                       observed_lead_ms=row.get("reuse_lead_ms"), phase0=pairs[0],
                       lead_ranges={k: span(p[k]["lead_ms"] for p in pairs) for k in ("base", "gate")})
            report(**sim)
            inconclusive += int(not sim["aligned"])
            key = "dialogue" if row["kind"] in ("question", "follow") else "other"
            groups[key].append(dict(**sim, pairs=pairs))
        for key, group in groups.items():
            summarize(sample, group, key)
    report(status="inconclusive" if inconclusive else "completed", unaligned=inconclusive)
    return int(bool(inconclusive))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--binary", type=Path, default=ROOT / "target/release/examples/question_gate")
    cli.add_argument("--sample", nargs="+", choices=SAMPLES, default=list(SAMPLES))
    cli.add_argument("--quiet-ms", type=int, choices=range(20, 421, 20), default=160)
    cli.add_argument("--any-ending", action="store_true",
                     help="Also allow the reserved attempt on text without a question mark")
    args = cli.parse_args()
    try:
        raise SystemExit(run(args.binary.resolve(strict=True), args.sample, args.quiet_ms, args.any_ending))
    except Exception as exc:
        report(status="failed", reason=str(exc) if isinstance(exc, Check) else type(exc).__name__)
        raise SystemExit(2) from None
