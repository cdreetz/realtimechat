"""Compare adjacent baseline/candidate continuous_voice.py recordings.

Pass files as A B A B ... regardless of actual execution order. Report each
pair separately. Signed timing differences are candidate minus baseline.
"""
import argparse
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median


LATENCIES = ("final_to_token_ms", "final_to_pcm_ms")
WINDOWS = ("final_to_token", "final_to_pcm", "token_to_pcm")


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def millis(x):
    return type(x) in (int, float) and isfinite(x) and x >= 0


def stats(values):
    values = sorted(values)
    n = len(values)
    if not n:
        return {"n": 0}
    return dict(n=n, median=round(median(values), 2), p95=values[ceil(.95 * n) - 1], max=values[-1])


def counts(rows):
    speculative = sum(r["speculative_attempts"] for r in rows)
    reused = sum(r["plan_reused"] for r in rows)
    return dict(turns=len(rows), attempts=sum(r["planner_attempts"] for r in rows),
                speculative=speculative, reused=reused, discarded=speculative - reused)


def validate_turn(row, index, workers):
    block, slot = divmod(index - 1, 5)
    first, value = ("three", 6) if block % 2 else ("two", 4)
    prompt, expected, interrupt = [
        (first, value, None), ("follow", value + 1, None), ("two", 4, None),
        ("story", None, "pcm" if block % 2 else "token"), ("two", 4, None)
    ][slot]
    reason = f"turn {index}"
    check((row["turn"], row["prompt"], row["expected"], row["interrupt"]) ==
          (index, prompt, expected, interrupt), reason + " out of order or wrong fixture")
    check(row["hit"] is (None if interrupt else True)
          and row["interrupted_stream"] is bool(interrupt)
          and isinstance(row["heard"], str) and row["heard"].strip(), reason + " incomplete")
    for key in ("first_transcript_ms", "final_ms", "final_to_token_ms", "fixture_ms"):
        check(millis(row[key]), reason + " invalid " + key)
    if interrupt != "token":
        check(millis(row["final_to_pcm_ms"]) and millis(row["token_to_pcm_ms"])
              and abs(row["final_to_pcm_ms"] - row["final_to_token_ms"] -
                      row["token_to_pcm_ms"]) <= .02, reason + " inconsistent PCM timing")
    if not interrupt:
        check(millis(row["final_to_reply_ms"]), reason + " missing reply")
    starts, attempts = row["planner_starts_ms"], row["planner_attempts"]
    spec, final = row["speculative_attempts"], row["final_ms"]
    check(type(attempts) is int and type(spec) is int and 0 <= spec <= 2
          and attempts - spec in (0, 1) and isinstance(starts, list)
          and len(starts) == attempts > 0 and all(map(millis, starts))
          and starts == sorted(starts) and row["plan_reused"] is (attempts == spec)
          and all(t <= final for t in starts[:spec]) and all(t >= final for t in starts[spec:]),
          reason + " invalid planner attempts")
    windows = row["worker_overlap_ms"]
    for key in ("fixture", *WINDOWS):
        if interrupt == "token" and key.endswith("_pcm") and windows[key] is None:
            continue
        check(millis(windows[key]) and windows[key] <= row[key + "_ms"] + .01
              and (workers or windows[key] == 0), reason + " invalid worker timing")
    check(row["worker_overlap"] is (windows["fixture"] > 0), reason + " worker flag disagrees")


def validate(records):
    check(len(records) >= 3 and records[-1] == {"status": "passed"}, "missing passing status")
    rows, summary = records[:-2], records[-2]
    n = len(rows)
    check(summary["summary"] is True and summary["turns"] == n and n in range(20, 61, 5),
          "missing turns or summary")
    workers = summary["workers_enabled"]
    check(type(workers) is bool, "unknown workers mode")
    for index, row in enumerate(rows, 1):
        validate_turn(row, index, workers)
    ordinary = [r for r in rows if not r["interrupt"]]
    overlap = sum(r["worker_overlap"] for r in rows)
    waits = {k: sum(r["worker_overlap_ms"][k] > 0 for r in ordinary) for k in WINDOWS}
    check(summary["workers"] == (n // 5 if workers else 0) and bool(overlap) == workers
          and summary["worker_overlap_turns"] == overlap and summary["worker_wait_turns"] == waits,
          "inconsistent worker summary")
    for key, size in (("arithmetic", 3 * n // 5), ("context", n // 5), ("interrupted_streams", n // 5)):
        check(summary[key] == [size, size], "inconsistent " + key)
    for key, value in counts(ordinary).items():
        check(summary["planner"][key] == value, "inconsistent planner " + key)
    for key in (*LATENCIES, "token_to_pcm_ms", "final_to_reply_ms"):
        check(summary[key] == stats(r[key] for r in ordinary), "inconsistent " + key)
    return rows, summary


def load(path):
    try:
        with path.open(encoding="utf-8") as stream:
            return validate([json.loads(line) for line in stream if line.strip()])
    except (KeyError, TypeError, ValueError, OverflowError, OSError) as error:
        raise ValueError(f"{path}: invalid recording ({error})") from error


def describe(run):
    rows, summary = run
    ordinary = [r for r in rows if not r["interrupt"]]
    return dict(**{key: summary[key] for key in LATENCIES},
                planner_ordinary=counts(ordinary), planner_all=counts(rows),
                worker_wait_turns=summary["worker_wait_turns"],
                turn_11={key: rows[10][key] for key in LATENCIES})


def compare(baseline, candidate, order="unknown"):
    a, b = baseline[0], candidate[0]
    workers = baseline[1]["workers_enabled"]
    check(len(a) == len(b) and workers == candidate[1]["workers_enabled"],
          "paired recordings need the same length and worker mode")
    pairs = [(x, y) for x, y in zip(a, b) if not x["interrupt"]]
    same = [(x, y) for x, y in pairs if x["heard"] == y["heard"]]

    def differences(selected):
        return {key: stats(round(y[key] - x[key], 2) for x, y in selected) for key in LATENCIES}

    return dict(order=order, workers_enabled=workers, turns=len(a), ordinary=len(pairs),
                matched_heard=len(same), matched_heard_all=sum(x["heard"] == y["heard"] for x, y in zip(a, b)),
                changed_heard_turns=[x["turn"] for x, y in zip(a, b) if x["heard"] != y["heard"]],
                baseline=describe(baseline), candidate=describe(candidate),
                paired_delta=differences(pairs), matched_heard_delta=differences(same))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", nargs="+", type=Path, metavar="FILE")
    parser.add_argument("--order", help="actual run order per pair, e.g. AB,BA. A is baseline")
    args = parser.parse_args()
    files = args.recordings
    size = len(files) // 2
    orders = args.order.split(",") if args.order is not None else ["unknown"] * size
    if len(files) % 2 or len(orders) != size or set(orders) - {"AB", "BA", "unknown"}:
        parser.error("supply adjacent A B file pairs and one optional order label per pair")
    try:
        results = [dict(pair=i, baseline_file=a.name, candidate_file=b.name,
                        **compare(load(a), load(b), order))
                   for i, (a, b, order) in enumerate(zip(files[::2], files[1::2], orders), 1)]
    except ValueError as error:
        parser.error(str(error))
    for result in results:
        print(json.dumps(result, separators=(",", ":")))


if __name__ == "__main__":
    main()
