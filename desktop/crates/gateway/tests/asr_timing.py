"""Pair isolated, sequential remote_action.py trials with the numeric gateway trace.

From desktop/ run python3 crates/gateway/tests/asr_timing.py SERVER.jsonl CLIENT.jsonl
Only the synthetic single-segment test is supported. No recorded text is needed.
Append --report-unpaired to count trials where the client observed fewer
partials than the gateway sent. Such trials never contribute interval values.
"""
import json
import math
from pathlib import Path
import sys


class Invalid(Exception):
    """Only fixed descriptions and numeric trial positions go into errors."""


def check(condition, reason):
    if not condition:
        raise Invalid(reason)


def number(value):
    return type(value) in (int, float) and 0 <= value < 1e10 and math.isfinite(value)


COUNTS = ("socket segment pass partial samples new_samples eligible_samples lock_samples "
          "pending_samples pending_ms stale superseded blank done sent").split()
TIMES = ("first_pcm_ms last_pcm_ms max_gap_ms eligible_ms lock_ms spawn_ms queue_ms age_ms "
         "decode_ms join_ms send_ms end_ms").split()


def validate(row, trial, index, previous, partial):
    check(set(row) == set(COUNTS + TIMES) and all(number(x) for x in row.values())
          and all(type(row[k]) is int for k in COUNTS), "Invalid numeric gateway row.")
    check(row["socket"] == trial and row["segment"] == 1 and row["pass"] == index,
          "Missing pass or socket, concurrent traffic or multiple segments.")
    check(all(row[k] <= 1 for k in ("stale", "superseded", "blank", "done", "sent"))
          and row["sent"] == int(not (row["stale"] or row["superseded"])),
          "Inconsistent delivery flags.")
    check(row["samples"] == previous + row["new_samples"]
          and previous <= row["eligible_samples"] <= row["samples"] <= 25 * 24000
          and row["samples"] == row["eligible_samples"] + row["lock_samples"]
          and row["pending_ms"] == row["pending_samples"] // 24, "Inconsistent PCM counts.")
    check(row["first_pcm_ms"] <= row["last_pcm_ms"] <= row["end_ms"]
          and row["queue_ms"] >= max(row["lock_ms"], row["spawn_ms"]),
          "Inconsistent gateway timing.")
    visible = row["sent"] and not (row["done"] or row["blank"])
    check(row["partial"] == (partial + 1 if visible else 0), "Missing or shifted partial.")


def interval(rows, times, start, stop):
    a, b = rows[start], rows[stop]
    window = rows[start + 1:stop + 1]
    audio = (b["samples"] - a["samples"]) / 24
    arrival = b["last_pcm_ms"] - a["last_pcm_ms"]
    emitted = b["end_ms"] - a["end_ms"]
    elapsed = times[b["partial"] - 1] - times[a["partial"] - 1]
    # The four deltas sum to the observed gap without synchronizing clocks.
    return dict(elapsed_ms=round(elapsed, 3), audio_ms=round(audio, 3),
                ingress_drift_ms=round(arrival - audio, 3),
                gateway_delta_ms=round(emitted - arrival, 3),
                return_drift_ms=round(elapsed - emitted, 3),
                passes=len(window), blanks=sum(r["blank"] for r in window),
                withheld=sum(1 - r["sent"] for r in window),
                max_step_ms=max((r["new_samples"] / 24 for r in window), default=0),
                lock_audio_ms=sum(r["lock_samples"] for r in window) / 24,
                **{"max_" + k: max((r[k] for r in window), default=0)
                   for k in ("queue_ms", "decode_ms", "pending_ms", "age_ms")},
                max_input_gap_ms=max((r["max_gap_ms"] for r in window), default=0))


def pair(trial, rows, client, *, report_unpaired=False):
    times = client["partial_ms"]
    check(isinstance(times, list) and times and all(number(t) for t in times)
          and times == sorted(times) and times[0] == client["first_partial_ms"]
          and len(times) == client["partials"] and times[-1] <= client["final_ms"]
          and client["actions"] == 3 and "recovery_ready_ms" not in client,
          "Expected a complete single-connection preview trial.")
    visible = []
    previous = 0
    for index, row in enumerate(rows):
        validate(row, trial, index + 1, previous, len(visible))
        previous = row["samples"]
        check(row["done"] == int(index == len(rows) - 1), "Incomplete segment.")
        if row["partial"]:
            visible.append(index)
    check(rows and rows[-1]["sent"] and not rows[-1]["blank"], "Missing successful final.")
    check(len(visible) == len(times) or (report_unpaired and len(times) < len(visible)),
          f"Nonempty partial count mismatch, server {len(visible)}, client {len(times)}. "
          "Check suppression after local endpoint. No alignment inferred.")

    def marker(key):
        n = client[key + "_partial"]
        if n is None:
            check(client[key + "_ms"] is None, "Inconsistent absent marker.")
            return None
        check(type(n) is int and 1 <= n <= min(len(times), len(visible))
              and times[n - 1] == client[key + "_ms"],
              "Invalid client marker ordinal or timestamp.")
        return visible[n - 1]

    def point(i):
        if i is None:
            return None
        row = rows[i]
        return dict(partial=row["partial"], client_ms=times[row["partial"] - 1],
                    audio_ms=row["samples"] / 24, age_ms=row["age_ms"],
                    queue_ms=row["queue_ms"], decode_ms=row["decode_ms"])

    target = marker("first_calculator")
    conjunction = marker("first_calculator_and")
    check(conjunction is None or target is not None and target <= conjunction,
          "Conjunction precedes its target.")
    if report_unpaired and len(times) < len(visible):
        return dict(trial=trial, status="unpaired", server_partials=len(visible),
                    client_partials=len(times))
    return dict(trial=trial, partials=len(times), first=point(visible[0]), target=point(target),
                conjunction=point(conjunction), target_to_conjunction=None if conjunction is None
                else interval(rows, times, target, conjunction))


def compare(server, clients, *, report_unpaired=False):
    results = []
    rows = []
    for row in server:
        rows.append(row)
        if row["done"]:
            i = len(results)
            check(i < len(clients), "More gateway trials than client trials.")
            try:
                results.append(pair(i + 1, rows, clients[i], report_unpaired=report_unpaired))
            except Invalid as error:
                raise Invalid(f"Trial {i + 1}. {error}") from None
            rows = []
    check(not rows and results and len(results) == len(clients),
          "Incomplete gateway trace or unmatched trial count.")
    return results


def load(path):
    data = Path(path)
    check(data.is_file() and 0 < data.stat().st_size <= 32 * 1024 * 1024, "Bad trace size.")
    with data.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


if __name__ == "__main__":
    report = sys.argv[3:] == ["--report-unpaired"]
    if len(sys.argv) != 3 and not report:
        sys.exit(__doc__)
    try:
        for result in compare(load(sys.argv[1]), load(sys.argv[2]), report_unpaired=report):
            print(json.dumps(result, separators=(",", ":"), allow_nan=False))
    except Invalid as exc:
        sys.exit(str(exc))
    except (OSError, KeyError, ValueError, TypeError, AttributeError, RecursionError):
        sys.exit("Unreadable or malformed timing data.")
