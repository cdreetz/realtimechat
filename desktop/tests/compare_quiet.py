"""Offline comparison of adjacent hosted_voice.py recordings, in actual run order.

Pass two files per pair. One must use --voice-quiet-gate. Positive latency
deltas mean slower with the gate. First token is the helper marker and PCM is
the first actual packet, both from receipt of the final transcript. All
dialogue turns count, including wrong answers (6 corrected, 12 held-out).
Same-final pairs can still have different partials, history and response
lengths. Starts are client events,
not charges or proof of provider-side work. Only dialogue turns with one
winning request have an observable reuse outcome.

timing_by_turn separates dialogue, negative and revision turns. Interrupted
inputs have no final. A negative last_start_minus_final_ms means the last
observed attempt started before the final, even if it was later discarded.
Null means unavailable. The interval from token to PCM includes reply
buffering, synthesis and transport. It does not isolate any one service.

Exit 0 requires strict passes, 1 indicates quality misses in a complete pair,
2 indicates an incomplete or invalid pair. Never pool aborted prefixes.
"""
import argparse
import json
from pathlib import Path
import re

from compare_continuous import millis, stats
from compare_corrections import Invalid, LATENCY, check, digest, validate


FILES = ("helper_sha256", "gateway_sha256", "asr_sha256", "piper_sha256", "piper_config_sha256")
DIALOGUE = ("question", "follow")


def usage(rows):
    eligible = [r for r in rows if "plan_reused" in r]
    reused = [r for r in eligible if r["plan_reused"]]
    starts = sum(r["planner_attempts"] for r in eligible)
    early = sum(r["speculative_attempts"] for r in eligible)
    return dict(eligible=len(eligible), attempts=starts, speculative=early, final_starts=starts - early,
                reused=len(reused), discarded=early - len(reused),
                reused_turns=[r["turn"] for r in reused],
                reuse_lead_ms=stats(r["reuse_lead_ms"] for r in reused))


def check_starts(row):
    count, early = row["planner_attempts"], row["speculative_attempts"]
    starts, final = row["planner_starts_ms"], row["final_ms"]
    check(type(early) is int and type(count) is int and 0 <= early <= min(2, count)
          and isinstance(starts, list) and len(starts) == count
          and all(map(millis, starts)) and starts == sorted(starts)
          and (early == count if final is None else
               all(t <= final for t in starts[:early]) and all(t >= final for t in starts[early:])),
          "inconsistent planner starts")
    eligible = row["kind"] in DIALOGUE and bool(count) and not row["actions"]
    check(("plan_reused" in row) == eligible, "missing or ineligible reuse")
    if eligible:
        # With tools excluded, no post-final start means an in-flight
        # speculative plan survived. A similar partial alone proves nothing.
        reused = count == early
        lead = row["reuse_lead_ms"]
        check(count - early <= 1 and row["plan_reused"] is reused
              and (millis(lead) and abs(final - starts[-1] - lead) <= .02 if reused else lead is None),
              "inconsistent speculative reuse")


def action_evidence(row, seen):
    requests = row["requests"]
    for item in requests:
        check(type(item["id"]) is int and item["id"] > 0 and item["id"] not in seen
              and type(item["early"]) is bool and type(item["before_revision"]) is bool
              and re.fullmatch(r"describe_desktop|(?:open_app|focus_app|snap_window)\."
                               r"(?:browser|editor|calculator|terminal|notes|files)(?:\.(?:left|right|maximize))?",
                               item["label"])
              and (item["status"] == "done" or item["status"] == "cancelled" and item["early"])
              and millis(item["at_ms"]) and millis(item["terminal_ms"]) and item["at_ms"] <= item["terminal_ms"],
              "invalid action lifecycle")
        seen.add(item["id"])
    actions = [r["label"] for r in requests]
    done = [r["label"] for r in requests if r["status"] == "done"]
    cancelled = [r["label"] for r in requests if r["status"] == "cancelled"]
    check((actions, done, cancelled) == (row["actions"], row["completed_actions"], row["cancelled_actions"]),
          "action lifecycle mismatch")
    premature = any(r["before_revision"] and r["label"].startswith("snap_window.") for r in requests)
    exact = actions == done == row["expected"] and not premature
    check(not row["hit"] or exact, "incorrect dispatch graded as a hit")
    return dict(turn=row["turn"], expected=row["expected"], emitted=actions, done=done,
                cancelled=cancelled, premature_layout=premature, exact=exact)


def audit(records):
    header, rows, hashes, info = validate(records)
    gate = header["voice_quiet_gate_ms"]
    check(type(gate) is int and gate in (0, 100), "missing or invalid quiet gate")
    check(all(re.fullmatch("[a-f0-9]{64}", header[key]) for key in FILES), "missing artifact digest")
    actions, seen = [], set()
    for row in rows:
        check_starts(row)
        action = action_evidence(row, seen)
        if action["expected"] or action["emitted"]:
            actions.append(action)
    dialogue = usage(rows)
    if info["state"] in ("passed", "failed"):
        summary = records[-2]
        check(all(summary["planner"][key] == dialogue[key]
                  for key in ("eligible", "attempts", "reused", "discarded"))
              and summary["counts"]["completed_actions"] == sum(len(a["done"]) for a in actions)
              and summary["counts"]["cancelled_actions"] == sum(len(a["cancelled"]) for a in actions),
              "inconsistent action or planner summary")
    info.update(voice_quiet_gate_ms=gate, dialogue=dialogue, actions=actions,
                action_misses=[r["turn"] for r in actions if not r["exact"]],
                all_scored_starts=sum(r["planner_attempts"] for r in rows),
                all_scored_speculative=sum(r["speculative_attempts"] for r in rows))
    if info.get("aborted_turn") is not None:
        failure = next(item for item in records if "failed_turn" in item)
        info.update(aborted_requests=len(failure["requests"]),
                    aborted_cancellations=sum(r["status"] == "cancelled" for r in failure["requests"]))
    return header, rows, hashes, info


def matched(pairs):
    a, b = [x for x, _ in pairs], [y for _, y in pairs]

    def side(rows):
        return dict(**usage(rows), **{key: stats(row[key] for row in rows) for key in LATENCY})

    return dict(turns=[r["turn"] for r in a], baseline=side(a), gated=side(b),
                delta_ms={k: stats(round(y[k] - x[k], 2) for x, y in pairs) for k in LATENCY})


def timing_by_turn(pairs, grade):
    def side(row):
        starts = row["planner_starts_ms"]
        token, pcm = row.get("final_to_token_ms"), row.get("final_to_pcm_ms")
        check(all(t is None or millis(t) for t in (token, pcm)), "invalid turn timing")
        gap = None
        if token is not None and pcm is not None:
            check(pcm >= token, "audio before first token")
            gap = round(pcm - token, 2)
        return dict(hit=row[grade], plan_reused=row.get("plan_reused"),
                    last_start_minus_final_ms=round(starts[-1] - row["final_ms"], 2) if starts else None,
                    final_to_token_ms=token, token_to_pcm_ms=gap, final_to_pcm_ms=pcm)

    groups = dict(dialogue=[], negative=[], revision=[])
    for x, y in pairs:
        kind = x["kind"]
        if kind == "restart":
            continue
        a, b = side(x), side(y)
        delta = {k: round(b[k] - a[k], 2) if None not in (a[k], b[k]) else None
                 for k in ("last_start_minus_final_ms", "final_to_token_ms", "token_to_pcm_ms", "final_to_pcm_ms")}
        groups["dialogue" if kind in DIALOGUE else kind].append(
            dict(turn=x["turn"], kind=kind, same_final=x["heard"] == y["heard"],
                 baseline=a, gated=b, delta_ms=delta))
    return groups


def compare(first, second):
    h, rows, hashes, a = audit(first)
    other, candidates, other_hashes, b = audit(second)
    check(h["voice_quiet_gate_ms"] != other["voice_quiet_gate_ms"], "need both gate settings")
    check(h["profile"] == other["profile"], "different profiles")
    check(h["voice"] == other["voice"] and digest(h) == digest(other)
          and all(hashes[n] == other_hashes[n] for n in hashes.keys() & other_hashes.keys()), "different PCM")
    check(h["planner"] == other["planner"] and all(h[key] == other[key] for key in FILES),
          "different planner, binary or speech model")
    reverse = h["voice_quiet_gate_ms"] == 100
    if reverse:
        a, b, rows, candidates = b, a, candidates, rows
    pairs = list(zip(rows, candidates))
    complete = all(run["state"] in ("passed", "failed") for run in (a, b))
    grade = a["grade"]
    result = dict(order="BA" if reverse else "AB", profile=h["profile"], voice=h["voice"], pcm_sha256=digest(h),
                  baseline=a, gated=b, comparable=complete,
                  changed_finals=[x["turn"] for x, y in pairs if x["heard"] != y["heard"]],
                  changed_partial_sequences=[x["turn"] for x, y in pairs
                                             if [p[1] for p in x["partials"]] != [p[1] for p in y["partials"]]],
                  changed_grades=[x["turn"] for x, y in pairs if x[grade] != y[grade]],
                  same_ordered_actions=a["actions"] == b["actions"] if complete else None)
    if complete:
        dialogue = [(x, y) for x, y in pairs if x["kind"] in DIALOGUE]
        result["all_dialogue"] = matched(dialogue)
        result["same_final"] = matched([(x, y) for x, y in dialogue if x["heard"] == y["heard"]])
        result["timing_by_turn"] = timing_by_turn(pairs, grade)
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", type=Path, nargs="+")
    files = cli.parse_args().files
    if len(files) % 2:
        cli.error("supply adjacent baseline and candidate pairs")
    code = 0
    for index in range(0, len(files), 2):
        try:
            out = compare(*([json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                            for path in files[index:index + 2]))
        except (KeyError, IndexError, AttributeError, TypeError, ValueError, OSError, OverflowError) as exc:
            out = dict(comparable=False, status="invalid",
                       reason=str(exc) if isinstance(exc, Invalid) else "invalid or unreadable recording")
        print(json.dumps(dict(pair=index // 2 + 1, **out), allow_nan=False))
        if not out["comparable"]:
            code = 2
        elif any(out[k]["state"] != "passed" for k in ("baseline", "gated")):
            code = max(code, 1)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
