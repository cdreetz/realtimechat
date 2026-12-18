"""Score paced voice_profiles.py JSONL recordings without running any models."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re


def words(text):
    return re.findall(r"\w+", text.casefold())


def stop(text):
    # Match only a standalone interruption recognized by the speech engine.
    return text.strip().rstrip(".!?,").strip().lower() in {
        "cancel", "stop", "stop now", "stop everything", "never mind", "nevermind"
    }


def subsequence(short, long):
    remaining = iter(long)
    return all(item in remaining for item in short)


def classify(row):
    expected, actual = row["expected"], row["actions"]
    heard, parts = row["heard"], row["partials"]
    intent = "command" if expected else "stop" if stop(row["reference"]) else "negative"
    if not heard:
        transcript = "partial_stop" if parts and stop(parts[-1][1]) else "missing"
    elif len(heard) > 1:
        transcript = "multiple"
    elif not words(heard[0]):
        transcript = "empty"
    else:
        transcript = "exact" if words(row["reference"]) == words(heard[0]) else "different"

    final = transcript in ("exact", "different")
    interrupted = transcript == "partial_stop" or (final and stop(heard[0]))
    if not expected:
        if actual:
            outcome = "false_positive"
        elif intent == "stop":
            outcome = "stopped" if interrupted else "stop_miss"
        elif interrupted:
            outcome = "false_stop"
        else:
            outcome = "quiet" if final else "unconfirmed"
    elif not actual:
        outcome = "miss"
    elif actual == expected:
        outcome = "complete" if final and not interrupted else "unconfirmed"
    elif subsequence(actual, expected):
        outcome = "incomplete"
    elif subsequence(expected, actual):
        outcome = "additional"
    else:
        outcome = "incorrect"
    return intent, outcome, transcript


def validate(row):
    for field in ("heard", "expected", "actions"):
        if not isinstance(row[field], list) or not all(isinstance(x, str) for x in row[field]):
            raise ValueError(f"expected string list in {field}")
    if not words(row["reference"]) or any(not x.strip() for x in row["actions"] + row["expected"]):
        raise ValueError("empty reference or action")
    if type(row["early"]) is not bool or (row["early"] and not row["actions"]):
        raise ValueError("invalid early action flag")
    if not isinstance(row["partials"], list):
        raise ValueError("expected partials list")
    previous = -1
    for ms, text in row["partials"]:
        if type(ms) is not int or ms < max(previous, 0) or not isinstance(text, str):
            raise ValueError("invalid or out-of-order partial")
        previous = ms
    for field in ("first_action_ms", "final_ms"):
        if field in row and (type(row[field]) is not int or row[field] < 0):
            raise ValueError(f"invalid {field}")
    if "final_ms" in row and len(row["heard"]) == 1 and previous > row["final_ms"]:
        raise ValueError("partial after single final")


def read(path):
    """Validate profile boundaries and ignore the old harness's outcome totals."""
    rows, profiles = {}, {}
    profile = None
    remaining = 0
    with path.open(encoding="utf-8") as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
                if "voice" in item:
                    if remaining:
                        raise ValueError(f"previous profile missing {remaining} rows")
                    voice, snr = item["voice"], item["snr_db"]
                    profile = (voice, "clean" if snr is None else f"{snr}dB")
                    remaining = item["count"]
                    if profile in profiles or type(remaining) is not int or remaining <= 0:
                        raise ValueError("duplicate profile or invalid count")
                    if not re.fullmatch("[a-f0-9]{64}", item["sha256"]):
                        raise ValueError("invalid PCM digest")
                    profiles[profile] = item
                elif "cases" in item:
                    if profile is None or remaining or item["cases"] != profiles[profile]["count"]:
                        raise ValueError("profile and summary counts disagree")
                    profile = None
                else:
                    if not remaining:
                        raise ValueError("case without profile or too many cases")
                    validate(item)
                    key = (*profile, profiles[profile]["count"] - remaining)
                    intent, outcome, transcript = classify(item)
                    rows[key] = dict(item, line=line, intent=intent, outcome=outcome,
                                     transcript=transcript)
                    remaining -= 1
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f"{path}:{line}: {exc}") from exc
    if remaining or not rows:
        raise ValueError(f"{path}: incomplete recording ({remaining} rows outstanding)")
    return profiles, rows


def distribution(values):
    values = sorted(values)
    n = len(values)
    return {"n": n, **{f"p{p}": values[(n * p + 99) // 100 - 1] if n else None
                       for p in (50, 95)}}


def timings(rows):
    samples = defaultdict(list)
    for row in rows:
        if row["outcome"] != "complete":
            continue
        action, final = row.get("first_action_ms"), row.get("final_ms")
        first = next((ms for ms, text in row["partials"] if words(text)), final)
        for label, value in (("first_words", first), ("first_action", action), ("final", final)):
            if value is not None:
                samples[label].append(value)
        if action is not None and first is not None:
            samples["words_to_action"].append(action - first)
        if action is not None and final is not None:
            if row["early"]:
                samples["early_lead"].append(final - action)
            else:
                samples["after_final"].append(action - final)
    return {label: distribution(samples[label]) for label in
            ("first_words", "first_action", "final", "words_to_action", "early_lead", "after_final")}


FIELDS = (
    "cases command complete incomplete miss incorrect additional unconfirmed "
    "negative quiet false_positive false_stop stop stopped stop_miss "
    "early early_complete requested_actions missing_actions unexpected_actions "
    "exact different partial_stop missing empty multiple"
).split()


def summarize(rows):
    counts = Counter(dict.fromkeys(FIELDS, 0))
    for row in rows:
        counts.update(("cases", row["intent"], row["outcome"], row["transcript"]))
        expected, actual = Counter(row["expected"]), Counter(row["actions"])
        counts["requested_actions"] += sum(expected.values())
        counts["missing_actions"] += sum((expected - actual).values())
        counts["unexpected_actions"] += sum((actual - expected).values())
        if row["early"]:
            counts["early"] += 1
            counts["early_complete"] += row["outcome"] == "complete"
    return dict(counts=counts, timings_ms=timings(rows))


def report(profiles, rows):
    groups = defaultdict(list)
    issues = []
    for (voice, noise, _), row in rows.items():
        for key in ("all", voice, noise, f"{voice} {noise}"):
            groups[key].append(row)
        if (row["outcome"] not in ("complete", "quiet", "stopped") or
                row["transcript"] not in ("exact", "partial_stop")):
            fields = ("line", "reference", "heard", "expected", "actions", "early",
                      "outcome", "transcript")
            issues.append({key: row[key] for key in fields})
    return dict(profiles=list(profiles.values()), issues=issues,
                groups={key: summarize(groups[key]) for key in sorted(groups)})


def compare(before, after):
    old_profiles, old = before
    new_profiles, new = after
    if old.keys() != new.keys() or any(
            profile["sha256"] != new_profiles[key]["sha256"]
            for key, profile in old_profiles.items()):
        raise ValueError("comparison requires identical profiles and PCM digests")
    matched = []
    transitions = Counter()
    for key, row in old.items():
        other = new[key]
        if any(row[k] != other[k] for k in ("reference", "expected")):
            raise ValueError(f"different ordered case or expectations at {key}")
        if row["outcome"] != other["outcome"]:
            transitions[f'{row["outcome"]} -> {other["outcome"]}'] += 1
        if row["outcome"] == other["outcome"] == "complete":
            matched.append(key)
    return dict(changed_outcomes=transitions, both_complete=len(matched),
                baseline_ms=timings(old[k] for k in matched),
                candidate_ms=timings(new[k] for k in matched))


def display_times(label, metrics):
    print(label, "  ".join(
        f'{key}={m["p50"]}/{m["p95"]} (n={m["n"]})' if m["n"] else f"{key}=— (n=0)"
        for key, m in metrics.items()))


def display(path, result):
    print(f"\n{path}  [preview requests, no host execution]")
    print("Profile | complete/commands | incomplete miss incorrect additional | "
          "quiet/negatives false_positive false_stop | stops/expected | unconfirmed")
    for group, summary in result["groups"].items():
        print((group + " | {complete}/{command} | {incomplete} {miss} {incorrect} {additional} "
               "| {quiet}/{negative} {false_positive} {false_stop} | {stopped}/{stop} "
               "| {unconfirmed}").format_map(summary["counts"]))
    totals = result["groups"]["all"]
    print("All counts", " ".join(f"{key}={value}" for key, value in totals["counts"].items()))
    display_times("Complete commands, ms p50/p95", totals["timings_ms"])
    for issue in result["issues"]:
        print("Review", json.dumps(issue, ensure_ascii=False))


def self_test():
    base = dict(reference="Open A and B", expected=["a", "b"], heard=["Open A and B."],
                partials=[[200, ""], [300, "Open"]], first_action_ms=500, final_ms=700,
                actions=["a", "b"], early=True)
    for outcome, changes in [
        ("complete", {}), ("miss", dict(actions=[], early=False)),
        ("incomplete", dict(actions=["b"])), ("incorrect", dict(actions=["b", "a"])),
        ("incorrect", dict(actions=["a", "c"])), ("additional", dict(actions=["a", "a", "b"])),
        ("unconfirmed", dict(heard=[])), ("unconfirmed", dict(heard=[""])),
        ("unconfirmed", dict(heard=["Open", "A and B"])), ("false_positive", dict(expected=[])),
    ]:
        assert classify(dict(base, **changes))[1] == outcome
    cancel = dict(base, reference="Cancel.", heard=[], expected=[], actions=[],
                  early=False, partials=[[820, "Cancel"]])
    assert classify(cancel) == ("stop", "stopped", "partial_stop")
    assert classify(dict(cancel, partials=[[820, "Cancelled"]]))[1] == "stop_miss"
    assert classify(dict(cancel, reference="Don't cancel"))[1] == "false_stop"
    assert classify(dict(cancel, heard=["Castle."]))[1] == "stop_miss"
    assert distribution(range(1, 21)) == dict(n=20, p50=10, p95=19)
    summary = summarize([dict(base, intent="command", outcome="complete", transcript="exact"),
                         dict(base, intent="command", outcome="incomplete", transcript="different",
                              actions=["a"], first_action_ms=1)])
    assert summary["counts"]["missing_actions"] == 1
    assert summary["timings_ms"]["first_words"]["p50"] == 300
    assert summary["timings_ms"]["first_action"] == dict(n=1, p50=500, p95=500)
    assert summary["timings_ms"]["early_lead"]["p95"] == 200
    print("Scoring checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", nargs="?", type=Path)
    parser.add_argument("--compare", type=Path, help="candidate with the same audio and prompts")
    parser.add_argument("--json", action="store_true", help="include timings for every profile")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        if not __debug__:
            parser.error("self-test requires Python assertions")
        self_test()
        return
    if not args.recording:
        parser.error("provide a recording or --self-test")
    try:
        baseline = read(args.recording)
        output = {"baseline": report(*baseline)}
        if args.compare:
            candidate = read(args.compare)
            output["paired"] = compare(baseline, candidate)
            output["candidate"] = report(*candidate)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(output, sort_keys=True))
        return
    display(args.recording, output["baseline"])
    if args.compare:
        display(args.compare, output["candidate"])
        paired = output["paired"]
        print("Changed outcomes", json.dumps(paired["changed_outcomes"], sort_keys=True))
        print(f'Complete in both recordings, n={paired["both_complete"]}, ms p50/p95')
        display_times("Baseline", paired["baseline_ms"])
        display_times("Candidate", paired["candidate_ms"])


if __name__ == "__main__":
    main()
