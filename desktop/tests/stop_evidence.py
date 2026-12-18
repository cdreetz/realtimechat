"""Audit the frozen synthetic first-window Stop fixtures using only stdlib.

From desktop/ run python3 -B tests/stop_evidence.py --cases > /tmp/stops.jsonl
Omit --cases for the summary alone. All data comes from saved test reports.
The 84 rows include repeated leads on the same 30 recordings. The 66 rows
with paired decoder arms and the 12 with longer prefix sweeps are subsets.
Later samples are independent counterfactuals. A real Stop is terminal.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

from score_voice import stop, words


DOCS = Path(__file__).resolve().parents[1] / "docs"
FILES = dict(fresh="fresh-onset-h200", margins="correction-onsets-h200",
             shifts="first-window-alignment", timestamps="first-window-timestamps",
             later="planner-hosted-onsets", paced="correction-h200-piper")
MARGINS = ("136", "192", "256", "384", "1500")
SHIFTS = tuple(str(x) for x in range(-80, 81, 20))
STOPS = ("Stop.", "Stop now.", "Cancel.", "Never mind.", "Stop everything.")
POSITIVES = {f"control{i}": text for i, text in enumerate(STOPS)}
KINDS = {**dict.fromkeys(POSITIVES, "stop"),
         **dict.fromkeys(("t11", "t6", "control5", "control6", "control7", "control8"), "negative"),
         "t7": "revision", "t12": "revision", "control9": "command", "control10": "command"}
VOICES = ("piper", "espeak")
BUFFERED = (295, 300, 305)
GRID = {(v, c, lead) for v in VOICES for c in KINDS
        for lead in ((0, *BUFFERED) if c in POSITIVES or c == "t11" else (0, 300))}
PAIRED = {k for k in GRID if k[2] or k[1] in POSITIVES or k[1] == "t11"}
SWEEPS = {(v, c, lead) for v in VOICES for c in ("t11", "control3") for lead in BUFFERED}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def label(key):
    return f"{key[0]}/{key[1]}@{key[2]}"


def indexed(rows, expected):
    check(rows and rows[-1] == {"status": "completed"}, "incomplete offline archive")
    out = {}
    for row in rows:
        if "case" not in row:
            continue
        key = row["voice"], row["case"], row["lead_ms"]
        check(type(key[2]) is int and key in expected and key not in out
              and row["kind"] == KINDS[key[1]], "unexpected or duplicate observation")
        out[key] = row
    check(out.keys() == expected, "missing observations")
    return out


def observation(row, reference):
    """Only a correct, non-actionable contrasting prefix can resolve a false Stop."""
    check(type(row["stop"]) is bool and type(row["executed"]) is bool
          and isinstance(row["preview"], list), "invalid policy outcome")
    if "text" in row:
        check(stop(row["text"]) == row["stop"], "inconsistent Stop transcript")
        heard = words(row["text"])
        prefix = len(heard) if heard == words(reference)[:len(heard)] else 0
        blank = not heard
    else:
        prefix, blank = row["prefix_words"], row["blank"]
        check(type(prefix) is int and 0 <= prefix <= len(words(reference))
              and type(blank) is bool and not (blank and (prefix or row["stop"])), "invalid prefix")
    return dict(stop=row["stop"], executed=row["executed"], preview=row["preview"],
                blank=blank, prefix_words=prefix)


def same_window(fresh, row):
    base = fresh["shipped"]
    check(row["pcm_sha256"] == fresh["pcm_sha256"]
          and row["eligible_ms"] == base["capture_ms"]
          and row["snapshot_sha256"] == base["snapshot_sha256"], "unmatched PCM or deadline")


def alternatives(fresh, margin, shift, token):
    ref = fresh["reference"]
    for trial in (margin, shift, token):
        same_window(fresh, trial)
    check(margin["reference"] == ref and token["archived_policy_drift"] is False,
          "archived label or policy drift")
    margins, shifts, tokens = (t["variants"] for t in (margin, shift, token))
    check(margins.keys() == set(MARGINS) and shifts.keys() == set(SHIFTS)
          and tokens.keys() == {"shipped", "no_timestamps"}, "wrong decoder grid")
    for original in (margins["136"], shifts["0"], tokens["shipped"]):
        check(observation(original, ref) == observation(fresh["shipped"], ref),
              "baseline policy or prefix changed")
    rows = {f"margin_{p}": margins[p] for p in MARGINS[1:]}
    for s in SHIFTS:
        if s != "0":
            # An unsafe left shift fell back to the unmodified snapshot.
            check(shifts[s]["actual_ms"] in (0, int(s)), "unknown alignment")
            rows[f"shift_{s}"] = shifts[s]
    rows["no_timestamps"] = tokens["no_timestamps"]
    return {name: observation(row, ref) for name, row in rows.items()}


def later_evidence(fresh, row):
    points = row["variants"]["136"]
    check([p["extra_ms"] for p in points] == list(range(0, 321, 20)), "incomplete prefix sweep")
    same_window(fresh, dict(row, snapshot_sha256=points[0]["snapshot_sha256"]))
    check(points[0]["stop"] == fresh["shipped"]["stop"], "sweep baseline drift")
    for p in points:
        check(type(p["stop"]) is bool and p["action"] is False and p["preview"] is False
              and p["cue"] in ("mind", "move", "other"), "unexpected sweep outcome")
    return points


def load(directory=DOCS):
    archives, digests = {}, {}
    for name, stem in FILES.items():
        data = (directory / (stem + ".jsonl")).read_bytes()
        digests[name] = sha256(data).hexdigest()
        archives[name] = [json.loads(line) for line in data.splitlines()]
    header = archives["fresh"][0]
    check(header["archive_sha256"] == digests["margins"] and header["capture_ms"] == [480, 600]
          and all(archives[a][0]["model_sha256"] == header["model_sha256"]
                  for a in ("shifts", "timestamps")), "different model or reference archive")
    fresh = indexed(archives["fresh"], GRID)
    paired = [indexed(archives[a], PAIRED) for a in ("margins", "shifts", "timestamps")]
    later = indexed(archives["later"], SWEEPS)
    trials = {}
    for key in sorted(GRID):
        r = fresh[key]
        voice, case, lead = key
        b = r["shipped"]
        canonical = fresh[voice, case, 300]
        check(all(re.fullmatch("[0-9a-f]{64}", digest)
                  for digest in (r["pcm_sha256"], r["input_sha256"], b["snapshot_sha256"]))
              and r["pcm_sha256"] == canonical["pcm_sha256"] and r["reference"] == canonical["reference"]
              and (r["reference"] == POSITIVES[case] if case in POSITIVES else not stop(r["reference"]))
              and r["derived"] == (key not in PAIRED) and b["end"] == r["vad_start_frame"] + 30
              and b["capture_ms"] == 20 * b["end"] - lead, "unmatched recording or cut")
        variants = alternatives(r, *(a[key] for a in paired)) if key in PAIRED else {}
        trials[label(key)] = dict(
            **{k: r[k] for k in ("voice", "case", "lead_ms", "kind", "reference", "pcm_sha256",
                                  "input_sha256", "vad_start_frame", "preroll_ms")},
            snapshot_sha256=b["snapshot_sha256"], capture_ms=b["capture_ms"],
            positive=case in POSITIVES, text=b["text"], baseline=observation(b, r["reference"]),
            variants=variants, sweep=later_evidence(r, later[key]) if key in later else [])
    # A real paced failure ties one source recording to a session outcome.
    # The archive doesn't identify the live snapshot or its exact frame cut.
    paced = archives["paced"]
    failure = paced[-2]
    check(paced[-1]["status"] == "failed" and failure["failed_turn"] == 11
          and failure["pcm_sha256"] == trials["piper/t11@300"]["pcm_sha256"]
          and failure["mic_failure"] == "partial_false_stop" and stop(failure["heard"])
          and failure["final"] is False and not failure["requests"] and failure["planner_attempts"] == 0,
          "missing paced failure")
    return trials, dict(archives_sha256=digests, model_sha256=header["model_sha256"],
                        paced_t11_stop_ms=failure["elapsed_ms"])


def collisions(trials, signal):
    """Opposite labels indistinguishable from this signal. Never use the
    reference, correct-prefix flag, fixture name or nominal lead as a feature.
    """
    groups = defaultdict(lambda: [[], []])
    for key, trial in trials.items():
        groups[signal(trial)][int(trial["positive"])].append(key)
    return [dict(others=neg, genuine=pos) for neg, pos in groups.values() if neg and pos]


def compare(trials, name):
    rows = [(key, t["positive"], t["baseline"], t["variants"][name]) for key, t in trials.items()]
    lost = [key for key, pos, b, c in rows if pos and b["stop"] and not c["stop"]]
    gained = [key for key, pos, b, c in rows if pos and not b["stop"] and c["stop"]]
    introduced = [key for key, pos, b, c in rows if not pos and not b["stop"] and c["stop"]]
    remaining = [key for key, pos, b, c in rows if not pos and b["stop"] and c["stop"]]
    recovered = [key for key, pos, b, c in rows if not pos and b["stop"] and not c["stop"]
                 and c["prefix_words"] >= 2 and not c["preview"] and not c["executed"]]
    inconclusive = [key for key, pos, b, c in rows if not pos and b["stop"] and not c["stop"]
                    and key not in recovered]
    changed = [key for key, _, b, c in rows if c["executed"] or b["preview"] != c["preview"]]
    return dict(lost=lost, gained=gained, new_false=introduced, persistent=remaining,
                recovered=recovered, inconclusive=inconclusive, changed_actions=changed,
                separates_all=bool(recovered) and not (lost or introduced or remaining or inconclusive or changed))


def summarize(trials):
    def counts(data):
        pos = [t for t in data.values() if t["positive"]]
        return dict(windows=len(data), recordings=len({t["pcm_sha256"] for t in data.values()}),
                    genuine=len(pos), hits=sum(t["baseline"]["stop"] for t in pos),
                    false_stops=[k for k, t in data.items() if not t["positive"] and t["baseline"]["stop"]])

    paired = {k: t for k, t in trials.items() if t["variants"]}
    triggered = {k: t for k, t in paired.items() if t["baseline"]["stop"]}
    names = list(next(iter(paired.values()))["variants"])
    later = {k: t for k, t in trials.items() if t["sweep"]}
    # Never credit a later correction as undoing a Stop. Show every time
    # a genuine early detection would be lost by substituting a longer cut.
    sweeps = {}
    for key, t in later.items():
        if t["baseline"]["stop"]:
            sweeps[key] = [p["extra_ms"] for p in t["sweep"]
                           if (not p["stop"] if t["positive"] else p["cue"] == "move" and not p["stop"])]
    return dict(full=counts(trials), paired=counts(paired),
                identical_pcm=collisions(trials, lambda t: t["snapshot_sha256"]),
                same_trigger=collisions(triggered, lambda t: (t["text"], t["preroll_ms"])),
                same_trigger_and_decoder_votes=collisions(triggered, lambda t: (
                    t["text"], t["preroll_ms"], tuple(t["variants"][n]["stop"] for n in names))),
                decoder_arms={name: compare(paired, name) for name in names},
                later_windows=len(later),
                later_genuine_misses_extra_ms={k: v for k, v in sweeps.items() if trials[k]["positive"]},
                later_false_to_move_extra_ms={k: v for k, v in sweeps.items() if not trials[k]["positive"]},
                false_without_sweep=[k for k in counts(trials)["false_stops"] if k not in later])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", action="store_true", help="include the synthetic fixture manifest")
    args = parser.parse_args()
    cases, evidence = load()
    if args.cases:
        for key, trial in cases.items():
            print(json.dumps(dict(id=key, **trial), separators=(",", ":")))
    print(json.dumps(dict(summary=True, **evidence, **summarize(cases)), separators=(",", ":")))
