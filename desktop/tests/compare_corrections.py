"""Offline comparison of two hosted_voice.py JSONL recordings.

Exit 0 requires two complete strict passes. Exit 1 means complete recordings
with quality misses. Exit 2 means an aborted, incomplete or invalid comparison.
Timings cover all scored question/follow-up turns including misses. Deltas are
B minus A at the helper socket, in milliseconds, only for complete profiles.
Matching final text does not guarantee identical prior conversation history.
The original 21-turn profile uses heldout_voice.py's dependent hit grade.
Only the corrected profile adds ordered-cue grading.
"""
import argparse
import json
from pathlib import Path
import re

from compare_continuous import millis, stats
from corrected_voice import CASES
from heldout_voice import CASES as HELDOUT
from score_voice import classify, subsequence, words


MODELS = ("openai/gpt-oss-20b", "qwen/qwen3-30b-a3b-instruct-2507")
LATENCY = ("final_to_token_ms", "final_to_pcm_ms")
# Original 21-turn corpora in docs/correction-wide-h200-{espeak,piper}.jsonl.
HELD_DIGEST = {
    "piper": "abeb224c9e635fa82dd3763a3c43d12c7113b45b8d241ad28299cf88aee31fb7",
    "espeak": "9f9753c961ce2e44479fc189e96f2389bdac83694f7110e640d979eb2b95e424",
}


class Invalid(ValueError):
    """Only fixed diagnostics may be shown, even for malformed recordings."""


def check(ok, message):
    if not ok:
        raise Invalid(message)


def digest(row):
    value = row["pcm_sha256"]
    check(re.fullmatch("[a-f0-9]{64}", value), "invalid PCM digest")
    return value


def scores(rows, field, cases):
    return {kind: [sum(r[field] for r in rows if r["kind"] == kind),
                   sum(c.kind == kind for c in cases)] for kind in dict.fromkeys(c.kind for c in cases)}


def timing(rows):
    return {key: stats(r[key] for r in rows if r["kind"] in ("question", "follow"))
            for key in LATENCY}


def check_turn(row, number, previous, cases):
    case = cases[number - 1]
    check(type(row["turn"]) is int and row["turn"] == number and row["kind"] == case.kind
          and row["reference"] == case.text.replace("|", " ")
          and row["expected"] == list(case.actions), "unexpected fixture or order")
    digest(row)
    first = (row["first_transcript_ms"] if cases is CASES else
             next((t for t, text in row["partials"] if text.strip()), row["final_ms"]))
    check(millis(first) and type(row["hit"]) is bool, "incomplete turn")
    heard = row["heard"]
    if case.kind == "restart":
        check(heard == [] and row["final_ms"] is None and millis(row["stop_to_clear_ms"])
              and all(row[k] is None for k in LATENCY), "invalid interruption")
    else:
        check(isinstance(heard, list) and len(heard) == 1 and heard[0].strip()
              and millis(row["final_ms"]) and first <= row["final_ms"],
              "missing final transcript")
    if cases is CASES:
        tokens = ["two" if w == "2" else w for text in heard for w in words(text)]
        cue = subsequence(case.cues.split(), tokens) if case.cues else None
        strict = row["hit"] and cue is not False and (case.kind != "follow" or previous["strict_hit"])
        check(row["cue_hit"] is cue and row["strict_hit"] is strict, "inconsistent strict grade")
    else:
        # Reconstruct the existing 21-turn grade from logged evidence. Missing
        # acoustic cues here must not silently promote or demote an answer.
        exact = (row["actions"] == row["completed_actions"] == list(case.actions)
                 and not row["cancelled_actions"]
                 and not any(item["before_revision"] and item["label"].startswith("snap_window.")
                             for item in row["requests"]))
        if case.kind != "restart":
            exact = exact and classify(row)[1] == ("complete" if case.actions else "quiet")
        if case.target:
            check(type(row["answer_negated"]) is bool and isinstance(row["answer_labels"], list),
                  "missing answer evidence")
            exact = (exact and bool(row["planner_attempts"]) and not row["answer_negated"]
                     and row["answer_labels"] == [case.target])
            check(row["answer_hit"] is exact, "inconsistent lexical score")
            if case.kind == "follow":
                check(row["previous_hit"] is previous["hit"], "inconsistent dependent score")
                exact = exact and previous["hit"]
        check(row["hit"] is exact, "inconsistent held-out score")
    if row["hit"]:
        check(row["actions"] == row["completed_actions"] == list(case.actions)
              and row["cancelled_actions"] == [], "unconfirmed preview")
    if case.target:
        check(all(millis(row[k]) for k in LATENCY) and row[LATENCY[1]] >= row[LATENCY[0]],
              "missing or invalid speech timing")
        check(row["expected_answer"] == case.target and type(row["answer_hit"]) is bool
              and row["hit"] is (row["answer_hit"] and (case.kind != "follow" or previous["hit"])),
              "inconsistent dependent grade")
        if row["answer_hit"]:
            check(row["answer_labels"] == [case.target] and row["answer_negated"] is False,
                  "inconsistent answer evidence")


def validate(records, model=None):
    check(records and all(isinstance(item, dict) for item in records), "missing recording")
    header, *tail = records
    alias = header.get("planner", model)
    check(alias in MODELS and model in (None, alias), "missing or mismatched planner")
    profile = header["profile"]
    cases = HELDOUT if profile == "heldout" else CASES
    grade = "hit" if profile == "heldout" else "strict_hit"
    total = len(cases)
    check(profile in ("heldout", "corrected") and header["fixtures"] == total
          and header["remote"] is True and header["voice"] in ("espeak", "piper"), "wrong profile")
    digest(header)
    if profile == "heldout":
        hashes = header["per_turn_sha256"]
        check(digest(header) == HELD_DIGEST[header["voice"]] and isinstance(hashes, list)
              and len(hashes) == total and all(re.fullmatch("[a-f0-9]{64}", item) for item in hashes),
              "wrong held-out corpus")
    rows = []
    while tail and "turn" in tail[0]:
        check(len(rows) < total, "extra turn")
        check_turn(tail[0], len(rows) + 1, rows[-1] if rows else None, cases)
        rows.append(tail.pop(0))
    n = len(rows)
    missed = [r["turn"] for r in rows if not r["hit"]]
    failures = [r["turn"] for r in rows if not r[grade]]
    info = dict(planner=alias, tagged="planner" in header, scored=n, grade=grade,
                hits=n - len(failures), missed=missed, unscored=list(range(n + 1, total + 1)),
                scores=scores(rows, grade, cases), **timing(rows))
    if grade == "strict_hit":
        info.update(strict_hits=n - len(failures), strict_missed=failures)
    if n != total:
        info["scored_only"] = scores(rows, grade, cases[:n])
    status = tail.pop() if tail and "status" in tail[-1] else None
    if status:
        check(status["remote"] is True and status["voice"] == header["voice"]
              and status["status"] in ("passed", "failed"), "invalid final status")
    check(len(tail) <= 1, "unexpected records")
    extra = tail[0] if tail else {}
    if extra.get("summary") is True:
        check(n == total and extra["turns"] == n and extra["remote"] is True
              and extra["failed_turns"] == missed and extra["scores"] == scores(rows, "hit", cases)
              and all(extra[k] == info[k] for k in LATENCY), "inconsistent summary")
        if grade == "strict_hit":
            check(extra["strict_failed_turns"] == failures and extra["strict_scores"] == info["scores"],
                  "inconsistent strict summary")
        check(not status or (status["status"] == "passed") == (not failures), "contradictory status")
        state = status["status"] if status else "incomplete"
    else:
        check(not status or status["status"] == "failed", "passed without summary")
        state = "incomplete"
        if extra:
            failed = extra["failed_turn"]
            check(extra["completed"] == n and extra["unscored"] == total - n
                  and extra["prior_misses"] == missed and (failed is None or
                       type(failed) is int and 1 <= failed <= total), "invalid failure record")
            if failed is not None:
                check(extra["kind"] == cases[failed - 1].kind, "wrong failure fixture")
                digest(extra)
            info.update(aborted_turn=failed, false_stop=extra.get("mic_failure") == "partial_false_stop")
            state = "aborted" if status else "incomplete"
    info["state"] = state
    hashes = {r["turn"]: digest(r) for r in rows}
    if info.get("aborted_turn") is not None:
        hashes[info["aborted_turn"]] = digest(extra)
    if profile == "heldout":
        manifest = dict(enumerate(header["per_turn_sha256"], 1))
        check(all(manifest[n] == value for n, value in hashes.items()), "different held-out clip")
        hashes = manifest
    return header, rows, hashes, info


def compare(a, b):
    ha, ra, da, ai = a
    hb, rb, db, bi = b
    check(ai["planner"] != bi["planner"], "same planner")
    check(ha["profile"] == hb["profile"], "different profiles")
    check(ha.get("voice_quiet_gate_ms", 0) == hb.get("voice_quiet_gate_ms", 0),
          "different speech scheduling")
    check(ha["voice"] == hb["voice"] and digest(ha) == digest(hb)
          and all(da[i] == db[i] for i in da.keys() & db.keys()), "different PCM")
    complete = all(run["state"] in ("passed", "failed") for run in (ai, bi))
    pairs = [(x, y) for x, y in zip(ra, rb) if x["kind"] in ("question", "follow")]
    changed = [x["turn"] for x, y in pairs if x["heard"] != y["heard"]]
    result = dict(profile=ha["profile"], voice=ha["voice"], pcm_sha256=digest(ha), a=ai, b=bi,
                  comparable=complete, changed_dialogue_transcripts=changed)
    if complete:
        result["delta_ms"] = {key: stats(round(y[key] - x[key], 2) for x, y in pairs)
                              for key in LATENCY}
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("files", type=Path, nargs=2)
    cli.add_argument("--models", nargs=2, choices=MODELS, default=(None, None),
                     help="explicit ordered labels for untagged corrected_voice.py --remote files")
    args = cli.parse_args()
    try:
        runs = [validate([json.loads(line) for line in path.read_text().splitlines() if line.strip()], tag)
                for path, tag in zip(args.files, args.models)]
        result = compare(*runs)
    except (KeyError, IndexError, AttributeError, TypeError, ValueError, OSError, OverflowError) as exc:
        reason = str(exc) if isinstance(exc, Invalid) else "invalid or unreadable recording"
        print(json.dumps(dict(comparable=False, status="invalid", reason=reason)))
        return 2
    print(json.dumps(result, allow_nan=False))
    if not result["comparable"]:
        return 2
    return int(any(result[k]["state"] != "passed" for k in ("a", "b")))


if __name__ == "__main__":
    raise SystemExit(main())
