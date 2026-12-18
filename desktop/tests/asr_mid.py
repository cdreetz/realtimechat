"""Paired synthetic partial-context test, with no microphone or desktop.

python3 -B tests/asr_mid.py --cuda --build-only /tmp/rt-asr-mid
python3 -B tests/asr_mid.py --write-clips /tmp/rt-mid-controls
python3 -B tests/asr_mid.py --cuda --probe /tmp/rt-asr-mid --clip /tmp/action.pcm \
    --model /tmp/ggml-small.en.bin --clips /tmp/rt-mid-controls

Use Debian 12 with espeak-ng, SoX and the voice test dependencies to write
the four archived synthetic controls. The probe host only needs this script,
asr_finals.py, the transferred files and a compatible binary. CPU emulates
the CUDA final-window choice. These are independent fixed cuts, not live
tail latency or an approval to change the recognizer.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
from statistics import median
from time import monotonic

import asr_finals as finals


PADS = (136, 256, 384)
MODEL = "c6138d6d58ecc8322097e0f987c32f1be8bb0a18532a3f88f734d1bbf9c41e5d"
ACTION = "071dd1ab5ca901f7b0957f9eca6d54db9fef962fa3c62a878f8735de06857c41"
EXPECTED = ["open_app.calculator", "open_app.editor", "snap_window.editor.left"]
# PCM hashes and expected actions from correction-h200-espeak.jsonl.
CONTROLS = {
    6: ("a05b84615f26064d6a57739de555b95d86a193baf1f6a656663fa40cbbc5161d", []),
    7: ("114d6524af7524e692215b4f0d19df117bb521c8ee8afe1e4ef6c8c9f4aa6ce1",
        ["snap_window.browser.maximize"]),
    11: ("76e13743087f311b51ad8f127cba791b8a4b55ca574e159138489438842b52ea", []),
    12: ("8d8ad28747b810cabbcb32a7a96077111ac8b01b7482511f6ed474e3a4e1b47e",
         ["open_app.notes", "snap_window.notes.left"]),
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def report(**values):
    print(json.dumps(values, separators=(",", ":")), flush=True)


def write_clips(directory):
    from corrected_voice import CASES
    from heldout_voice import synthesize

    clips = {}
    for n, (digest, expected) in CONTROLS.items():
        case = CASES[n - 1]
        raw = b"".join(synthesize(case)[0])
        check(sha256(raw).hexdigest() == digest and list(case.actions) == expected,
              f"Archived t{n} mismatch. Use the original Debian 12 speech stack.")
        clips[n] = raw
    directory.mkdir(exist_ok=True)
    for n, raw in clips.items():
        with (directory / f"t{n}.pcm").open("xb") as stream:
            stream.write(raw)
    report(status="written", clips=len(clips))


def fixtures(args):
    files = [("action", args.clip, ACTION, EXPECTED, 0)]
    if args.clips:
        files.extend((f"t{n}", args.clips / f"t{n}.pcm", digest, expected, 15)
                     for n, (digest, expected) in CONTROLS.items())
    for name, path, digest, expected, lead in files:
        check(0 < path.stat().st_size <= 48000 * 10, "Bad fixture length")
        clip = path.read_bytes()
        check(sha256(clip).hexdigest() == digest, f"Unpinned PCM for {name}")
        raw = bytes(960 * lead) + clip + bytes(-len(clip) % 960 + 50 * 960)
        yield name, raw, expected, digest


def build(path, cuda):
    src = finals.ROOT / "crates/local-asr/src"
    native = (src / "native.rs").read_text()
    anchors = {
        "let initial = margin(mono.len(), done, self.cuda);": """
        let initial = margin(mono.len(), done, self.cuda || !cfg!(probe_cuda));
        let initial = if !done && (24000..=38400).contains(&mono.len()) {
            assert_eq!(initial, 136);
            crate::PAD.load(crate::Relaxed)
        } else { initial };""",
        "let text = decode(initial)?;": """
        let text = decode(initial)?;
        crate::REPEAT.store(if super::repeated_stop(&text).is_some() { 1 }
            else if super::repeated_phrase(&text).is_some() { 2 }
            else if super::repeated_tail(&text) { 3 } else { 0 }, crate::Relaxed);""",
        "let mut params = FullParams::new": """
        crate::CALLS.fetch_add(1, crate::Relaxed);
        let mut params = FullParams::new""",
    }
    if any(native.count(k) != 1 for k in anchors) or "set_initial_prompt" in native:
        raise RuntimeError("Review the mid-window probe against the changed production decoder")
    for anchor, replacement in anchors.items():
        native = native.replace(anchor, replacement)
    runner = (src / "lib.rs").read_text() + "\n" + Path(__file__).with_suffix(".rs").read_text()
    finals.link(path, cuda, native, runner)


def markers(text):
    words = re.findall("[a-z]+", text.lower())
    target = "calculator" in words
    return dict(blank=not text.strip(), target=target,
                conjunction=target and "and" in words[words.index("calculator") + 1:],
                negation=any(w in words for w in ("not", "never")),
                correction=any(w in words for w in ("actually", "instead")))


def decisions(arm, base, expected, action):
    observed = arm["actions"]
    labels = [e["label"] for e in observed]
    prior = base["actions"]
    unexpected = labels != expected[:len(labels)]
    earlier = any(e["early"] and (i >= len(prior) or prior[i]["label"] != e["label"]
                                  or not prior[i]["early"] or e["at"] < prior[i]["at"])
                  for i, e in enumerate(observed))
    risky = any(e["early"] and (i >= len(expected) or expected[i] != e["label"]
                                or not e["label"].startswith("open_app."))
                for i, e in enumerate(observed))
    return dict(**arm, correct=labels == expected and arm["stop"] is None,
                unexpected=unexpected, earlier=earlier, risky=risky or (earlier and not action),
                changed=observed != prior or arm["stop"] != base["stop"])


def stats(values):
    ordered = sorted(values)
    return dict(p50=round(median(ordered), 3), p95=ordered[math.ceil(.95 * len(ordered)) - 1],
                maximum=ordered[-1])


def summarize(name, pad, cuts, histories):
    selected = [r for r in cuts if r["pad"] == pad]
    base = [r for r in cuts if r["pad"] == 136]
    decisions = [r for r in histories if r["pad"] == pad]
    old = [r for r in histories if r["pad"] == 136]
    lost = sum(b["correct"] and not a["correct"] for b, a in zip(old, decisions))
    risky = sum(r["risky"] for r in decisions)
    unexpected = sum(r["unexpected"] for r in decisions)
    stops = sum(r["stop"] is not None for r in decisions)
    return dict(summary=True, case=name, pad=pad, pairs=len(selected),
                decode_ms=stats(r["ms"] for r in selected),
                delta_ms=stats(round(a["ms"] - b["ms"], 3) for b, a in zip(base, selected)),
                spikes=sum(r["ms"] > 300 for r in selected),
                repeats=sum(bool(r["repeat"]) for r in selected),
                retries=sum(r["calls"] > 1 for r in selected),
                blanks=sum(r["blank"] for r in selected),
                first_and_ms=next((r["cut"] for r in selected if r["conjunction"]), None),
                conjunction_cuts=sum(r["conjunction"] for r in selected),
                correct=sum(r["correct"] for r in decisions), lost=lost,
                earlier=sum(r["earlier"] for r in decisions), risky=risky, unexpected=unexpected,
                interrupts=stops, changed=sum(r["changed"] for r in decisions),
                reject=bool(lost or risky or unexpected or stops))


def describe(name, raw, expected, digest, result):
    start, end = result["bounds"]
    check(result["index"] == 0 and 0 <= start < end <= len(raw) // 960 and end - start > 120,
          "Short or misaligned VAD segment")
    rows = result["rows"]
    check(rows[-1]["final"] and rows[-1]["frames"] == end - start,
          "Missing shared final")
    cuts = []
    for row in rows:
        n = row["frames"]
        options = row["options"]
        varies = 75 <= n <= 120
        check(sorted(v["pad"] for v in options) == (list(PADS) if varies else [136]),
              "Missing paired input")
        if varies:
            check(not row["final"], "Compared a committed boundary")
            for option in options:
                check(option["us"] > 0 and option["calls"] in (1, 2)
                      and option["repeat"] in range(4), "Malformed decode counters")
                cuts.append(dict(cut=n * 20, pad=option["pad"], ms=option["us"] / 1000,
                                 repeat=option["repeat"], calls=option["calls"],
                                 **markers(option["text"])))
    check([r["cut"] for r in cuts if r["pad"] == 136] == list(range(1500, 2401, 20)),
          "Incomplete or shifted cut grid")
    tracks = {(r["phase"], r["pad"]): r for r in result["histories"]}
    check(len(tracks) == len(result["histories"]) == 30, "Missing policy trajectory")
    history = [decisions(tracks[i, p], tracks[i, 136], expected, name == "action")
               for i in range(10) for p in PADS]
    report(case=name, pcm_sha256=digest, vad_start=start, frames=end - start,
           gated_sha256=sha256(raw[start * 960:end * 960]).hexdigest(),
           final_blank=not rows[-1]["options"][0]["text"].strip(),
           cuts=cuts, histories=history)
    return [summarize(name, pad, cuts, history) for pad in PADS]


def file_hash(path):
    digest = sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def run(args):
    check(file_hash(args.model) == MODEL, "Expected pinned Whisper small.en")
    cases = list(fixtures(args))
    backend = "cuda" if args.cuda else "cpu"
    probe = args.probe.resolve(strict=True)
    report(backend=backend, probe_sha256=file_hash(probe), model_sha256=MODEL,
           clips=len(cases), pads=PADS, controls=bool(args.clips))
    env = {k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH") if k in os.environ}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    end = monotonic() + args.timeout_seconds
    summaries = []
    for name, raw, expected, digest in cases:
        limit = min(args.stall_seconds, end - monotonic())
        check(limit > 0, "Diagnostic deadline exceeded")
        # A new decoder with identical silent warmup for each fixture.
        proc = subprocess.run([str(probe), str(args.model.resolve()), backend],
                              input=struct.pack("<I", len(raw)) + raw,
                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              env=env, timeout=limit, check=True)
        for summary in describe(name, raw, expected, digest, json.loads(proc.stdout)):
            report(**summary)
            summaries.append(summary)
    report(status="completed", cases=len(cases), controls=bool(args.clips),
           rejected=[p for p in PADS[1:] if not args.clips or
                     any(s["reject"] for s in summaries if s["pad"] == p)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--cuda", action="store_true")
    mode.add_argument("--cpu", action="store_true")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--build-only", type=Path)
    target.add_argument("--write-clips", type=Path)
    target.add_argument("--probe", type=Path)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--clips", type=Path)
    scope.add_argument("--action-only", action="store_true")
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--model", type=Path, default=os.getenv("RT_WHISPER_MODEL"))
    parser.add_argument("--stall-seconds", type=int, default=300)
    parser.add_argument("--timeout-seconds", type=int, default=1500)
    args = parser.parse_args()
    if args.write_clips:
        return write_clips(args.write_clips)
    if not (args.cuda or args.cpu):
        parser.error("Provide --cuda or --cpu")
    if args.build_only:
        return build(args.build_only.resolve(), args.cuda)
    if not args.model or not args.clip or not (args.clips or args.action_only):
        parser.error("Provide --clip and --model plus --clips or --action-only")
    if not (1 <= args.stall_seconds <= 600 and 1 <= args.timeout_seconds <= 2400):
        parser.error("Invalid timeout")
    run(args)


if __name__ == "__main__":
    main()
