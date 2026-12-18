"""Offline comparison of a neutral Whisper style prompt on identical PCM.

From desktop/ on a prepared Linux build host:
    python3 tests/asr_conditioning.py --model /models/base.en.bin --voice espeak piper

Every eligible partial is decoded. No real-time scheduling, planner or host.
The engine's Execute effects are recorded and acknowledged in memory only.
Silent inputs bypass VAD to test the decoder even when the gate would stay shut.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

import asr_sweep as sweep
from continuous_voice import Check, FRAME, SILENCE, report, require
from score_voice import stop, words

STYLE = "Natural English speech with standard punctuation."
ROOT = sweep.ROOT

RUNNER = r'''
use rt_engine::{Effect, Engine, Input, vad::{Vad, VadEvent, FRAME_SAMPLES}};
use serde_json::{json, Value};
use std::io::{self, Read};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
static STYLE: AtomicBool = AtomicBool::new(false);
static PROMPTS: AtomicUsize = AtomicUsize::new(0);

fn boundaries(pcm: &[i16]) -> Result<Vec<(usize, usize)>, String> {
    let mut gate = Vad::default();
    let mut start = None;
    let mut spans = vec![];
    for (i, frame) in pcm.chunks_exact(FRAME_SAMPLES).enumerate() {
        match gate.push(frame) {
            Some(VadEvent::Start {preroll}) => {
                let a = i + 1 - preroll.len() / FRAME_SAMPLES;
                assert_eq!(preroll.as_slice(), &pcm[a * FRAME_SAMPLES..(i + 1) * FRAME_SAMPLES]);
                start = Some(a);
            }
            Some(VadEvent::End) => spans.push((start.take().ok_or("no start")?, i + 1)),
            Some(VadEvent::Continue) => return Err("unexpected long segment".into()),
            None => {}
        }
    }
    if pcm.iter().all(|&sample| sample == 0) {
        assert!(start.is_none() && spans.is_empty());
        spans.push((0, pcm.len() / FRAME_SAMPLES));
    } else if start.is_some() || spans.is_empty() {
        return Err("missing VAD boundary".into());
    }
    Ok(spans)
}

fn replay(model: &mut Recognizer, pcm: &[i16], spans: &[(usize, usize)]) -> Result<Vec<Value>, String> {
    let mut events = vec![];
    let mut interrupted = false;
    for &(start, end) in spans {
        let mut engine = Engine::new(false);
        engine.push(Input::SpeechStart, 0);
        engine.mark_voice();
        let mut segment = Segment::default();
        for n in start..=end {
            if n > start {
                segment.push(&pcm[(n - 1) * FRAME_SAMPLES..n * FRAME_SAMPLES])?;
            }
            let done = n == end;
            if !segment.due(done) { continue; }
            let then = Instant::now();
            let text = model.decode_segment(&mut segment, done)?;
            let us = then.elapsed().as_micros() as u64;
            let at = ((n - start) * 20) as u64;
            let mut actions = vec![];
            let mut preview = false;
            // Keep decoding for paired WER after a stop. Never feed the rest of
            // that fixture into a new command turn after the safety interrupt.
            let delivered = !interrupted;
            if delivered {
                let input = Input::Transcript { text: text.clone(), is_final: done };
                let mut effects = engine.push(input, at);
                while let Some(effect) = effects.pop() {
                    match effect {
                        Effect::Execute { id, action, early } => {
                            assert_eq!(early, !done);
                            let value = serde_json::to_value(action).unwrap();
                            let label = ["kind", "app", "layout"].iter()
                                .filter_map(|&k| value[k].as_str()).collect::<Vec<_>>().join(".");
                            actions.push(label);
                            let reply = Input::ActionResult { id, ok: true, detail: String::new() };
                            effects.extend(engine.push(reply, at));
                        }
                        Effect::Preview { actions } => preview |= !actions.is_empty(),
                        Effect::Interrupted => interrupted = true,
                        _ => {}
                    }
                }
            }
            events.push(json!({"at": at, "done": done, "us": us, "text": text,
                               "delivered": delivered, "actions": actions, "preview": preview}));
        }
    }
    Ok(events)
}

fn main() -> Result<(), String> {
    let path = std::env::args().nth(1).ok_or("expected model")?;
    // Independent native state, no prompt history shared across conditions.
    let mut models = [Recognizer::load(&path)?, Recognizer::load(&path)?];
    let mut data = vec![];
    io::stdin().read_to_end(&mut data).map_err(|_| "stdin")?;
    let mut remaining = data.as_slice();
    let mut index = 0;
    while !remaining.is_empty() {
        let bytes = u32::from_le_bytes(remaining[..4].try_into().unwrap()) as usize;
        remaining = &remaining[4..];
        let pcm: Vec<i16> = remaining[..bytes].chunks_exact(2)
            .map(|p| i16::from_le_bytes([p[0], p[1]])).collect();
        remaining = &remaining[bytes..];
        let spans = boundaries(&pcm)?;
        for slot in 0..2 {
            let arm = (index + slot) % 2;
            STYLE.store(arm == 1, Relaxed);
            if index == 0 {
                models[arm].transcribe(&pcm[spans[0].0 * FRAME_SAMPLES..spans[0].1 * FRAME_SAMPLES])?;
            }
            let events = replay(&mut models[arm], &pcm, &spans)?;
            println!("{}", json!({"index":index, "conditioned":arm==1, "spans":spans, "events":events}));
        }
        index += 1;
    }
    Ok(())
}
'''


def build(directory):
    src = ROOT / "crates/local-asr"
    out = directory / "src"
    out.mkdir()
    manifest = (src / "Cargo.toml").read_text().split("[[example]]", 1)[0]
    manifest = manifest.replace('name = "rt-local-asr"', 'name = "rt-asr-conditioning"')
    manifest += 'serde_json = "1"\nrt-engine = { path = ' + json.dumps(str(ROOT / "crates/engine")) + ' }\n'
    release = (ROOT / "Cargo.toml").read_text().split("[profile.release]", 1)[1]
    (directory / "Cargo.toml").write_text(manifest + "\n[workspace]\n[profile.release]" + release)
    shutil.copyfile(ROOT / "Cargo.lock", directory / "Cargo.lock")
    (out / "main.rs").write_text((src / "src/lib.rs").read_text() + RUNNER)
    native = (src / "src/native.rs").read_text()
    anchor = "params.set_no_context(true);"
    require(native.count(anchor) == 1 and "set_initial_prompt" not in native,
            "review conditioning against changed decoder")
    # whisper-rs 0.15.1 creates a C string per call. Limit calls even in this
    # disposable process. Never manually free a pointer owned by the wrapper.
    extra = """
        if crate::STYLE.load(crate::Relaxed) {
            assert!(crate::PROMPTS.fetch_add(1, crate::Relaxed) < 1024);
            params.set_initial_prompt(PROMPT_LITERAL);
        }
    """.replace("PROMPT_LITERAL", json.dumps(STYLE))
    (out / "native.rs").write_text(native.replace(anchor, anchor + extra))
    target = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target")).resolve()
    subprocess.run(["cargo", "build", "--offline", "--release", "--features", "whisper",
                    "--manifest-path", str(directory / "Cargo.toml"), "--target-dir", str(target)],
                   check=True, timeout=300)
    return target / "release/rt-asr-conditioning"


def describe(case, events):
    partials = [e for e in events if not e["done"]]
    finals = [e for e in events if e["done"]]
    text = " ".join(e["text"] for e in finals).strip()
    ref = words(case["reference"])
    stops = [e["at"] for e in events if e["delivered"] and stop(e["text"])]
    actions = [{"at_ms": e["at"], "early": not e["done"], "labels": e["actions"]}
               for e in events if e["actions"]]
    return dict(heard=text, first=partials[0]["text"] if partials else None,
                errors=sweep.errors(ref, words(text)), ref_words=len(ref),
                early=[a for e in partials for a in e["actions"]],
                final=[a for e in finals for a in e["actions"]], actions=actions,
                stops_ms=stops, preview=any(e["preview"] for e in partials),
                final_delivered=all(e["delivered"] for e in finals),
                partials=len(partials), first_ms=partials[0]["us"] / 1000 if partials else None,
                final_ms=sum(e["us"] for e in finals) / 1000,
                total_decode_ms=sum(e["us"] for e in events) / 1000)


def paired(binary, model, voice):
    cases = list(sweep.fixtures([voice]))
    for frames, kind in ((0, "empty"), (30, "silence"), (65, "silence")):
        raw = frames * SILENCE
        cases.append(dict(voice=voice, turn=0, kind=kind, reference="", raw=raw,
                          pcm_sha256=sha256(raw).hexdigest()))
    payload = b"".join(struct.pack("<I", len(c["raw"])) + c["raw"] for c in cases)
    proc = subprocess.run([str(binary), str(model)], input=payload, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, timeout=300,
                          env={"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"})
    require(proc.returncode == 0, "conditioning worker failed to load, gate or decode")
    pairs = defaultdict(dict)
    for line in proc.stdout.splitlines():
        event = json.loads(line)
        index, arm = event["index"], event["conditioned"]
        require(0 <= index < len(cases) and arm not in pairs[index], "invalid paired result")
        pairs[index][arm] = event
    rows = []
    for index, case in enumerate(cases):
        require(set(pairs[index]) == {False, True}, "incomplete paired result")
        a, b = pairs[index][False], pairs[index][True]
        require(a["spans"] == b["spans"] and
                [(e["at"], e["done"]) for e in a["events"]] ==
                [(e["at"], e["done"]) for e in b["events"]], "unmatched snapshots")
        raw = case.pop("raw")
        gated = b"".join(raw[start * FRAME:end * FRAME] for start, end in a["spans"])
        base, style = (describe(case, arm["events"]) for arm in (a, b))
        changed = {stage: list((Counter(style[stage]) - Counter(base[stage])).elements())
                   for stage in ("early", "final")}
        rows.append(dict(**case, gated_sha256=sha256(gated).hexdigest(), gated_ms=len(gated) // 48,
                         forced=not any(raw), base=base, style=style, added=changed))
    return rows


def summary(voice, kind, rows):
    def stats(arm):
        n = sum(r[arm]["ref_words"] for r in rows)
        edits = sum(r[arm]["errors"] for r in rows)
        return dict(wer_pct=round(100 * edits / n, 2) if n else None,
                    errors=edits, ref_words=n, exact=sum(not r[arm]["errors"] for r in rows),
                    partial_activations=sum(bool(r[arm]["early"]) for r in rows),
                    final_activations=sum(bool(r[arm]["final"]) for r in rows),
                    partial_previews=sum(r[arm]["preview"] for r in rows),
                    stops=sum(bool(r[arm]["stops_ms"]) for r in rows),
                    first_ms=sweep.timing([r[arm]["first_ms"] for r in rows if r[arm]["partials"]])
                    if any(r[arm]["partials"] for r in rows) else None,
                    final_ms=sweep.timing([r[arm]["final_ms"] for r in rows]),
                    total_decode_ms=round(sum(r[arm]["total_decode_ms"] for r in rows), 2))
    report(summary=True, voice=voice, kind=kind, cases=len(rows), base=stats("base"), style=stats("style"),
           improved=sum(r["style"]["errors"] < r["base"]["errors"] for r in rows),
           worse=sum(r["style"]["errors"] > r["base"]["errors"] for r in rows),
           new_partial_triggers=sum(bool(r["style"]["early"]) and not r["base"]["early"] for r in rows),
           new_final_triggers=sum(bool(r["style"]["final"]) and not r["base"]["final"] for r in rows),
           new_command_turns=sum(bool(r["style"]["early"] or r["style"]["final"]) and
                                 not (r["base"]["early"] or r["base"]["final"]) for r in rows),
           new_partial_actions=sum(bool(r["added"]["early"]) for r in rows),
           new_final_actions=sum(bool(r["added"]["final"]) for r in rows),
           new_stops=sum(bool(r["style"]["stops_ms"]) and not r["base"]["stops_ms"] for r in rows))


def main(args):
    sweep.held.check_holdout()
    require(not set(words(STYLE)) & set.union(*sweep.held.LABELS), "style contains a scoring label")
    require(len(set(args.voice)) == len(args.voice), "choose each synthetic voice once")
    model = Path(args.model)
    require(model.is_absolute() and model.is_file(), "set an absolute base.en model path")
    with tempfile.TemporaryDirectory() as temp:
        binary = build(Path(temp))
        for voice in args.voice:
            report(offline=True, voice=voice, style=STYLE, default_settings=True)
            rows = paired(binary, model, voice)
            groups = defaultdict(list)
            for row in rows:
                report(**row)
                groups[row["kind"]].append(row)
                if not row["forced"]:
                    groups["speech"].append(row)
            for kind, group in groups.items():
                summary(voice, kind, group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=os.getenv("RT_WHISPER_MODEL", ""))
    parser.add_argument("--voice", nargs="+", choices=("espeak", "piper"), default=["espeak"])
    try:
        main(parser.parse_args())
    except Exception as exc:
        report(status="failed", reason=str(exc) if isinstance(exc, Check) else type(exc).__name__)
        raise SystemExit(1) from None
    report(status="completed")
