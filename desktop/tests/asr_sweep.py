"""Offline, paired Whisper context diagnostic. This is not a realtime test.

From desktop/ on a prepared Linux build host:
    python3 tests/asr_sweep.py --voice espeak piper --model /models/base.en.bin

The benchmark builds only from local sources and the offline Cargo cache.
No launcher, planner, live microphone, desktop, provider or training data.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import struct
import subprocess
import tempfile

import heldout_voice as held
from continuous_voice import Check, FRAME, SILENCE, audio, report, require
from score_voice import stop, words

ROOT = Path(__file__).resolve().parents[1]
PADS = (136, 96, 192, 256, 384)
SHORT_MS = 2600

# Append this runner to a private copy of the ASR crate root, keeping its
# feature flags, sample conversion, short-input guards and retries intact.
# The only decode parameter varied is the initial short-input right margin.
RUNNER = r'''
#[allow(dead_code)]
mod vad;
use std::io::{self, Read};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
static PAD: AtomicUsize = AtomicUsize::new(136);
static CALLS: AtomicUsize = AtomicUsize::new(0);

fn main() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let model_path = args.next().ok_or("model")?;
    let rounds: usize = args.next().ok_or("rounds")?.parse().map_err(|_| "rounds")?;
    let pads: Vec<usize> = args.map(|v| v.parse().unwrap()).collect();
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input).map_err(|_| "stdin")?;
    let mut data = input.as_slice();
    let mut cases = Vec::new();
    while !data.is_empty() {
        let bytes = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
        data = &data[4..];
        let pcm: Vec<i16> = data[..bytes].chunks_exact(2)
            .map(|p| i16::from_le_bytes([p[0], p[1]])).collect();
        data = &data[bytes..];
        // One fixed acoustic endpoint per arm. Unlike the live driver we do
        // not feed interim text back into the VAD's incomplete-clause timer.
        let mut gate = vad::Vad::default();
        let mut starts = vec![];
        let mut ends = vec![];
        for (n, frame) in pcm.chunks_exact(vad::FRAME_SAMPLES).enumerate() {
            match gate.push(frame) {
                Some(vad::VadEvent::Start {preroll}) => {
                    let start = n + 1 - preroll.len() / vad::FRAME_SAMPLES;
                    assert_eq!(preroll.as_slice(), &pcm[start * 480..(n + 1) * 480]);
                    starts.push(start);
                }
                Some(vad::VadEvent::End) => ends.push(n + 1),
                Some(vad::VadEvent::Continue) => return Err("unexpected long segment".into()),
                None => {}
            }
        }
        if starts.is_empty() || starts.len() != ends.len() {
            return Err("missing VAD boundary".into());
        }
        // Preserve split utterances as separate decodes. Never discard a
        // difficult case or choose the best-looking segment.
        let spans: Vec<_> = starts.into_iter().zip(ends).collect();
        let bounds = spans.iter().map(|(a,b)| format!("{a}:{b}")).collect::<Vec<_>>().join(",");
        println!("gate\t{}\t{bounds}", cases.len());
        cases.push((pcm, spans));
    }
    let mut model = Recognizer::load(&model_path)?;
    let (first, spans) = &cases[0];
    model.transcribe(&first[spans[0].0 * 480..spans[0].1 * 480])?;
    for round in 0..rounds {
        for (idx, (pcm, spans)) in cases.iter().enumerate() {
            for slot in 0..pads.len() {
                let pad = pads[(slot + idx + round) % pads.len()];
                PAD.store(pad, Relaxed);
                for partial in [true, false] {
                    let mut text = Vec::new();
                    CALLS.store(0, Relaxed);
                    let started = Instant::now();
                    for &(a,b) in spans {
                        let mut segment = Segment::default();
                        let frames = pcm[a * 480..b * 480].chunks_exact(480);
                        for frame in frames {
                            segment.push(frame)?;
                            if partial && segment.due(false) { break; }
                        }
                        if !partial || segment.due(false) {
                            text.push(model.decode_segment(&mut segment, !partial)?);
                        }
                        if partial { break; }
                    }
                    let us = started.elapsed().as_micros();
                    let kind = if partial {"first"} else {"final"};
                    let output = text.join(" ").replace(['\n','\t','\r'], " ");
                    println!("{kind}\t{idx}\t{round}\t{pad}\t{us}\t{}\t{output}", CALLS.load(Relaxed));
                }
            }
        }
    }
    Ok(())
}
'''


def build(directory, cuda=False):
    src = ROOT / "crates/local-asr"
    out = directory / "src"
    out.mkdir()
    manifest = (src / "Cargo.toml").read_text().split("[[example]]", 1)[0]
    manifest = manifest.replace('name = "rt-local-asr"', 'name = "rt-asr-sweep"')
    release = (ROOT / "Cargo.toml").read_text().split("[profile.release]", 1)[1]
    (directory / "Cargo.toml").write_text(manifest + "\n[workspace]\n[profile.release]" + release)
    shutil.copyfile(ROOT / "Cargo.lock", directory / "Cargo.lock")
    shutil.copyfile(ROOT / "crates/engine/src/vad.rs", out / "vad.rs")
    runner = RUNNER
    if cuda:
        runner = runner.replace("Recognizer::load(&model_path)?",
                                "Recognizer::load_with_gpu(&model_path, true)?")
    (out / "main.rs").write_text((src / "src/lib.rs").read_text() + runner)
    native = (src / "src/native.rs").read_text()
    initial = "margin(mono.len(), done, self.cuda)"
    decode = "let mut params = FullParams::new("
    require(native.count(initial) == native.count(decode) == 1,
            "review sweep against changed decoder before running")
    native = native.replace(initial, "if mono.len() <= 6 * 16_000 { crate::PAD.load(crate::Relaxed) } else { 64 }")
    native = native.replace(decode, "crate::CALLS.fetch_add(1, crate::Relaxed);\n        " + decode)
    (out / "native.rs").write_text(native)
    target = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target")).resolve()
    if cuda:
        # Resolve the same Whisper artifact as the CUDA gateway, including
        # its transitive features. An independent temporary Cargo workspace
        # otherwise rebuilds several minutes of CUDA kernels per experiment.
        result = subprocess.run(
            ["cargo", "build", "--release", "--locked", "--offline", "--features", "cuda",
             "--message-format=json-render-diagnostics", "-p", "rt-gateway",
             "--manifest-path", str(ROOT / "Cargo.toml"), "--target-dir", str(target)],
            stdout=subprocess.PIPE, timeout=1200, check=True,
        )
        artifacts = (json.loads(line) for line in result.stdout.splitlines())
        libraries = [Path(file) for item in artifacts if item["reason"] == "compiler-artifact"
                     and item["target"]["name"] == "whisper_rs" and "cuda" in item["features"]
                     for file in item["filenames"] if file.endswith(".rlib")]
        require(len(libraries) == 1, "expected one gateway CUDA Whisper library")
        binary = directory / "rt-asr-sweep"
        subprocess.run(["rustc", "--edition=2021", "-O", "--cfg", 'feature="whisper"',
                        "-Ldependency=" + str(libraries[0].parent), "-Lnative=/usr/local/cuda/lib64",
                        "--extern", "whisper_rs=" + str(libraries[0]), str(out / "main.rs"),
                        "-o", str(binary)], timeout=120, check=True)
        return binary
    subprocess.run(["cargo", "build", "--release", "--offline", "--features", "whisper",
                    "--manifest-path", str(directory / "Cargo.toml"), "--target-dir", str(target)],
                   timeout=300, check=True)
    return target / "release/rt-asr-sweep"


def fixtures(voices):
    for voice in voices:
        synth = held.piper_audio() if voice == "piper" else audio
        for i, case in enumerate(held.CASES):
            if case.kind == "restart":
                continue  # Intentionally cut by Stop; there is no reference final.
            frames, _ = held.synthesize(case, synth)
            # Approximate the previous turn's silence, except at a fresh mic.
            lead = 0 if i == 0 or held.CASES[i - 1].kind == "restart" else 15
            variants = [(case.kind, case.text.replace("|", " "), frames)]
            if case.kind == "revision":
                # Auxiliary paired prefix controls, not extra independent trials.
                prefix = case.text.split("|", 1)[0]
                variants.append(("command", prefix, held.trimmed(prefix, synth)))
            for kind, reference, samples in variants:
                pcm = b"".join(samples)
                yield dict(voice=voice, turn=i + 1, kind=kind, reference=reference,
                           pcm_sha256=sha256(pcm).hexdigest(),
                           raw=lead * SILENCE + pcm + 60 * SILENCE)


def errors(reference, hypothesis):
    # Levenshtein distance in normalized words, including insertions.
    prev = list(range(len(hypothesis) + 1))
    for n, left in enumerate(reference, 1):
        curr = [n]
        for j, right in enumerate(hypothesis, 1):
            curr.append(min(prev[j] + 1, curr[-1] + 1, prev[j - 1] + (left != right)))
        prev = curr
    return prev[-1]


def measure(binary, model, cases, rounds, cuda=False):
    payload = b"".join(struct.pack("<I", len(c["raw"])) + c["raw"] for c in cases)
    command = [str(binary), str(model), str(rounds), *map(str, PADS)]
    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if cuda:
        env.update({k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH") if k in os.environ})
    proc = subprocess.run(command, input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          timeout=360, env=env)
    require(proc.returncode == 0, "ASR sweep failed to load, gate or decode")
    gated, results = {}, {}
    for line in proc.stdout.decode().split("\n"):
        if not line:
            continue
        stage, idx, rest = line.split("\t", 2)
        idx = int(idx)
        if stage == "gate":
            spans = [tuple(map(int, item.split(":"))) for item in rest.split(",")]
            raw = cases[idx]["raw"]
            pcm = b"".join(raw[a * FRAME:b * FRAME] for a, b in spans)
            gated[idx] = dict(gated_sha256=sha256(pcm).hexdigest(), segments=len(spans),
                              gated_ms=len(pcm) // 48)
            continue
        trial, pad, us, calls, text = rest.split("\t", 4)
        key = (idx, int(trial), int(pad), stage)
        require(key not in results, "duplicate decoder result")
        results[key] = (text, round(int(us) / 1000, 3), int(calls))
    require(len(gated) == len(cases) and len(results) == len(cases) * len(PADS) * rounds * 2,
            "incomplete ASR sweep")
    rows = []
    for idx, case in enumerate(cases):
        reference = words(case["reference"])
        for trial in range(rounds):
            for pad in PADS:
                first, first_ms, _ = results[idx, trial, pad, "first"]
                final, final_ms, calls = results[idx, trial, pad, "final"]
                rows.append(dict(**{k: v for k, v in case.items() if k != "raw"}, **gated[idx],
                                 trial=trial + 1, padding=pad, first=first, first_ms=first_ms,
                                 false_stop=stop(first), heard=final, final_ms=final_ms,
                                 final_calls=calls, errors=errors(reference, words(final)),
                                 ref_words=len(reference)))
    return rows


def timing(values):
    return dict(median=round(median(values), 2), p95=sorted(values)[math.ceil(.95 * len(values)) - 1])


def summarize(index, kind, rows):
    # Threshold fixed in advance. It uses observed duration, never reference
    # words, prompt kind or grading labels. Partial policy remains unchanged.
    baseline = [r for r in rows if r["padding"] == PADS[0]]
    for pad in PADS:
        arm = [r for r in rows if r["padding"] == pad]
        for selective in ([False] if pad == PADS[0] else [False, True]):
            chosen = [b if selective and b["gated_ms"] > SHORT_MS else a
                      for b, a in zip(baseline, arm, strict=True)]
            edits = sum(r["errors"] for r in chosen)
            ref = sum(r["ref_words"] for r in chosen)
            partials = baseline if selective else arm
            report(summary=True, model_index=index, voice=chosen[0]["voice"], kind=kind,
                   padding=pad, final_only_max_ms=SHORT_MS if selective else None,
                   candidate_finals=sum(r["padding"] != PADS[0] for r in chosen),
                   changed_transcripts=sum(r["heard"] != b["heard"] for r, b in zip(chosen, baseline)),
                   samples=len(chosen), errors=edits, words=ref, wer_pct=round(100 * edits / ref, 2),
                   exact=sum(r["errors"] == 0 for r in chosen),
                   improved=sum(r["errors"] < b["errors"] for r, b in zip(chosen, baseline)),
                   worse=sum(r["errors"] > b["errors"] for r, b in zip(chosen, baseline)),
                   first_false_stops=sum(r["false_stop"] for r in partials),
                   first_ms=timing([r["first_ms"] for r in partials]),
                   final_ms=timing([r["final_ms"] for r in chosen]))


def main(args):
    held.check_holdout()
    models = [Path(p) for p in args.model]
    require(all(p.is_absolute() and p.is_file() for p in models), "set absolute Whisper model paths")
    cases = list(fixtures(args.voice))
    with tempfile.TemporaryDirectory() as folder:
        binary = build(Path(folder), args.cuda)
        for index, model in enumerate(models, 1):
            report(offline=True, cuda=args.cuda, model_index=index, cases=len(cases), rounds=args.rounds,
                   padding_frames=PADS, short_policy_ms=SHORT_MS)
            rows = measure(binary, model, cases, args.rounds, args.cuda)
            groups = defaultdict(list)
            for row in rows:
                report(model_index=index, **row)
                groups[row["voice"], row["kind"]].append(row)
                groups[row["voice"], "all"].append(row)
            for (_, kind), group in groups.items():
                summarize(index, kind, group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", nargs="+", choices=("espeak", "piper"), default=["espeak"])
    parser.add_argument("--model", nargs="+", default=[os.getenv("RT_WHISPER_MODEL", "")])
    parser.add_argument("--rounds", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--cuda", action="store_true", help="Use CUDA and include wider contexts.")
    try:
        args = parser.parse_args()
        if args.cuda:
            PADS = (136, 256, 384, 768, 1500)
        main(args)
    except Exception as exc:
        report(status="failed", reason=str(exc) if isinstance(exc, Check) else type(exc).__name__)
        raise SystemExit(1) from None
    report(status="passed")
