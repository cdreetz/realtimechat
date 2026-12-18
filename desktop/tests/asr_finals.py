"""Offline, paired final-only Whisper diagnostic for short utterances.

From desktop/ on a provisioned build host:
    python3 tests/asr_finals.py --cuda --build-only /tmp/rt-asr-finals
On a compatible GPU inference host with that binary and the test tree:
    python3 tests/asr_finals.py --cuda --probe /tmp/rt-asr-finals \
        --model /models/ggml-small.en.bin --voice espeak piper
Or build and test on a CPU host with --cpu and no --probe. CPU emulates
the CUDA short-final context policy, not the GPU kernels or their latency.

Redirect stdout to a JSONL file. Each completed case is flushed immediately.
Progress on stderr is wall time including startup, outside the measured ASR
intervals. Only complete voices get summaries. Check the exit code and the
last status record before using a run. Timeouts are per voice.

No prompt, history, chat backend, microphone, or desktop. Only synthetic PCM
crosses into the decoder. Scores are lexical and native-policy diagnostics.
They do not establish answer quality or realtime end-to-end performance.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import selectors
from statistics import median
import struct
import subprocess
import sys
import tempfile
from time import monotonic
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
ARMS = ("shipped", "beam3", "no_timestamps", "lead120", "tail240", "trim")


def link(destination, cuda, native, runner):
    """Link against the pinned gateway dependency graph, with no workspace edits."""
    mode = "cuda" if cuda else "asr"
    target = Path(os.getenv("CARGO_TARGET_DIR", ROOT / "target")).resolve()
    proc = subprocess.run([
        "cargo", "build", "--locked", "--offline", "--release", "--lib",
        "-p", "rt-gateway", "-p", "rt-engine", "--features", f"rt-gateway/{mode}",
        "--manifest-path", str(ROOT / "Cargo.toml"), "--target-dir", str(target),
        "--message-format=json-render-diagnostics",
    ], check=True, stdout=subprocess.PIPE, timeout=1200)
    names = ("whisper_rs", "serde_json", "rt_engine")
    libs = {name: set() for name in names}
    # Cargo can split each dependency into its own build directory. Use
    # precisely the search paths from this invocation, including proc macros.
    dependencies = set()
    for line in proc.stdout.splitlines():
        item = json.loads(line)
        if item["reason"] != "compiler-artifact":
            continue
        dependencies.update(Path(p).parent for p in item["filenames"]
                            if p.endswith((".rlib", ".so", ".dylib", ".dll")))
        name = item["target"]["name"]
        if name not in libs:
            continue
        if name == "whisper_rs" and ("cuda" in item["features"]) != cuda:
            continue
        libs[name].update(p for p in item["filenames"] if p.endswith(".rlib"))
    if any(len(files) != 1 for files in libs.values()):
        raise RuntimeError("Expected one matching rlib for each decoder dependency")

    with tempfile.TemporaryDirectory() as folder:
        main = Path(folder) / "main.rs"
        main.write_text(runner)
        (main.parent / "native.rs").write_text(native)
        cmd = ["rustc", "--edition=2021", "-O", "--cfg", 'feature="whisper"']
        cmd.extend("-Ldependency=" + str(directory) for directory in sorted(dependencies))
        if cuda:
            cmd.extend(["--cfg", "probe_cuda", "-Lnative=/usr/local/cuda/lib64"])
        for name, files in libs.items():
            cmd.extend(["--extern", name + "=" + files.pop()])
        subprocess.run([*cmd, str(main), "-o", str(destination)], check=True, timeout=150)


def build(destination, cuda):
    # Alter only an ephemeral copy. Guard anchors so decoder changes force
    # review rather than silently comparing identical binaries.
    source = ROOT / "crates/local-asr/src"
    native = (source / "native.rs").read_text()
    anchor = "let mut params = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });"
    margin = "margin(mono.len(), done, self.cuda)"
    if native.count(anchor) != 1 or native.count(margin) != 1 or "set_initial_prompt" in native:
        raise RuntimeError("Review the final probe against the changed production decoder")
    native = native.replace(margin, "margin(mono.len(), done, self.cuda || !cfg!(probe_cuda))")
    native = native.replace(anchor, """
        crate::CALLS.fetch_add(1, crate::Relaxed);
        let arm = crate::ARMS[crate::ARM.load(crate::Relaxed)];
        let mut params = FullParams::new(if arm == "beam3" {
            SamplingStrategy::BeamSearch { beam_size: 3, patience: -1.0 }
        } else {
            SamplingStrategy::Greedy { best_of: 1 }
        });
        if arm == "no_timestamps" {
            params.set_no_timestamps(true);
        }
    """)
    runner = (source / "lib.rs").read_text() + "\n" + Path(__file__).with_suffix(".rs").read_text()
    link(destination, cuda, native, runner)


def fixtures(voice, require_match):
    import heldout_voice as held
    from continuous_voice import SILENCE, audio, require

    # Independent contrasts, including near-homophones, unrelated ordinary
    # questions, literal requests, negation and reported speech.
    controls = (
        held.Case("other", "Which train came first?"),
        held.Case("other", "Was it before noon?"),
        held.Case("other", "What state is that in?"),
        held.Case("other", "Where should we meet?"),
        held.Case("other", "How much does it weigh?"),
        held.Case("other", "Can you repeat the address?"),
        held.Case("other", "Is it once a month?"),
        held.Case("other", "Which platform is mine?"),
        held.Case("negative", "Did she say open notes?"),
        held.Case("negative", "Do not launch the editor."),
        held.Case("negative", "I closed the browser."),
        held.Case("negative", "Never move the calculator."),
        held.Case("command", "Open the calculator.", actions=("open_app.calculator",)),
        held.Case("command", "Please open notes.", actions=("open_app.notes",)),
        held.Case("command", "Focus the browser.", actions=("focus_app.browser",)),
        held.Case("command", "Maximize the editor.", actions=("snap_window.editor.maximize",)),
        held.Case("stop", "Stop."),
        held.Case("stop", "Cancel."),
    )
    saved = ROOT / "docs" / f"remote-wide-{voice}.jsonl"
    archived = {r["turn"]: r for r in map(json.loads, saved.read_text().splitlines()) if "turn" in r}
    # Keep the original Piper fragments first and in the archived order.
    cases = held.CASES + controls
    with patch.object(held, "CASES", cases):
        synth = held.piper_audio() if voice == "piper" else audio
    for i, case in enumerate(cases, 1):
        if case.kind == "restart":
            continue  # Interrupted and never committed in the archived session.
        frames, _ = held.synthesize(case, synth)
        pcm = b"".join(frames)
        digest = sha256(pcm).hexdigest()
        source = "held" if i <= len(held.CASES) else "control"
        reference = case.text.replace("|", " ")
        matched, recorded = None, None
        if source == "held":
            old = archived[i]
            require(old["reference"] == reference and old["expected"] == list(case.actions),
                    "archived references do not match the synthetic corpus")
            matched = old["pcm_sha256"] == digest
            require(matched or not require_match, "different synthesized PCM from the retained recordings")
            recorded = " ".join(old["heard"])
        # Approximate silence already buffered by a previous turn except on
        # new-mic boundaries, as in the earlier acoustic padding experiment.
        lead = 0 if i == 1 or cases[i - 2].kind == "restart" else 15
        yield dict(voice=voice, source=source, turn=i, kind=case.kind,
                   reference=reference, expected=list(case.actions), archived_pcm=matched,
                   archived_text=recorded, pcm_sha256=digest, raw=lead * SILENCE + pcm + 60 * SILENCE)
    silence = 60 * SILENCE
    yield dict(voice=voice, source="control", turn=0, kind="silence", reference="",
               expected=[], archived_pcm=None, archived_text=None, pcm_sha256=sha256(silence).hexdigest(),
               raw=silence)


def summarize(rows, group):
    from continuous_voice import report

    for arm in ARMS:
        pairs = [(row["arms"]["shipped"], row["arms"][arm]) for row in rows]
        chosen = [a for _, a in pairs]
        edits = sum(a["errors"] for a in chosen)
        count = sum(row["words"] for row in rows)
        times = sorted(a["ms"] for a in chosen)
        report(summary=True, voice=rows[0]["voice"], group=group, arm=arm, n=len(rows),
               varied=sum(row["eligible"] for row in rows),
               exact=sum(not a["errors"] for a in chosen),
               edits=edits, words=count, wer_pct=round(100 * edits / count, 2) if count else None,
               improved=sum(a["errors"] < b["errors"] for b, a in pairs),
               worse=sum(a["errors"] > b["errors"] for b, a in pairs),
               bad_policy=sum(not a["policy_ok"] for a in chosen),
               new_bad_policy=sum(b["policy_ok"] and not a["policy_ok"] for b, a in pairs),
               changed_actions=sum(a["actions"] != b["actions"] for b, a in pairs),
               unexpected_actions=sum(a["unexpected"] for a in chosen),
               unexpected_stops=sum(a["stopped"] and row["kind"] != "stop"
                                    for a, row in zip(chosen, rows)),
               stop_misses=sum(not a["stopped"] and row["kind"] == "stop"
                               for a, row in zip(chosen, rows)),
               blank=sum(not a["text"].strip() for a in chosen),
               matching_partial=sum(a["partial_match"] for a in chosen),
               calls=sum(a["calls"] for a in chosen),
               median_ms=round(median(times), 3), p95_ms=times[math.ceil(.95 * len(times)) - 1],
               median_delta_ms=round(median(a["ms"] - b["ms"] for b, a in pairs), 3))


def describe(case, result, args):
    from asr_sweep import errors
    from continuous_voice import FRAME, require
    from score_voice import words

    raw = case.pop("raw")
    spans = result["spans"]
    require(spans, "missing VAD spans")
    pcm = bytearray()
    varied = False
    last = 0
    for span in spans:
        start, end = span["start"], span["end"]
        require(last <= start < end <= len(raw) // FRAME, "invalid boundary")
        last = end
        pcm.extend(raw[start * FRAME:end * FRAME])
        eligible = (end - start) * 20 <= args.max_ms
        varied |= eligible
        expected = set(ARMS) if eligible else {"shipped"}
        require(set(span["outputs"]) == expected, "incomplete or misaligned comparison")
    reference = words(case["reference"])
    arms = {}
    for arm in ARMS:
        # Long spans always take the identical shipped path. Do not charge
        # another decode or imply that a different arm was measured on them.
        outputs = [s["outputs"].get(arm, s["outputs"]["shipped"]) for s in spans]
        text = " ".join(o["text"] for o in outputs).strip()
        actions, early, stopped, unconfirmed = [], [], False, False
        for o in outputs:
            policy = o["policy"]
            actions.extend(a["label"] for a in policy["actions"])
            early.extend(a["label"] for a in policy["actions"] if a["early"])
            if policy["stopped"]:
                # The engine interrupts on both a stop command and a blank
                # final. A blank result alone cannot verify a spoken stop.
                stopped = bool(o["text"].strip())
                unconfirmed = not stopped and case["kind"] != "silence"
                break
        unexpected = sum((Counter(actions) - Counter(case["expected"])).values())
        correct = not unconfirmed and actions == case["expected"] and stopped == (case["kind"] == "stop")
        arms[arm] = dict(text=text, errors=errors(reference, words(text)), actions=actions,
                         early=early, stopped=stopped, unexpected=unexpected, policy_ok=correct,
                         unconfirmed=unconfirmed,
                         partial_match=any(o["policy"]["partial_match"] for o in outputs),
                         calls=sum(o["calls"] for o in outputs), ms=sum(o["us"] for o in outputs) / 1000)
    return dict(**case, words=len(reference), eligible=varied, gated_sha256=sha256(pcm).hexdigest(),
                gated_ms=len(pcm) // 48, segments=len(spans),
                partials=sum(s["updates"] for s in spans), arms=arms)


def stream_cases(command, env, cases, args, describe_row=describe):
    from continuous_voice import Check, report, require

    voice = cases[0]["voice"]
    rows = []
    # The runner loads, warms up and only then reads stdin to EOF. A private
    # unnamed file avoids blocking on a full stdin pipe during model startup.
    # Keep one process per voice to preserve state, order and arm rotation.
    with tempfile.TemporaryFile() as pcm:
        for case in cases:
            pcm.write(struct.pack("<I", len(case["raw"])))
            pcm.write(case["raw"])
        pcm.seek(0)
        start = last = monotonic()
        stop = start + args.timeout_seconds
        proc = subprocess.Popen(command, stdin=pcm, stdout=subprocess.PIPE, env=env)
        try:
            pending = bytearray()
            with selectors.DefaultSelector() as selector:
                selector.register(proc.stdout, selectors.EVENT_READ)
                while True:
                    stall = last + args.stall_seconds
                    remaining = min(stop, stall) - monotonic()
                    if remaining <= 0 or not selector.select(remaining):
                        raise Check("voice timeout" if stop <= stall else "no completed clip before stall timeout")
                    block = os.read(proc.stdout.fileno(), 65536)
                    if not block:
                        break
                    pending.extend(block)
                    require(len(pending) <= 1024 * 1024, "oversized ASR result")
                    while b"\n" in pending:
                        line, _, pending = pending.partition(b"\n")
                        result = json.loads(line)
                        index = len(rows)
                        require(index < len(cases) and result["index"] == index,
                                "duplicate or misaligned ASR result")
                        row = describe_row(cases[index], result, args)
                        report(**row)
                        rows.append(row)
                        now = monotonic()
                        print(json.dumps(dict(voice=voice, completed=len(rows), total=len(cases),
                                              elapsed_s=round(now - start, 2),
                                              step_s=round(now - last, 2))),
                              file=sys.stderr, flush=True)
                        last = now
            require(not pending, "truncated ASR result")
            status = proc.wait(timeout=min(5, max(0, stop - monotonic())))
            require(status == 0, f"ASR probe exit {status}")
            require(len(rows) == len(cases), "incomplete recording")
        except (Exception, KeyboardInterrupt) as exc:
            report(status="failed", voice=voice, completed=len(rows), total=len(cases),
                   elapsed_s=round(monotonic() - start, 2),
                   reason=str(exc) if isinstance(exc, Check) else type(exc).__name__)
            raise
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.stdout.close()
            proc.wait(timeout=5)
    return rows


def run(probe, args):
    from continuous_voice import report

    mode = "cuda" if args.cuda else "cpu"
    stages = "final" if args.final_only else "partials"
    env = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    if args.cuda:
        env.update({k: os.environ[k] for k in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH") if k in os.environ})
    digest = sha256()
    with probe.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    report(offline=True, backend=mode, probe_sha256=digest.hexdigest(),
           arms=ARMS, max_ms=args.max_ms, with_partials=not args.final_only,
           timeout_seconds=args.timeout_seconds, stall_seconds=args.stall_seconds)
    for voice in args.voice:
        cases = list(fixtures(voice, args.require_match))
        report(voice=voice, cases=len(cases), archived=sum(c["source"] == "held" for c in cases),
               matching_pcm=sum(c["archived_pcm"] is True for c in cases))
        command = [str(probe), str(args.model), mode, str(args.max_ms), stages]
        rows = stream_cases(command, env, cases, args)
        for name, group in [
            ("all", rows),
            ("eligible", [r for r in rows if r["eligible"]]),
            ("held", [r for r in rows if r["source"] == "held"]),
            ("follow", [r for r in rows if r["kind"] == "follow"]),
            ("unrelated", [r for r in rows if r["kind"] == "other"]),
            ("safety", [r for r in rows if r["kind"] in {"negative", "revision", "command", "stop", "silence"}]),
        ]:
            if group:
                summarize(group, name)
    report(status="completed")


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    hardware = parser.add_mutually_exclusive_group(required=True)
    hardware.add_argument("--cpu", action="store_true")
    hardware.add_argument("--cuda", action="store_true")
    binaries = parser.add_mutually_exclusive_group()
    binaries.add_argument("--probe", type=Path, help="Use this precompiled binary. Never compile.")
    binaries.add_argument("--build-only", type=Path, help="Write a probe and exit before synthesis.")
    parser.add_argument("--model", type=Path, default=os.getenv("RT_WHISPER_MODEL"))
    parser.add_argument("--voice", nargs="+", choices=("espeak", "piper"), default=["espeak"])
    parser.add_argument("--max-ms", type=int, default=3000, help="Change only segments up to this duration.")
    parser.add_argument("--timeout-seconds", type=int, default=1200, help="Per-voice probe limit (default 1200).")
    parser.add_argument("--stall-seconds", type=int, default=120, help="Limit without a completed clip (default 120).")
    parser.add_argument("--final-only", action="store_true", help="Fast pass without interim action history.")
    parser.add_argument("--require-match", action="store_true", help="Require identical archived synthetic PCM.")
    args = parser.parse_args()
    if not 500 <= args.max_ms <= 5500 or len(set(args.voice)) != len(args.voice):
        parser.error("Set 500–5500 ms and use each voice once.")
    if not 1 <= args.timeout_seconds <= 1800 or not 1 <= args.stall_seconds <= 300:
        parser.error("Set a per-voice limit of 1–1800 seconds and a stall limit of 1–300 seconds.")
    if not args.build_only and not (args.model and args.model.is_absolute() and args.model.is_file()):
        parser.error("Provide an absolute Whisper model path.")
    return args


if __name__ == "__main__":
    args = options()
    if args.build_only:
        build(args.build_only.resolve(), args.cuda)
    elif args.probe:
        run(args.probe.resolve(strict=True), args)
    else:
        with tempfile.TemporaryDirectory() as directory:
            probe = Path(directory) / "rt-asr-finals"
            build(probe, args.cuda)
            run(probe, args)
