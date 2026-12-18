"""Paced, preview-only acoustic regression across speakers and background noise.

Requires NumPy and websockets. Generate cached samples once per voice so both
conditions and any candidate builds receive exactly the same speech. The test
never turns on --live or connects to a planner.
"""
import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

spec = importlib.util.spec_from_file_location(
    "voice_eval", Path(__file__).resolve().parents[1] / "crates/engine/voice_eval.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
# These are separate from the command model's training and word-prefix suites.
replay.CASES = [
    ("Open the calculator and open notes.", ["open_app.calculator", "open_app.notes"]),
    ("Open the editor on the right.", ["open_app.editor", "snap_window.editor.right"]),
    ("Please open the browser.", ["open_app.browser"]),
    ("Focus the editor.", ["focus_app.editor"]),
    ("Put the browser on the left.", ["snap_window.browser.left"]),
    ("Open the terminal.", ["open_app.terminal"]),
    ("Open the calculator.", ["open_app.calculator"]),
    ("Show the desktop.", ["describe_desktop"]),
    ("Open notes.", ["open_app.notes"]),
    ("Maximize the editor.", ["snap_window.editor.maximize"]),
    ("Please don't open the terminal.", []),
    ("Do not move the browser.", []),
    ("What happens if I open the editor?", []),
    ("She asked me to open the calculator.", []),
    ("Show me how to open notes.", []),
    ("Maybe we can open the browser later.", []),
    ("I said not to open the editor.", []),
    ("The calculator is already open.", []),
    ("Never open the terminal.", []),
    ("Cancel.", []),
]


# Open questions and interrupted hypotheses exercise latency without granting
# any planner or native-host access. The replay engine consumes these traces.
if os.getenv("RT_CONVERSATION_CORPUS") == "1":
    replay.CASES = [(text, []) for text in (
        "What is the capital of France?",
        "Why is the sky blue?",
        "Do you know what time the train leaves tonight?",
        "How do I write a friendly reminder for a late invoice?",
        "Can you think of three names for a new bakery?",
        "Could you summarize what I was saying before?",
        "Let's make a list of things to pack for a walk in the rain.",
        "What would be a good plan for a weekend trip to the coast?",
        "Give me an example of how to get started.",
        "Is there a faster way to get this done?",
        "How long will it take?",
        "Thank you.",
    )]


def samples(args):
    # Key the speech cache by the model and the complete ordered corpus.
    fingerprint = hashlib.sha256(Path(args.voice).read_bytes() +
                                 json.dumps(replay.CASES).encode()).hexdigest()
    path = Path(args.cache) / (fingerprint + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        encoded = [np.frombuffer(raw, dtype="<i2") for raw in replay.synthesize(args.python, args.voice)]
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            np.savez(stream, *encoded)
        os.replace(stream.name, path)
    rng = np.random.default_rng(711291)
    with np.load(path, allow_pickle=False) as bundle:
        for key in bundle.files:
            data = bundle[key].astype(np.float64)
            if args.snr:
                # Additive Gaussian noise including the 1.1 s silence tail.
                # SNR uses the RMS of the generated utterance before padding.
                amplitude = np.sqrt(np.mean(data[:-55*480]**2)) * 10**(-args.snr / 20)
                data += rng.normal(0, amplitude, len(data))
            yield np.clip(np.rint(data), -32768, 32767).astype("<i2").tobytes()


async def run(args):
    audio = list(samples(args))
    print(json.dumps(dict(voice=Path(args.voice).name, whisper=Path(args.whisper).name,
                          snr_db=args.snr or None, count=len(audio),
                          sha256=hashlib.sha256(b"".join(audio)).hexdigest())), flush=True)
    env = {"PATH": os.environ["PATH"], "RT_WHISPER_MODEL": args.whisper}
    process = subprocess.Popen([args.binary, "--launcher"], env=env,
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        url = process.stdout.readline()
        await asyncio.wait_for(replay.evaluate(url, audio), 180)
    finally:
        process.stdin.close()
        try:
            process.wait(5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", required=True)
    parser.add_argument("--voice", required=True)
    parser.add_argument("--whisper", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    parser.add_argument("--snr", type=int, default=0)
    asyncio.run(run(parser.parse_args()))
