"""Opt-in Linux preview comparing *controller* behavior on two isolated CUDA gateways.

Run on the asr_onset_compare host with --baseline, --candidate, --pair,
--single and --binary (trusted Linux helper). Neither test server can reach a
planner. Each trial requires one early simulated action, Stop through idle,
then silence while the remainder of the input arrives. This is a stricter
test than a correct final or an opportunity to dispatch. Errors count as
misses, even if an early action is already visible. No real window or mic.
"""
import asyncio
from contextlib import ExitStack
from hashlib import sha256
import logging
import os
from pathlib import Path
import signal
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_onset_compare as probe
import early_chrome_voice as early


def schedule():
    for i, offset in enumerate(probe.OFFSETS):
        for j, name in enumerate(("single", "pair")):
            arms = probe.ARMS if (i + j) % 2 == 0 else probe.ARMS[::-1]
            yield name, offset, arms


def clip(name, path):
    pcm, _ = probe.fixture(name, path)
    return pcm[:probe.FIXTURES[name][0]]


def preview_trial(args, server, audio):
    proc, port, inode, token, _ = server

    def verify():
        probe.wire.require(proc.poll() is None and probe.wire.listener(proc.pid, port) == inode)

    row = dict(pair=True, stop_after_action=True)
    try:
        with patch.object(early.layout, "trial", early.trial):
            asyncio.run(early.layout.preview(args, audio, row, token, port, verify))
        row["passed"] = True
    except early.Check as exc:
        # Never export arbitrary helper output or text.
        row["passed"] = False
        row["failure"] = ("no_confirmed_growth" if str(exc) == "No verified action while still speaking."
                          else "preview_check")
    verify()
    keys = ("passed", "failure", "input_ms", "first_partial_ms", "dispatch_ms", "done_ms",
            "early", "growth_before_dispatch", "pair_operations", "stop_clear_ms",
            "quiet_after_stop_ms", "done_before_audio_end_ms", "max_send_lag_ms")
    return {key: row[key] for key in keys if key in row}


def main():
    parser = probe.Arguments(description=__doc__)
    for key in (*probe.ARMS, "binary", "pair", "single"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.set_defaults(tts=False)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    os.umask(0o077)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    probe.wire.require(sys.platform == "linux" and sys.byteorder == "little")
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, probe.pg.interrupted)
    signal.alarm(200)
    clips = {name: clip(name, getattr(args, name)) for name in ("single", "pair")}
    passed = {arm: 0 for arm in probe.ARMS}
    with tempfile.TemporaryDirectory(dir="/root") as temp, ExitStack() as stack:
        servers, hashes = {}, {}
        for arm, slot in zip(probe.ARMS, ("base", "wide")):
            servers[arm], hashes[arm] = probe.launch(stack, getattr(args, arm), slot, Path(temp))
        probe.wire.require(hashes["baseline"] != hashes["candidate"])
        probe.report(status="ready", gateway_sha256=hashes, helper_sha256=sha256(args.binary.read_bytes()).hexdigest())
        for name, offset, arms in schedule():
            audio = bytes(offset * 48) + clips[name]
            for arm in arms:
                result = preview_trial(args, servers[arm], audio)
                probe.report(status="preview", arm=arm, clip=name, offset_ms=offset, **result)
                passed[arm] += int(result["passed"])
    total = 2 * len(probe.OFFSETS)
    probe.report(status="complete", per_arm=total, passed=passed)
    return int(any(n != total for n in passed.values()))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Exception, KeyboardInterrupt) as exc:
        probe.report(status="failed", error=type(exc).__name__)
        sys.exit(1)
