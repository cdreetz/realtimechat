"""Run the Voice Lab release checks against an isolated Qwen server on Prime.

Uses synthetic displays and audio only. The server and its private services
must already be running. Each child gets an independent browser or socket.
"""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic

from qwen_contract import PICKER, wire_effort, wire_model


CHECKS = (
    "controls_check", "sequence_controls_check", "click_check", "extended_check",
    "tools_check", "chat_check", "trace_check", "overlap_check", "live_controls_check",
    "scroll_check", "drag_check", "window_check", "settle_check", "navigation_check",
    "timing_check", "sentence_check", "barge_check", "interrupt_actions_check",
    "sequence_probe",
)


def check(name, env):
    path = Path(__file__).with_name(name + ".py")
    with subprocess.Popen([sys.executable, "-Bu", path], env=env, start_new_session=True) as child:
        try:
            return "pass" if child.wait(timeout=115) == 0 else "fail"
        except subprocess.TimeoutExpired:
            return "timeout"
        finally:
            if child.poll() is None:
                # Chromium, Playwright and the test share their own process group.
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def main():
    if not sys.platform.startswith("linux") or not os.environ.get("RT_LAB_PORT"):
        raise SystemExit("Run on Prime with RT_LAB_PORT set to the isolated lab server.")
    env = dict(os.environ, RT_BENCH_MODEL=PICKER, RT_QWEN_EFFORT=wire_effort("none"))
    for key in ("PYTHONOPTIMIZE", "RT_ON_DEMAND", "RT_ENDPOINT_MS", "RT_DRAG_ONLY", "RT_DRAG_STUCK"):
        env.pop(key, None)
    failed = []
    for name in CHECKS:
        print("start", name, flush=True)
        start = monotonic()
        state = check(name, env)
        if state != "pass":
            failed.append(name)
        print(json.dumps(dict(check=name, state=state, seconds=round(monotonic()-start, 2))), flush=True)
    print(json.dumps(dict(model=wire_model(env["RT_BENCH_MODEL"]), mac="simulated",
                          passed=len(CHECKS)-len(failed), total=len(CHECKS), failed=failed)), flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
