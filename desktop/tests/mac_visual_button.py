"""Opt-in tests on a Mac connected to a private vision sandbox.

Use Python 3.10+ with -IB. Supply only trusted release test binaries built
locally from this tree. --synthetic-only tests reviewed answers and button
proposals using compiled fixtures without window access. --host-test also
creates two AppKit fixtures and needs existing Accessibility access. Neither
captures a display, accepts an image path or passes credentials to the host.
"""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging/macos"))
import connect

FLAGS = ["--ignored", "--exact", "--nocapture"]
HOST = "platform::ax_fixture::visual_model_under_panel"
POINT = "vision::tests::private_gpu_owned_button"
PASS = b"test result: ok. 1 passed"


class Failure(Exception):
    """Fixed diagnostic text. Never print child output or credentials."""


def stages(error):
    return [(step.decode(), code.decode(), int(us))
            for step, code, us in re.findall(
                rb"^AX_OWNED trial=[01] stage=([A-Z_]{1,24}) code=([A-Z_]{1,48}) elapsed_us=(\d{1,10})$",
                error, re.M) if code != b"BEGIN"]


def diagnostic(error):
    log = stages(error)
    if log:
        return ", ".join(f"{step} {code} ({us} us)" for step, code, us in log[-5:])
    line = re.search(rb"macos_ax_fixture\.rs:(\d+):", error)
    site = int(line[1]) if line else 0
    # No native names, addresses, control values or image bytes in diagnostics.
    cases = ("Unexpected activation", "Cannot verify the same visible button",
             "Document changed", "Window changed", "Control changed",
             "Button is unavailable", "Fixture not visible", "timed out",
             "Activation failed", "Press unavailable", "Accessibility denied",
             "Mac is locked", "Verify button position", "Cancelled",
             "Window is no longer", "unexpected EOF", "Too many windows",
             "Visual test target", "Assertion failed", "assertion")
    tag = next((tag for tag in cases if tag.encode() in error), "unknown")
    code = re.search(rb"Accessibility error (-?\d+)", error)
    return f"line {site}, {tag}" + (f" AX {int(code[1])}" if code else "")


def check(success, reason):
    if not success:
        raise Failure(reason)


def frame(host):
    end = monotonic() + 12
    data = bytearray()
    while len(data) <= 500_000:
        ready, _, _ = select.select([host.stdout], [], [], max(0, end - monotonic()))
        check(ready, "Fixture rendering timed out")
        block = os.read(host.stdout.fileno(), 65536)
        if not block:
            error = host.stderr.read(8192)
            raise Failure(f"Fixture stopped before rendering at {diagnostic(error)}")
        data.extend(block)
        if block.endswith(b"\n"):
            match = re.search(rb"(?m)^TEST_BUTTON_JPEG ([a-zA-Z0-9+/=]{1,491520})\n\Z", data)
            if match:
                return match[1]
    raise Failure("Oversized fixture")


def app_run(app, env, test, pattern, data=b""):
    child = subprocess.run([app, *FLAGS, test], input=data, capture_output=True,
                           cwd=env["HOME"], env=env, timeout=18)
    if child.returncode or PASS not in child.stdout:
        if b"synthetic button label did not match" in child.stderr:
            raise Failure("Model returned an unexpected label")
        raise Failure(f"{test} failed")
    rows = re.findall(pattern, child.stdout, re.M)
    check(len(rows) == 1, "Missing test result")
    groups = rows[0] if isinstance(rows[0], tuple) else (rows[0],)
    return [int(value) for value in groups]


def native(args, clean, private, verify):
    host_env = dict(clean, RT_TEST_AX="1", RT_TEST_OWNED_BUTTON="1", RT_TEST_OWNED_MODEL="1")
    with subprocess.Popen([args.host_test, *FLAGS, HOST], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
                          cwd=clean["HOME"], env=host_env) as host:
        try:
            image = frame(host)
            verify()
            x, y, elapsed = app_run(args.app_test, private, POINT,
                                    rb"^TEST_BUTTON_POINT (\d+) (\d+) (\d+)$", image + b"\n")
            verify()
            check(0 <= x <= 1000 and 0 <= y <= 1000, "Out of range")
            start = monotonic()
            result, error = host.communicate(f"{x} {y}\n".encode(), timeout=10)
            native_ms = round(1000 * (monotonic() - start), 2)
            if host.returncode or PASS not in result:
                raise Failure(f"Native verification failed at {diagnostic(error)} for ({x}, {y})")
            proof = re.findall(rb"^Model point (\d+) (\d+), native center (\d+) (\d+), "
                               rb"Editor presses 1, Cover presses 0$", result, re.M)
            check(len(proof) == 1 and list(map(int, proof[0][:2])) == [x, y], "No proof of press")
            times = {name.lower() + "_us": us for name, code, us in stages(error)
                     if (name in ("RESOLVE", "ACTIVATE") and code == "OK")
                     or (name == "CALLBACK" and code == "CONFIRMED")}
            check(len(times) == 3, "Missing native callback diagnostics")
            return dict(x=x, y=y, model_ms=elapsed, native_with_cleanup_ms=native_ms,
                        center=list(map(int, proof[0][2:])), editor=1, cover=0, **times)
        finally:
            if host.poll() is None:
                # EOF lets the fixture tear down its two owned children.
                try:
                    host.communicate(timeout=6)
                except subprocess.TimeoutExpired:
                    host.kill()
                    host.communicate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sandbox")
    parser.add_argument("--app-test", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--host-test", type=Path)
    mode.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    check(sys.platform == "darwin" and re.fullmatch("[a-z0-9]{16,48}", args.sandbox),
          "Requires macOS and a Prime sandbox ID")
    args.app_test = args.app_test.resolve(strict=True)
    check(re.fullmatch("realtime_desktop-[a-f0-9]{16}", args.app_test.name), "Use a Cargo app test binary")
    if args.host_test:
        args.host_test = args.host_test.resolve(strict=True)
        check(re.fullmatch("rt_host-[a-f0-9]{16}", args.host_test.name), "Use a Cargo host test binary")

    def stop(*_):
        raise KeyboardInterrupt

    with ExitStack() as stack:
        ev = connect.signal_pipe(stack, stop)
        ssh, port = connect.tunnel(args.sandbox)
        stack.callback(connect.close, ssh)
        key = connect.read_token(ssh, lambda: None, ev)
        monitor = connect.watch_ssh(ssh, ev, stack)
        profile = connect.health(ssh, monitor, port, key, "qwen", True)
        check(profile in connect.PRIVATE_VISION, "Private visual profile required")

        def verify():
            connect.require_tunnel(ssh, monitor)

        clean = dict(HOME=stack.enter_context(TemporaryDirectory()), PATH="/usr/bin:/bin")
        private = dict(clean, HOME=stack.enter_context(TemporaryDirectory()), NO_PROXY="*",
                       RT_REMOTE_PROFILE=profile, RT_REMOTE_API_KEY=key, RT_REMOTE_MODEL="qwen",
                       RT_REMOTE_BASE_URL=f"http://127.0.0.1:{port}/v1")
        if args.host_test:
            private["RT_TEST_OWNED_MODEL"] = "1"
        for _ in range(args.repeat):
            if args.synthetic_only:
                verify()
                elapsed, = app_run(
                    args.app_test, private, "session::tests::private_gpu_reviewed_card",
                    rb"^Reviewed synthetic card verified in (\d+) ms from share to answer$")
                print(json.dumps(dict(share_to_answer_ms=elapsed)), flush=True)
            verify()
            ms, x, y = app_run(args.app_test, private, "vision::tests::private_gpu_point_card",
                               rb"^point_ms=(\d+) x=(\d+) y=(\d+)$")
            print(json.dumps(dict(timer_ms=ms, x=x, y=y)), flush=True)
            verify()
            elapsed, decisions, presses = app_run(
                args.app_test, private, "session::point::tests::private_gpu_point_reviews",
                rb"^review_ms=(\d+) decisions=(\d+) simulated_presses=(\d+)$")
            print(json.dumps(dict(review_ms=elapsed, decisions=decisions,
                                  simulated_presses=presses)), flush=True)
            verify()
            rejected, veto = app_run(args.app_test, private, "vision::tests::private_gpu_missing_buttons",
                                     rb"^missing_rejected=(\d+) local_color_veto=(\d+)$")
            check(rejected + veto == 2, "Missing button verified")
            print(json.dumps(dict(no_usable_point=rejected, local_color_veto=veto)), flush=True)
            if args.host_test:
                print(json.dumps(native(args, clean, private, verify)), flush=True)
            verify()


if __name__ == "__main__":
    try:
        main()
    except Failure as error:
        sys.exit(str(error))
    except (Exception, KeyboardInterrupt) as error:
        sys.exit(f"Visual test stopped ({type(error).__name__})")
