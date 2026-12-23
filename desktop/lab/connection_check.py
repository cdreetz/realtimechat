"""Mac release smoke check. Real private tunnel and passive helper discovery only."""
import argparse
from contextlib import ExitStack
from http.client import HTTPConnection
from pathlib import Path
import re
import runpy
import time
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SUPPORT = Path.home() / "Library/Application Support/Realtime Voice/Lab"


class Checked(Exception):
    pass


def check(installed):
    folder = SUPPORT if installed else ROOT
    script = folder / "lab/connect.py"
    if script.read_bytes() != (ROOT / "lab/connect.py").read_bytes():
        raise RuntimeError("Installed connector differs from this checkout")
    sandbox = (folder / "target/voice-lab-id").read_text().strip()
    if not re.fullmatch("[a-z0-9]{24}", sandbox) or sandbox != (ROOT / "target/voice-lab-id").read_text().strip():
        raise RuntimeError("Unexpected sandbox")
    connector = runpy.run_path(str(script))
    with ExitStack() as cleanup:
        process, port = connector["tunnel"](sandbox)
        cleanup.callback(connector["transport"].close, process)
        origin = f"http://127.0.0.1:{port}"

        def inspect(url):
            # Intercept the launch in memory. Never open a tab or print a URL.
            suffix = url.removeprefix(origin.encode() + b"/#")
            match = re.fullmatch(rb"[a-f0-9]{64}\.([0-9]{1,5})\.([a-f0-9]{64})", suffix)
            if not match:
                raise RuntimeError("Launcher did not attach a private helper")
            for asset in ("index.html", "lab.js", "pointer.js", "timing.js", "timing.css"):
                conn = HTTPConnection("127.0.0.1", port, timeout=4)
                try:
                    conn.request("GET", "/" if asset == "index.html" else "/" + asset)
                    response = conn.getresponse()
                    if response.status != 200 or response.read() != (ROOT / "lab" / asset).read_bytes():
                        raise RuntimeError(f"Unexpected server asset: {asset}")
                finally:
                    conn.close()
            conn = HTTPConnection("127.0.0.1", int(match[1]), timeout=3)
            try:
                body = match[2] + f" {time.time_ns() // 1000} capabilities".encode()
                conn.request("POST", "/action", body=body,
                             headers={"Content-Type": "text/plain", "Origin": origin})
                response = conn.getresponse()
                protocol = response.getheader("X-Voice-Lab-Protocol")
                status = response.read()
                if (response.status != 200 or response.getheader("X-Voice-Lab-Helper") != "VoiceLabControls"
                        or (protocol, status) not in (("1", b"controls_update_required"), ("2", b"ready"))):
                    raise RuntimeError("No verified response from the Controls bridge")
                print(f"Private tunnel and five browser assets match. Controls protocol {protocol}.")
            finally:
                conn.close()
            raise Checked

        with patch.dict(connector["open_lab"].__globals__, {"browser": inspect}):
            try:
                connector["open_lab"](process, port, cleanup)
            except Checked:
                return
            raise RuntimeError("Launcher ended before verification")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--installed", action="store_true", help="Check the installed connection")
    check(parser.parse_args().installed)
