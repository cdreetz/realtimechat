"""Prime only. Test a real display capture on a blank Xvfb server we launch.
No personal windows, desktop connection, model call, or media API mock.
"""
import base64
import io
import os
import subprocess
from pathlib import Path

from PIL import Image
from Xlib import X, display
from playwright.sync_api import sync_playwright, expect


def check():
    if os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"):
        raise RuntimeError("This test requires an isolated, headless runner.")
    with subprocess.Popen(["Xvfb", "-displayfd", "1", "-screen", "0", "1920x1080x24",
                           "-nolisten", "tcp"], stdout=subprocess.PIPE) as server:
        try:
            address = ":" + str(int(server.stdout.readline()))
            virtual = display.Display(address)
            # Xvfb has no window manager. Chromium queries these X properties
            # when it enumerates capture surfaces and requires valid atom IDs.
            for atom in ("_NET_CLIENT_LIST_STACKING", "_NET_CLIENT_LIST", "_NET_CURRENT_DESKTOP",
                         "_NET_WM_DESKTOP", "_NET_WM_NAME", "_NET_WM_WINDOW_TYPE",
                         "_NET_ACTIVE_WINDOW", "_NET_SUPPORTED", "WM_STATE", "WM_CLASS",
                         "WM_NAME", "_NET_WM_STATE", "_NET_FRAME_EXTENTS"):
                virtual.intern_atom(atom)
            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=False, env={**os.environ, "DISPLAY": address},
                      args=["--window-position=0,0", "--window-size=1060,820",
                            "--auto-select-desktop-capture-source=Entire screen"])
                page = browser.new_page(no_viewport=True)
                token = (Path.home() / ".rt-lab-token").read_text().strip()
                port = int(os.getenv("RT_LAB_PORT","8123"))
                page.goto(f"http://127.0.0.1:{port}/#" + token)
                page.wait_for_selector("#connection.ready", timeout=20000)
                left, width = page.evaluate("[screenX, outerWidth]")
                assert left >= 0 and left + width < 1400
                # This window belongs to another X client, outside the browser.
                screen = virtual.screen()
                other = screen.root.create_window(1450, 400, 300, 240, 0, screen.root_depth,
                    X.InputOutput, X.CopyFromParent, background_pixel=0xe91c8d)
                other.set_wm_name("Non-browser test window")
                other.map()
                other.configure(stack_mode=X.Above)
                virtual.sync()
                page.locator("#capture").click()
                expect(page.locator("#use")).to_be_visible(timeout=12000)
                uri = page.locator("#thumb").get_attribute("src")
                with Image.open(io.BytesIO(base64.b64decode(uri.split(",")[1]))) as shot:
                    w,h=shot.size
                    assert w > width and abs(w/h - 16/9)<0.01
                    pixel = shot.getpixel((round(w*1600/1920),round(h*520/1080)))
                    assert all(abs(a-b)<10 for a,b in zip(pixel,(233,28,141)))
                    print(f"Browser ends at x={left+width}, external X window at x=1450..1750. "
                          f"1920x1080 display captured as {w}x{h}. External pixel {pixel} verified.")
                page.locator("#discard").click()
                browser.close()
            virtual.close()
        finally:
            server.terminate()


if __name__ == "__main__":
    try:
        check()
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("display_check.py")]
        print("Display test failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
