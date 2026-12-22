# Voice Lab

The browser talks to the Rust `rt-lab` controller through a private SSH forward. The
controller calls `rt-gateway` on the same GPU host. Browser changes do not require
a Mac app build. Tuning changes apply in the current tab. Reload lab in this tab
fetches new client assets and starts a new conversation with tuning retained.
Reloading from the browser toolbar loses the private launch link.

## View and point

The conversation model receives `view_window` and `show_click` on every turn.
The tool handler checks access when called. Without a shared view or reviewed
image it returns `sharing_not_enabled` to the model using the original call ID.
It requests no pixels in this case. Each tool can consume at most one frame.
The isolated vision worker receives the current question, an optional target
label resolved from conversation and that single frame. A failure never forwards
image data to the ordinary chat model.

- Use **Share view** and choose a tab, window or entire display. The browser
  keeps the stream local. While sharing, the model can request a current still
  with `view_window`. Stop sharing, Stop, Esc and disconnect end capture.
- **Screenshot** and **Upload image** each offer an explicit one-question
  preview. Use once sends a JPEG to the private server. The image is limited
  to 1536 pixels on its longer side and 360 KiB.
- Ask “What am I looking at?” or “Point to the Save button.” The private
  vision model sees only the current frame and question. A validated
  `show_click` response marks a frozen preview. Inspect enlarges it.
  The next turn clears the preview. Coordinates range from 0 to 1000 on each
  axis measured from the top left. The marker is a suggestion and may be wrong.
- A fresh whole-monitor share on a single Mac display can also draw a
  three-second ring above other apps. The optional Mac helper only accepts
  normalized coordinates and hide. Its panel ignores mouse events.
  No point operation moves the mouse or clicks.

## Developer setup

On the provisioned Prime GPU host use the desktop directory as working
directory. The lab expects a loopback Qwen3.5-35B-A3B chat server on 8001, a
separate keyed qwen-vision instance on 8089 with prompt caching off, and the
Whisper large-v3-turbo and Kokoro workers. Use three independent random
32-byte hex tokens in private files for browser, gateway and vision.
The Python environment needs Silero VAD, Kokoro and its cached voices.

```sh
cargo build --locked --release -p rt-gateway --features cuda,voice-lab --bin rt-gateway
cargo build --locked --release -p rt-gateway --features voice-lab --bin rt-lab
export RT_LAB_PORT=8124 RT_LAB_PYTHON=/root/voice/bin/python
export RT_LAB_TOKEN="$(cat ~/.rt-lab-token)" RT_GATEWAY_TOKEN="$(cat ~/.rt-lab-gateway)"
# With the gateway running on 9041, restart just the controller after a Rust change.
nohup target/release/rt-lab </dev/null > /tmp/rt-lab.log 2>&1 &
```

On the Mac, place the active Prime sandbox ID in `target/voice-lab-id` and the
controller port in `target/voice-lab-port`. To include the desktop ring build
the helper once from the desktop directory.

```sh
xcrun --sdk macosx swiftc -target "$(uname -m)-apple-macosx13.0" -swift-version 6 -O lab/Pointer.swift -o target/voice-pointer
target/voice-pointer --self-test
./Open\ Voice\ Lab.command
```

## Checks

Run `cargo test --locked --release -p rt-gateway --features voice-lab --bin rt-lab`
and the following tests in the isolated Prime environment. Set `RT_LAB_PORT`
to match the current controller. Python tests need Playwright, Chromium,
Pillow, websockets and NumPy.

- `python lab/check.py` tests synthetic mic, speech, one-shot images and reload.
- `python lab/points_check.py` exercises window sharing, tool routing and revocation.
- `python lab/tools_check.py` checks discovery and unavailable-tool responses
  with screen sharing off and on.
- `python lab/overlap_check.py` checks a partly obscured window, a spoken-style
  correction and a subsequent nonvisual question.
- `RT_TEST_MONITOR=1 python lab/points_check.py` uses synthetic speech and
  a simulated monitor, intercepting native marker requests.
- `python lab/display_check.py` uses Xvfb and python-xlib to check that a real
  Chromium display capture includes a separate test window outside the browser.
