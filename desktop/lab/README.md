# Voice Lab

The browser connects through a private SSH forward to `rt-lab` on Prime.
[H200 v3](qwen4/README.md) serves Qwen4 on loopback port 8080 through its
native Chat Completions API. The picker shows **H200 v3 · Qwen4-35B-A3B-FP8**.
The older H200 adapter and [vLLM](QWEN.md) use port 8001.
Whisper large-v3-turbo runs through whisper.cpp with CUDA.
Kokoro-82M runs in a Python PyTorch worker on CUDA. The Rust audio
gateway on port 9041 serves both. A separate Python Silero worker estimates
speech activity on CPU. Rust manages the streaming audio, turn boundaries,
interruptions, conversation history, tool calls and speech playback queue.
The browser sends typed text or microphone audio to the lab. Whisper can
show partial transcripts during speech. Only the final transcript goes to
the selected chat model. Each completed sentence goes straight to Kokoro
while generation continues. The **First phrase** and **Later phrases**
limits also break up long stretches without punctuation. The browser starts
Web Audio on the first buffer and schedules later buffers in order. At the
start of a reply, Rust checks up to 300 ms for leading quiet below about
−60 dBFS. It retains 16 ms before the first sound and all later pauses.
The first audio timing event includes `leading_quiet_trimmed_ms`.

## Speaking while the agent works

- **Speech detection → End of speech** defaults to 350 ms. Silero checks
  32 ms frames, so 352 ms of detected silence normally ends a request.
  Increase it if pauses inside a sentence split your request. A pause is
  an acoustic boundary, with no second model judging whether you are done.
- You can start the next instruction while Whisper finalizes the previous
  one, the model streams or a tool runs. Speech transcribes independently.
  The current turn owns desktop input. While waiting for that turn to
  finish, a transcript appears as **Queued**.
  Up to six spoken requests can be finalizing or waiting. Further requests
  show an error. **Timing** shows how long a turn spent waiting.
- **Interrupt voice replies** is on by default. Speaking over a reply silences
  the older voice. A voice onset by itself leaves tool execution alone.
  With interruption off, new speech detection pauses during audio playback
  and the configured echo tail. An utterance already underway keeps recording.
  During playback the default gate needs 180 ms of speech at 0.65 confidence.
  Older A/B profiles and reload drafts get interruption enabled once. New
  saved settings can turn it off again.
- **Interruption → Interrupt tools on a new transcript** defaults on with
  voice interruption. Every accepted spoken follow-up can supersede an
  active tool loop, including unrelated speech. A partial transcript alone
  never does. Turn this off for strictly ordered back-to-back requests.
  The next request retains the original user text and tool receipts,
  including explicit cancellations and any uncertain delivery. Images
  from the interrupted turn expire. Automatic attachment takes a fresh
  frame. Raw trace records the handoff and Timing names the new turn.
  Previously posted input cannot be undone. An input with uncertain
  delivery must be checked before repeating it.
- **Stop** or **Esc** cancels active and queued work, mutes the mic and ends
  sharing. It cannot undo a click already sent. Sending typed text or playing
  a voice sample also replaces pending work.

**Chat model** starts with Qwen4. With a server-side `OPENAI_API_KEY_RT`,
you can also select GPT-6 Luna, GPT-6.1 Terra, GPT-6.2 Sol, GPT-6.3 Astra
or GPT-5.4 Nano. Mute the mic and finish the current turn before switching.
A switch clears the model conversation
and ends any screen share. The previous conversation stays visible in the
tab. OpenAI only receives new text, tool results and images after selection.
Audio processing stays on Prime. There is no automatic provider fallback.

## Chat and tools

Each Qwen request to `/v1/chat/completions` has one system message, the retained
conversation and the latest user message. The same 16 functions are
listed in the top-level `tools` array every time. Tool choice is `auto`
until the turn reaches its action limit. The final summary uses `none`.
Rust passes through the entered text or final transcript. An attached JPEG
is an image part of the same user message.
When sharing is active, View Window is enabled and this turn has no image,
the system message states that a current view is missing and asks the
model to call `view_window` for screen tasks. This is visible in Raw trace.
The model still chooses the tool. An assistant statement by itself cannot
post input or confirm that any action took place.

Qwen may return text, native function calls or both. Voice Lab appends one
assistant message for the round, then matches each tool result by
`tool_call_id`. V3 restarts IDs each round. Raw trace keeps the engine IDs
and shows the unique IDs used in history under `client_tool_call_ids`.
Names and arguments stay intact. Only assistant text goes to speech synthesis.

OpenAI uses the Responses API with `store: false` and low reasoning effort.
Tool results use `function_call_output` with the original `call_id`, including
the actual screenshot as `input_image`. The sampling controls apply to Qwen.
The token limit includes reasoning tokens on OpenAI. Both providers choose
their own calls. An answer without a screenshot may be mistaken. Check
**Raw trace** for the image reference before relying on a visual claim.

**Sampling · Qwen only → Reasoning effort** toggles the Qwen request field
`reasoning_effort` between `low` and `none`. The custom engine defaults to
`none` and uses greedy decoding. vLLM defaults to `low`. Saved A/B settings
override these defaults. The change applies on the next turn. Check **Timing**
for the first token and, if reasoning came first, the first text or tool token.
**Conversation → Maximum reply tokens** defaults to 512 for both providers.

- **Share view** selects an entire display, window or browser tab. With
  **Attach every turn** checked (the default), the browser sends a screenshot
  to Prime with each spoken or typed turn, including unrelated questions.
  If you choose an OpenAI model, it receives the image with your words in the
  first request. See the thumbnail in chat or the attachment in **Raw trace**.
  The browser captures typed turns on Send. For speech, capture begins at
  end detection and overlaps final transcription when the agent is free.
  A waiting turn takes its screenshot after the previous turn finishes so
  it can see changes made by the first action. A rejected transcript
  discards the pending image on Prime without sending it to the chat model.
  Voice samples skip capture.
- Uncheck **Attach every turn** to return to on-demand capture. The
  **View Window** tool can request another screenshot in either mode.
  Disabling View Window in **Tools** also disables automatic capture.
  **Stop sharing** ends capture and clears retained screen images.
- **Show Click** puts a three-second ring on the shared Mac display. It
  never moves the mouse or returns a marked screenshot. Both input switches
  can stay off. The browser checks the share, dimensions and pixels around
  the target locally. The menu app confirms the panel is visible. A stale
  target, ambiguous display, upload, window or tab produces a tool error.
- Choose **Share view → Entire Screen** for pointing or input. With several
  monitors, the selected screen must have a unique aspect ratio. The lab
  matches the actual capture dimensions, even with Chrome on another display.
  For real input, choose one of the following switches. Selecting either
  clears the other grant. A failed switch leaves input off.
  - **Allow clicks only** permits left clicks at explicit coordinates. It uses
    `~/Applications/Voice Lab Clicks.app` on a single display and
    `~/Applications/Voice Lab Controls.app` on extended desktops.
  - **Allow mouse & keyboard** uses `~/Applications/Voice Lab Controls.app`
    for all pointer and keyboard input, including left clicks. This switch
    alone is enough. It lets the model send real input to the focused app
    without further prompts during the share.
    A passive version check runs when an entire screen is shared. It never
    requests a grant or posts input. A version 1 helper can be authorized for
    basic input while lacking the native `hotkey` command, F-keys and window
    layout. The lab reports `controls_update_required` for those operations
    and rejects a batch containing one before sending its first input.
    Changing the permission switch cannot update an old binary.
  - **Window titles & layout** appears after mouse and keyboard access.
    It separately authorizes listing and arranging app windows entirely
    within the shared display on the current Space, including covered
    windows. Titles and bounds go to the selected model on a window list
    call and stay in text history. Minimized windows, other Spaces and
    windows spanning displays are outside this scope. Turning layout
    off revokes this grant and invalidates old frames.
  - **Remember controls** saves a successful choice in this browser.
    **Share + clicks** or **Share + mouse & keyboard** shows what will be
    restored after you choose an entire screen and the Mac passes a new
    check. Uncheck **Remember controls** or use **Forget controls** to reset.
  - If macOS denies access, the helper reveals itself in Finder and opens
    Settings. Add the matching helper under **Device Control and Data Access**
    or **Accessibility**, enable it, then check the switch again. No rebuild
    or browser restart is needed. **Stop sharing** revokes both switches.
- When you share a whole display, a mint agent cursor starts at its center.
  It glides to the target when the Mac posts input. The tip pulses on
  clicks, turns amber for a drag and shows a blue arrow that moves in the
  scroll direction. For wheel events the launcher samples the Mac pointer
  at the helper's acknowledgement. The overlay ignores mouse events and
  input never waits for animation. Reduce Motion skips the glide.
  The cursor fades after 30 idle seconds and resumes at its last position.
  Ending the share clears it. A temporary point or red X for a stale or
  busy target leaves the agent cursor in place.
  A blue arrow or mint pulse confirms dispatch only. Check the resulting
  view to see whether the intended control responded. The activity row
  shows the requested delta and target in 0–1000 coordinates.
  After updating the launcher, choose **Quit Voice Lab** from its waveform
  menu and open **Open Voice Lab** once to load the new indicators.
- Input requires a fresh full-display frame from the current turn captured
  with the corresponding permission. An upload, tab or window cannot authorize
  input. A targeted click, drag or scroll compares the target area against current
  screen pixels before dispatch. A click consumes the pointer target. After a
  successful click, keyboard calls can continue on that same frame for the
  rest of the turn, within the original 12-second lifetime and the same
  **Allow mouse & keyboard** grant. A second standalone click needs a fresh
  capture. A native receipt confirms event posting only. Request a fresh view
  to verify the effect or check focus before entering sensitive text.
- **Tools** switches control execution. The model sees disabled tools and
  receives an error such as `tool_disabled` or `sharing_not_enabled` when
  it calls one. **Tools → Tool rounds per turn** limits how many consecutive
  model responses can request tools. A single response can contain several calls.

### Extended tools

The model can navigate several pages from a single request. Each call
receives its own tool result, and the model gets another round to choose
its next step. A final answer without calls ends the turn. Nothing adds
user messages, clicks on the model's behalf or automatically retries input.

With **Attach every turn** and **Screenshots → Attach screen after actions**
on, the final click, completed drag, scroll, key press, typed text or sequence containing
these operations can return the resulting screen with the input receipt.
If the target changed, the lab can return a fresh image with the rejection
so the model can reconsider. A new image never proves the action succeeded.
An `input_posted` receipt confirms that the helper posted input. When the
lab has both screenshots for a single drag, it compares visible edges
around the grab point at the requested displacement. Matching motion yields
`verified: true` with `observed_drag.dx_px` and `dy_px` in screenshot pixels.
This confirms movement near the pointer. It cannot identify a window by name.
Identical valid captures yield `screen_unchanged: true`. Ambiguous matches,
missing frames and mixed operations leave verification absent. Expand the
action in chat to see the full receipt and frame IDs. If the images show
no change around either endpoint on two consecutive identical drags,
the lab blocks further matching attempts on that frame chain and reports
`no_progress` with zero input posted.

The voice queue skips a standalone “Done” following a tool. The original
reply stays visible in chat and the raw trace.

In either capture mode the model can request a new screen explicitly
by ending an action with `get_screen`. A typical navigation step looks like

```json
{"commands":[{"op":"click","x":327,"y":250},{"op":"get_screen"}]}
```

The browser waits for visible changes to settle up to **Max screen wait**
(600 ms by default). A verified window placement can move a covered window
without changing visible pixels. In that case the browser can finish after
a newly presented frame and a quiet sample. Clicks, scrolling and navigation
still wait for visible changes or the time limit. **Screen after action** in
**Timing** separates browser wait and capture durations. These measurements
stay out of the model's messages. Only the final JPEG leaves the browser. A later
`view_window` can refresh a page that's still loading. **Timing** records
the input acknowledgement and screen arrival separately. **Raw trace**
shows the returned image alongside its tool result. For each model request,
the newest two images on Qwen or eight on OpenAI fit within a separate
image count limit. Older calls and receipts keep their text.

Use **action** for sequences that do not need a new model observation
between steps. Its `commands` array contains up to 16 objects. Each object
has an `op` and that tool's arguments. For example, this single call selects
the text in the focused control, then replaces it.

```json
{
  "commands": [
    {"op":"hold","key":"cmd"},
    {"op":"press","key":"a"},
    {"op":"release"},
    {"op":"text","text":"Hello"}
  ]
}
```

Rust checks every command and its tool switch before sending one request
to the browser. The browser runs the commands in order through the same
local helpers. It checks permissions before starting, then rechecks the share
and targeted pixels during execution. Each step waits for local acknowledgment
without a model call or network round trip to Prime. The remaining commands
stop on the first error. Posted input is irreversible. The result lists
the completed count, one-based failure index when known and a status and
duration for each attempted step. **Raw trace** retains the original list.
**Timing** includes each step and tracks the first click even if the sequence
continues.

If a valid sequence ends in `get_screen` but lacks a current input frame,
the tool returns the requested image alongside `fresh_screenshot_required`.
The receipt keeps `completed: 0` and `input_posted: false`. Only a new model
call can send the input. A malformed sequence or disabled capture cannot
use this recovery path.

All input, drawing and timer operations below work in an action. The
combined delay budget is 10 seconds. There is no nesting. `view_window`
and `show_click` stay separate, as do the two window functions. Request a new view when a later step depends
on the result of an earlier one. A click reserves its frame for the current
sequence. Multiple clicks require **Allow mouse & keyboard**. The original
click-only helper accepts one explicit left click per frame.

The individual functions are also available. When the model returns several
calls together, a failure skips the remaining calls with `prior_call_failed`,
except for `release`. The default limit is eight tool rounds and the hard
limit is 16 function calls per turn. Once the budget is used, the lab shows a
notice and sends the results for a final text-only reply. The raw request
includes the same tool definitions with `tool_choice: "none"`.

| Function | Arguments and behavior |
| --- | --- |
| `move` | `x,y` on the same 0–1000 scale as `show_click`, from top left. Continues a drag. |
| `click` | Optional `button` is left (default), right or middle. Include both `x,y` or omit both for the cursor. |
| `drag` | Give `x,y` and `to_x,to_y` for a full press, move and release with the same button options as click. Both Drag and Move must be enabled. To move a window up, start on the title bar and decrease `to_y`. Only inside an `action` sequence can you omit the destination for a separate move and release. |
| `scroll` | Signed pixel `dy` (negative down, positive up), optional `dx` (positive right). Maximum 10,000 per axis. Supply both `x` and `y` to move inside a pane first. This requires Move and no held mouse button. Omit both to scroll at the cursor. |
| `list_windows` | No arguments. Returns up to 24 windows in front-to-back order with ID, app, title and work area bounds. |
| `set_window_frame` | Supply a recent `window_id` with `x,y,width,height` on a 0–1000 work area excluding the menu bar and Dock. Each listed ID can be used once within 12 seconds. Separate calls can share a model response. Success requires readback from Accessibility and WindowServer. |
| `hotkey` | Send one complete shortcut, e.g. `{"modifiers":"cmd","key":"tab"}`. Separate multiple modifiers with `+`. Requires Hotkey, Hold and Press. |
| `press`, `hold` (sequence only for `hold`) | `key` is a named key or character. Physical character positions follow US ANSI. Use `text` for literal Unicode. |
| `text` | `text` is up to 2048 UTF-8 bytes. Release held keys first. |
| `release` | Optional `key` or `button`. Empty arguments release everything held by the helper. |
| `sleep` | `ms` defaults to 250. Affects only the active sequence. |
| `wait` | Supply either `timestamp` (absolute Unix milliseconds) or `ms` (relative delay). A past time returns immediately. Both timers accept delays up to 10 seconds and return `now_ms`. |
| `draw` | `commands` draws on a click-through layer over the shared display. Drawing requires a full screen share and the installed helper. Leave input off for drawing only. |

Keys include `backspace`, `cmd`, `ctrl`, `delete`, `down`, `up`, `end`,
`enter`, `escape`, `fn`, `home`, `left`, `right`, `option`, `page down`,
`pageup`, `shift`, `space`, `tab` and `f1` through `f12`. Function-key
behavior depends on macOS settings. Every `hold` must be released inside
the same action sequence. The entire sequence is validated before dispatch. The browser releases holds at turn end, cancellation or
disconnect. The Mac helper also releases after five seconds of input inactivity.

Drawing coordinates use **screenshot pixels**. A signed component is relative
to the previous position of that tool. Separate commands with semicolons or
newlines. One call accepts up to 4096 UTF-8 bytes, 64 commands and 256 points.

```text
text1 [color] [size] X,Y: TEXT
bg on [color]
bg off
bg move [@speed] X,Y ...
bg down [color] [width] [@speed]
bg up
pen [color] [width] [@speed] X,Y ...
selection X,Y ...
selection copy
selection cut
selection paste [X,Y]
eraser [width] [@speed] X,Y ...
angle DEG
clear
```

Colors accept common names or hex. Speed is picture pixels per second.
Animation is capped at eight seconds per batch and a new call finishes
the previous animation. `bg move` moves a virtual pen, leaving a stroke
while down. Selection uses a rectangle or polygon on the overlay. Cut,
copy and paste share a private drawing clipboard. They leave the Mac
clipboard and the app underneath untouched. Angle rotates text and pasted
selections. **Clear drawing** erases the overlay. Stopping the share
also clears it.

## Debugging

**Raw trace** shows chronological JSON in the browser. It includes the
transcript source, active settings, share state, request bodies, assembled
streamed responses, native calls and results, and final displayed text.
A request shows the system prompt, messages or input items, tool
definitions and sampling settings sent to the API. Qwen's tokenizer
renders that request using the model's chat template inside vLLM.
Each request includes a single top-level `tools` array. The definitions
stay available on follow-ups and after a tool returns. They do not accumulate
as extra turns. **Model input** shows how many images went with that request.
**No tool calls** means the model answered without invoking a tool.

Chat pairs each call with its result in one row. Expand it for arguments
and the full result. **Text only · No tool calls** means the model took no
action on this turn, regardless of what it said. The visible system prompt
asks the model to report an action only after a matching success this turn.
The lab does not force calls or rewrite the model's answer.

**Details** shows each model request, response, call and result inline.
Images on later requests show which turn supplied them. Select an image to
inspect the exact JPEG the browser sent and select it again to zoom. Expand
a row for JSON. **Raw trace** includes a gallery and **Jump to tool…** for
each call and result. The JSON substitutes matching `[image:ID]` references
for JPEG bytes and excludes authorization headers and binary audio.
For rejected OpenAI requests, the error in chat includes the provider code
and parameter path when available. The `provider_error` event in Raw trace
also identifies the request ID, model and round. The provider's free-form
error text is excluded because it can repeat sensitive request data.

**Conversation** keeps six complete prior turns by default. **Screenshots**
keeps images from two prior turns by default. Zero expires images after the
current turn. The text history retains its original user and assistant
messages and paired tool calls and results. Each screenshot is limited
to 1536 pixels on its longer side and 360 KiB. Adjust resolution, JPEG quality,
timeout and the number of visible debug images separately. **Keep frames in
trace** defaults to eight unique images, configurable up to 32. Reducing this limit expires older
previews without changing the images sent to the model.

The trace stays in the tab with limits of 1,024 inline rows, 2,048 events and
16 MiB of JSON. **Clear trace** clears that debug view. It leaves the model's
conversation intact. Stopping sharing clears retained screenshots while
preserving the text of calls and results.

Open `~/Applications/Open Voice Lab.app` to launch the browser. Choose
**Reopen Voice Lab** in the waveform menu for a new authenticated tab.
**Quit Voice Lab** disconnects the tunnel and local helper.
Opening a bare localhost URL cannot connect a new tab.

**Reload lab in this tab** and ordinary Chrome reload start a new chat
with the selected model and tuning preserved. Microphone, sharing and input
start off. A remembered choice requires a new share. Chrome keeps the private link in memory in a tab-specific shared
worker while the document reloads. If the worker is gone or the browser
doesn't keep it alive, use **Reopen Voice Lab**.

## Speech to click timing

**Timing** streams the current turn. Select any of the last 24 turns,
choose **Expand** for the full log, or **Copy log** for tab-separated
timings. The panel starts collapsed on shorter screens.

- **Elapsed ms** uses the server's monotonic clock from the estimated last
  voiced frame or arrival of a typed request. **Gap ms** measures time since
  the preceding step on the main path. Speech playback runs in parallel.
- Follow end detection, final transcription, each model request, the first
  stream event, the first text or argument delta, the complete call, dispatch
  and result. Each round is numbered. The summary totals end detection,
  final ASR, model time and tool round trips through the first posted click.
- **Screenshot attached** shows browser capture time. For speech, **wait**
  measures any additional server delay after transcription for that screenshot.
  A zero wait means the screenshot was ready when the model needed it.
- The browser separately estimates **Speech → click ack** from the mic
  callback covering the last voiced sample to the Mac helper's reply.
  **Send → click ack** starts at typed submission. Browser time is already
  included in the server tool round trip. The exact physical end of speech,
  mouse event time and resulting visual change are unknown.

### Speech to click comparison, December 22, 2026

[Trial data](../docs/voice-lab-speech-to-click.csv) from Chromium on Prime
uses generated speech asking for one click on the blue Save button, a
1280 × 720 test display, real Whisper and OpenAI requests with low reasoning
effort, and a simulated mouse. Each trial starts a fresh conversation with
the screenshot attached. Five alternating Nano and Sol pairs at 530 ms
preceded five Sol trials at 350 ms.

| Model | End of speech setting | Median server time to click receipt | Clean trials |
| --- | ---: | ---: | ---: |
| GPT-6.2 Sol | 530 ms | 1,709 ms | 5/5 |
| GPT-5.4 Nano | 530 ms | 2,863 ms | 2/5 |
| GPT-6.2 Sol | 350 ms | 1,430 ms | 5/5 |

Time starts at the estimated last voiced frame and includes unsuccessful
attempts before the first successful mouse receipt, even for off-target
coordinates. A clean trial requires one click attempt within the test's
coordinate tolerance and a successful follow-up. Nano requested another
screenshot in all five trials. It failed two coordinate checks and retried
in one trial whose final coordinates were unrecorded. A shorter silence
threshold can split a real speaker's turn. These trials predate the change
of the lab default from 530 to 350 ms.

### GPT-6 comparison and back-to-back commands

In a [second series of 15 trials](../docs/voice-lab-gpt6-clicks.csv), all
three models used the same 350 ms setting and low reasoning effort. Model
order rotated between runs. The first delta measures time from the first
model request. Click time starts at the last voiced frame and includes any
extra model requests. All 15 simulated clicks passed.

| Model | Median first delta | Trials requesting another screenshot | Median click receipt |
| --- | ---: | ---: | ---: |
| GPT-6 Luna | 577 ms | 4/5 | 2,212 ms |
| GPT-6.1 Terra | 1,585 ms | 3/5 | 3,259 ms |
| GPT-6.2 Sol | 788 ms | 0/5 | 1,427 ms |

Single-command latency does not measure whether a second instruction
survives. Before queueing, in one Luna replay per condition the lab heard “Click the blue
Save button once” followed by “Now click the red Cancel button once.”
With a 600 ms gap and interruptions enabled, both were transcribed but
the second canceled the first before its click. With interruptions disabled
only Save was transcribed and clicked. At 1,800 ms with interruptions on,
the fake mouse recorded both clicks, although the first turn was interrupted
before a click receipt appeared in the server log.

### Continuous listening and sentence playback, December 22, 2026

In Chromium on Prime, the same generated commands 600 ms apart produced
one Save and one Cancel receipt in order with both Sol and Luna, once with
interruptions on and once with them off. All eight simulated clicks hit
the expected buttons. Holding the first simulated click open until the
second transcript arrived also passed with Sol. Turn two requested a fresh
screen after turn one finished. A separate Stop test canceled the held
click and the queued command. These tests used synthetic audio and pixels.

In a ten-sentence Sol replay on the deployed lab, the first sentence reached
the voice queue 632 ms after typed submission. The first audio reached the
server at 749 ms and the model finished at 2,029 ms. Chromium's Web Audio
clock showed playback underway 1,060 ms before model completion. This is
one observation in a remote browser, excluding laptop transport and speaker
latency. A separate generated question spoken during a voice sample stopped
playback and got a new spoken response without restarting the mic.

### Qwen4 serving and tool accuracy on the H200

[Direct vLLM trials](../docs/voice-lab-qwen4.csv) on December 22 used a
single H200 alongside the speech service. The benchmark sent the lab's
three tools and synthetic inputs over loopback. The CSV excludes warm-ups
and includes failed trials. Blank fields indicate unavailable measurements.

With reasoning off, the original eager server produced one valid 128-token
text completion at 9.3 tokens/s. The other two tried to click during a
story prompt. The first three 128-token text runs with decode CUDA graphs
all passed at a median 204.2 tokens/s after the first token, or 169.4
tokens/s including prompt processing. Median time to a complete image-based
click call fell from 8,719 to 598 ms across three trials each. These are
model timings. The benchmark never posts mouse events.

In the larger comparison, each row used 10 screenshot requests and 10
click requests with temperature 0.7 and top P 0.9. Click success requires
one complete tool call with coordinates inside the synthetic target.
The last column is the median response time for valid click calls.

| Reasoning | Token limit | Screenshot calls | Clicks on target | Click call |
| --- | ---: | ---: | ---: | ---: |
| None | 220 | 2/10 | 9/10 | 455 ms |
| Low | 220 | 10/10 | 5/10 | 468 ms |
| Low | 512 | 10/10 | 9/10 | 553 ms |

The default uses low reasoning with a 512-token cap. Lowering temperature
to 0.1 gave 6/10 correct clicks with that cap. At 1.0 and top P 0.95 the
result was 8/10. With reasoning off, a separate set of 10 story prompts
produced one unrelated click and one screenshot request. Low reasoning
produced no calls on the 10 story prompts. These are small synthetic tests.
Leave **Allow clicks** off for inspection and pointing.

Five fresh Chromium sessions on Prime then replayed the same spoken request
to click the blue Save button with Qwen set to low and 512 tokens. All five
posted one simulated click on target. The browser measured 1,876.5, 1,469,
1,187.5, 1,010.7 and 1,324.5 ms from the last voiced sample to acknowledgement.
The median trial broke down as follows.

| Stage | Duration |
| --- | ---: |
| Detect the pause | 352 ms |
| Finalize Whisper, capturing the screen in parallel | 129 ms |
| Model request to first reasoning token | 149 ms |
| First reasoning token to first tool fragment | 408 ms |
| Finish the click call | 220 ms |
| Dispatch and receive simulated receipt | 24 ms |

The server clock measured 1,282 ms total. The browser estimate includes
capture callback and transport timing. These sessions did not measure
network latency to the Mac or time to a visible desktop change.

## Running on Prime

For the custom image use the [H200 setup](qwen4/README.md). The commands
below start the vLLM configuration.

Use a private GPU sandbox. The tested server configuration uses an H200,
the BF16 checkpoint at revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`
and vLLM `0.36.0rc1.dev565+g1c9ba07d4` with Qwen4 support. The model server, audio gateway
and browser use independent random 32-byte secrets encoded as hex in
private files. Serve only on loopback and start the jobs detached.
For OpenAI, supply `OPENAI_API_KEY_RT` to the Rust lab process only, through
the server environment. Keep it out of the browser, URLs and logs.

```sh
# From desktop/ in the sandbox with Qwen4 downloaded to /root/qwen4
umask 077
RT_QWEN_PROFILE=graphs nohup bash lab/serve_qwen4.sh </dev/null >/tmp/rt-vllm.log 2>&1 &
echo $! >/tmp/rt-vllm.pid

# From desktop/ with the speech service already running on port 9041
cargo build --locked --release -p rt-gateway --features voice-lab --bin rt-lab
export RT_LAB_PORT=8123 RT_LAB_PYTHON=/root/voice/bin/python
export RT_LAB_TOKEN="$(cat ~/.rt-lab-token)" RT_GATEWAY_TOKEN="$(cat ~/.rt-lab-gateway)"
export RT_QWEN_KEY="$(cat ~/.rt-qwen-key)"
nohup target/release/rt-lab </dev/null >/tmp/rt-lab.log 2>&1 &
```

See [Qwen serving and benchmarks](QWEN.md) for prerequisites and direct
vLLM measurements using generated images.

On the Mac, store the sandbox ID in `target/voice-lab-id` and port in
`target/voice-lab-port`. From the desktop directory, build the click helper
and install the browser shortcut.

```sh
xcrun --sdk macosx swiftc -target "$(uname -m)-apple-macosx13.0" -swift-version 6 -O lab/Pointer.swift -o target/voice-pointer
target/voice-pointer --self-test
python3 -B lab/install_client.py
open "$HOME/Applications/Open Voice Lab.app"
```

The installer builds the menu launcher. On first install or explicit upgrade
it compiles Controls from source and runs its offline self-test before signing.
Ordinary updates verify and preserve the installed Controls app. For a native
upgrade, `python3 -B lab/install_client.py --upgrade-controls` backs up and
replaces a changed Controls helper. Changing the locally
signed binary can invalidate its macOS grant. Browser and server
changes alone do not require a helper rebuild. When upgrading from the old
command-line helper, use the new tab opened by the updated launcher once.

For a tested server running alongside the previous one, put its loopback
port (8123, 8124 or 8125) in `target/voice-lab-port` and run
`python3 -B lab/install_client.py --update-connection`. This checks that the
installed shortcut, transport and sandbox match, saves the previous connector
and port under `~/Library/Application Support/Realtime Voice/Lab/Backups`,
and switches the next connection. To move to a replacement sandbox, also
update `target/voice-lab-id`, run the checkout connection check below, then
use `python3 -B lab/install_client.py --update-connection --switch-sandbox`.
Changed files are backed up, including the old ID. Existing tunnels stay
on their original sandbox. Reopen Voice Lab from the Mac menu after the
switch. The signed apps and their permissions stay in place.

Use `python3 -I -B lab/connection_check.py` before switching, then repeat
with `--installed` afterwards. It checks the real SSH tunnel, compares the
five browser files with the checkout and reads the local helper protocol.
It closes the test connection without opening a browser, asking for access
or posting input. Protocol 1 means basic input. Protocol 2 includes window
layout and native shortcut support. Neither version number confirms a grant.

## Checks

Run `python3 -I -B lab/native_release_check.py` on the Mac to rehearse
packaging, installing and recovering the previous helper in a temporary
directory. Add `--archive target/Voice-Lab-Controls-v2.zip` to keep a signed
candidate. The rehearsal compares the extracted executable and property
list with the staged app and verifies the signature. Restoring those files
does not guarantee macOS will restore a permission.

For a passive Mac check, run the following from the desktop directory.
It briefly displays the cursor and checks motion, action feedback, bursts,
idle expiry with a shortened test timeout, resumption and dismissal.
No clicks or key presses are posted.

```sh
python3 -B -m unittest lab.test_pointer.PointerBridge lab.test_pointer.PointerClient lab.test_launcher
xcrun --sdk macosx swiftc -swift-version 6 -parse-as-library lab/InputIndicator.swift lab/indicator_check.swift -o target/indicator-check
target/indicator-check --active-screen-check
```

For a Mac window placement check, use the standalone test below. It creates
two mouse-transparent windows behind the current app, checks the layout
against WindowServer, rejects stale requests and closes both windows. The
test writes only to its own AppKit windows. It cannot confirm cross-process
Accessibility permission or other apps' responses to AX writes.

```sh
xcrun --sdk macosx swiftc -swift-version 6 -warnings-as-errors -parse-as-library lab/WindowControls.swift lab/window_native_check.swift -o target/window-native-check
target/window-native-check
```

Run `cargo test --locked --release -p rt-gateway --features voice-lab --bin rt-lab`.
On Prime set `RT_LAB_PORT` and use the voice environment's Python interpreter.

Run the browser and model checks together against an isolated H200 lab
with its own token and port. The lab must already be running with the
custom Qwen engine. Run from `desktop/` on Prime.

```sh
umask 077
# Match the private test server. For the older adapter use qwen4-h200.
export RT_QWEN_ENGINE=qwen4-h200-v3 RT_LAB_PORT=8125
nohup /root/voice/bin/python -Bu lab/harness_check.py </dev/null >harness-check.log 2>&1 &
```

The runner writes one JSON result per check and exits unsuccessfully if
any scenario fails or times out. The Mac is simulated. This suite cannot
certify macOS permissions, actual window movement, or real display latency.

- `lab/window_check.py` runs the covered-window layout scenario in Chromium.
  It requires the model to identify both windows and checks their resulting
  bounds in a simulated Mac. It also checks revocation and remembered access.
- `lab/settle_check.py` checks fresh frames after layout, delayed navigation,
  revoked capture, and exact input counts on a synthetic display.
- `lab/interrupt_actions_check.py` runs a live model and speech stack against
  a simulated Mac. A spoken Escape interrupts an eight-second batch.
  The test checks the actual next model request, fresh screenshot, matched
  call and receipt, zero queued time, a single Escape and a still-active mic.
- `lab/chat_check.py` checks a multimodal conversation, a fresh screenshot,
  call IDs, tool results, retention, speech and an ordinary math turn.
- `lab/scroll_check.py` uses a real model and an isolated Chromium menu.
  It checks wheel targeting, the menu's scroll offset, the activity row
  and the updated JPEG in the next model request. No Mac input is sent.
- `lab/drag_check.py` asks a real model to clear an annotation, then move
  a synthetic window. It checks the title bar hit, direction, release,
  updated JPEG and next model request without using Mac input. Run with
  `RT_DRAG_ONLY=1` to remove the previous drawing turn, or `RT_DRAG_STUCK=1`
  to keep the window fixed and check for false success or repeated input.
- `lab/navigation_check.py` uses a real model and a synthetic browser display.
  One request must navigate two delayed page transitions and read a random
  word on the destination. It checks actual JPEG colors and both providers'
  tool history formats. Set `RT_BENCH_MODEL` to choose the model.
- `lab/trace_check.py` exercises the Raw trace dialog and frame inspection
  in Chromium and compares displayed data with WebSocket events. This live
  model check also fails if Qwen answers the fresh screenshot question
  without calling `view_window`.
- `lab/model_check.py` switches Qwen → Sol → Astra → Qwen and checks isolation.
- `lab/qwen_effort_check.py` switches Qwen between low and no reasoning in
  one browser conversation. It checks the actual model requests and requires
  a native screenshot call to return `sharing_not_enabled`.
- `lab/sequence_controls_check.py` exercises 16 steps in one browser request,
  preflight, failed shortcuts, consumed frames and Stop during a wait.
- `lab/controls_check.py` uses a synthetic display, scripted calls and a
  fake local input endpoint with real browser encoding. It checks permissions,
  chords, drag release, drawing dimensions, disabled tools, Stop and stale frames.
- `lab/live_controls_check.py` uses real inference against that synthetic
  display and input endpoint. Set `RT_BENCH_MODEL` for model selection.
- `lab/click_check.py` tests consent, stale frames, revocation and point-only
  behavior with a simulated display and mouse.
- `lab/live_tool_check.py` uses Sol to click and then point on a synthetic
  display in Chromium. It checks that Sol can still answer after sharing
  ends and the images are removed. No real mouse events are sent.
- `lab/calendar_check.py` asks Sol to read a circled date, point to it and
  point again. It checks both markers with mouse control off and submits
  a fourth turn after the first screenshot expires.
- `lab/timing_check.py` sends generated speech through Whisper and Sol, then
  checks the timing log, simulated click receipt and an unrelated typed
  follow-up. It verifies fresh images on both first requests. Set
  `RT_ON_DEMAND=1` for the on-demand comparison. Set `RT_BENCH_MODEL` to
  another offered model, or `RT_ENDPOINT_MS=300` to test a shorter pause.
  For Qwen set `RT_BENCH_MODEL=Qwen/Qwen4-35B-A3B` and
  `RT_QWEN_EFFORT=none` or `low`. A posted click can still miss the target. The test checks the
  coordinates and rejects extra click attempts.
- `lab/sentence_check.py` checks that Web Audio starts during a long model
  stream and before the final text delta.
- `lab/barge_check.py` speaks through a fake microphone during playback and
  verifies the sample stops and a spoken response follows.
- `lab/sequence_probe.py` replays two generated commands on a fake display,
  verifies both click receipts in order, forces a queued turn, and checks
  Stop clears the queue. Set `RT_BENCH_MODEL` to change the default of Sol.
- `lab/reload_check.py` tests reconnect, three Chrome reloads, the lab refresh button,
  the selected model and end-of-speech setting, and an unauthenticated tab.
  It requires the API model picker but makes no model requests.
- `lab/test_launcher.py` checks the menu launcher's reopen and quit commands
  with a simulated connection.
- `lab/test_pointer.py` exercises the Mac loopback bridge with test pipes.
  On a Mac with the helper installed it also checks native permission twice
  without showing a dialog or sending any mouse events. Set `RT_TEST_OVERLAY=1`
  to check transparent panel geometry and dismissal. Set `RT_TEST_MARKER=1`
  to briefly show a passive marker on a single display and verify its window
  position and dismissal through WindowServer. The probe checks geometry
  without reading screen pixels.
- `lab/check.py` tests synthetic mic input, speech, images and reloading.
- `lab/tools_check.py` checks tool discovery and missing share errors.
- `lab/overlap_check.py` evaluates on-demand screenshots, desktop markers
  and follow-up clicks on the exposed part of a covered window.
- `lab/extended_check.py` checks cross-display pointing, ambiguous display
  errors, click-only scope and restoring or forgetting a control choice.
- `lab/points_check.py` tests desktop markers and revocation. Set `RT_TEST_MONITOR=1`
  for a synthetic monitor and speech.
- `lab/display_check.py` checks full display capture using Xvfb and a test
  window outside Chromium.
