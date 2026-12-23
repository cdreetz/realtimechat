import { SessionAudio } from "./audio.js";

const $ = id => document.getElementById(id);
const element = (tag, value) => {
  const node = document.createElement(tag);
  if (value != null) node.textContent = value;
  return node;
};
const examples = $("examples").querySelectorAll("button");
const draft = $("text");
const socketToken = "realtime.desktop.token";
const credentials = new URLSearchParams(location.hash.slice(1));
let token = credentials.get("token");
if (location.hash) history.replaceState(null, "", location.pathname + location.search);
try {
  if (token) sessionStorage.setItem(socketToken, token);
  else token = sessionStorage.getItem(socketToken);
} catch { /* A fresh URL still works with storage disabled. */ }

let socket, capabilities, mic = "off", phase = "idle", micRequest = 0;
let suspended, handshake, socketCheck;
const PULSE_MS = 1000, ECHO_TIMEOUT_MS = 4000;
let heartbeat, nextHeartbeat = 0;
// Remember an explicit mute across reconnects on this page. A fresh page
// uses the normal default, and a missing provider never changes the choice.
let preferVoice = true;
let tts = false, playing = false, acceptAudio = false;
let typedPartial = false, timer, lastPartial = 0;
let previousConnection = false;
let latestDraft = null, turnActive = false, voiceGeneration = 0;
// The server replies to each mic transition in WebSocket order. A single
// "waiting" flag lets a delayed Start → Stop pair acknowledge and then
// disconnect a newer capture before its own Start has been acknowledged.
const micTransitions = [];
let approvalTimer, displayedApproval, captured, visualPress;
let mayCapture = false;
const messages = new Map();
const actions = new Map();
const approvals = new Map();
const timings = new Map();
const dispatched = new Set();
let proposals = [];

function lostTransport() {
  if (capabilities || $("notice").hidden) notice("Can’t reach the desktop server. Reconnect or restart preview in the app.");
  endSession();
}

function connected(attempt) {
  if (!attempt || socket !== attempt) return false;
  if (attempt.readyState === WebSocket.OPEN) {
    // Check on I/O too, so a delayed timer can't admit old commands or
    // revive an expired session when callbacks resume.
    if (!heartbeat || performance.now() < heartbeat.deadline) return true;
    notice("Desktop server stopped responding. Reconnect or restart preview in the app.");
    endSession(true);
    return false;
  }
  // A closing handshake can outlive the page's ability to send Stop.
  // Don't keep devices or approvals live until the close event is delivered.
  lostTransport();
  return false;
}

function write(data) {
  if (!connected(socket)) return false;
  try { socket.send(data); }
  catch { lostTransport(); return false; }
  return true;
}

function send(message) {
  return !!capabilities && write(JSON.stringify(message));
}

function pulse(now) {
  if (now < heartbeat.next) return true;
  const id = ++nextHeartbeat;
  heartbeat.next = now + PULSE_MS;
  heartbeat.pending.set(id, now);
  return send({ type: "heartbeat", id });
}

function echo(id) {
  if (!heartbeat?.pending.has(id)) return;
  const now = performance.now();
  const sent = heartbeat.pending.get(id);
  // One echo retires that request and all older ones. A delayed duplicate
  // or unrelated activity on a stalled socket cannot renew the deadline.
  for (const pending of heartbeat.pending.keys()) {
    if (pending > id) break;
    heartbeat.pending.delete(pending);
  }
  if (now - sent < ECHO_TIMEOUT_MS) heartbeat.deadline = now + ECHO_TIMEOUT_MS;
}

function monitor(attempt) {
  if (!connected(attempt)) return false;
  let delay = PULSE_MS;
  if (heartbeat) {
    if (!pulse(performance.now())) return false;
    delay = Math.ceil(Math.min(heartbeat.next, heartbeat.deadline) - performance.now());
  }
  // Older helpers still get a local readyState check without network traffic.
  socketCheck = setTimeout(() => monitor(attempt), Math.max(1, delay));
  return true;
}

function notice(message, warning = true) {
  $("notice").querySelector("span").textContent = message;
  $("notice").hidden = !message;
  $("notice").classList.toggle("warning", !!message && warning);
  publishActivity();
}
$("dismiss").onclick = () => notice("");

const modelStates = new Map([
  ["loading", "loading"], ["warming", "warming up"], ["ready", "ready"],
  ["restarting", "restarting"], ["failed", "failed"], ["standby", "on standby"]
]);

function expandPipeline(open) {
  $("model-toggle").setAttribute("aria-expanded", String(open));
  $("pipeline").hidden = !open;
  if (open) $("pipeline").scrollTop = 0;
}

$("model-toggle").onclick = () => {
  const toggle = () => expandPipeline($("pipeline").hidden);
  if ($("examples").hidden) follow($("thread"), toggle);
  else toggle();
};

const pipelineFields = ["transcription", "planner", "voice", "background"];
const visionLabel = element("dt", "Vision");
const visionModel = element("dd");
visionModel.id = "model-vision";

function showPipeline() {
  const config = capabilities?.pipeline;
  // Older helpers have a badge but no per-stage configuration.
  $("model-toggle").hidden = !capabilities;
  $("model-toggle").disabled = !config;
  if (!config) return;
  for (const field of pipelineFields) {
    const name = typeof config[field] === "string" ? config[field].trim() : "";
    const state = field === "voice" && name ? (tts ? " · On" : " · Off") : "";
    $("model-" + field).textContent = name ? name + state : "Not configured";
  }
  const vision = typeof config.vision === "string" ? config.vision.trim() : "";
  if (vision && !visionModel.isConnected) {
    visionModel.textContent = vision;
    $("model-planner").after(visionLabel, visionModel);
  }
  const recipient = vision ? "the vision model" : "your planner";
  const screenRequirements = vision
    ? " Screen questions are off. They require macOS 14 and Screen Recording."
    : " Screen questions need macOS 14, Screen Recording and a vision planner.";
  $("local-tools").textContent = (capabilities.limited
    ? "Launch only. Open apps or list windows."
    : "Local window commands can start as you speak.") +
    (capabilities.gmail_search ? " Gmail searches require approval." : "") +
    (capabilities.screen_review ? " Review a screenshot before sharing it with " + recipient + "." :
      capabilities.live && capabilities.platform === "macos" ? screenRequirements : "") +
    (capabilities.visual_buttons ? " Try “Click the blue button on my screen.” You review the image and approve the matched button separately." : "") +
    (capabilities.forecasts ? " Forecast requests send city coordinates to the National Weather Service." :
      " Online forecasts are off.");
  $("planner-tools").hidden = !config.planner || !!capabilities.limited;
}

function clearModelStatus() {
  expandPipeline(false);
  $("model-toggle").hidden = true;
  visionLabel.remove();
  visionModel.remove();
  visionModel.textContent = "";
  for (const field of pipelineFields) $("model-" + field).textContent = "";
  for (const id of ["foreground", "background", "command-hint", "model", "platform"]) {
    $(id).textContent = "";
    delete $(id).dataset.state;
  }
}

function inference({ foreground, background }) {
  // A custom endpoint can also name a model "local". Only the managed
  // runtime sends lifecycle events. Never show a raw provider status here.
  if (capabilities?.model !== "local") return;
  if (foreground === "standby" || !modelStates.has(foreground) || !modelStates.has(background)) return;
  if ($("foreground").dataset.state === foreground && $("background").dataset.state === background) return;
  $("model").textContent = "Local GGUF";
  for (const [id, label, state] of [["foreground", "Planner", foreground], ["background", "Workers", background]]) {
    $(id).dataset.state = state;
    $(id).textContent = label + " " + modelStates.get(state);
  }
  $("command-hint").textContent = foreground === "ready" ? "" :
    capabilities.limited ? "You can still open apps." : "Window commands still work.";
}

const speechHints = new Map([
  ["reconnecting", "Reconnecting to speech recognition. The mic stays on, but speech is discarded. You can still type."],
  ["waiting", "Pause speaking. Wait for speech recognition to be ready before repeating your request."],
  ["ready", "Speech ready. Earlier audio won’t replay. Check actions before repeating your request."]
]);
const stopPhrases = new Set(["stop", "stop now", "stop everything", "cancel", "never mind", "nevermind"]);
let speechLink;

function setSpeechLink(state, phrase) {
  if (speechLink === state) return;
  speechLink = state;
  const hint = $("speech-link");
  if (state) hint.dataset.state = state;
  else delete hint.dataset.state;
  if (state === "stopped") {
    // Keep raw recognition, provider diagnostics and unknown phrases out
    // of this persistent live region, even with a mismatched helper.
    const heard = stopPhrases.has(phrase) ? `Heard “${phrase}”.` : "Heard a stop command.";
    hint.textContent = heard + " The mic is off. Select Start mic to resume.";
  } else hint.textContent = speechHints.get(state) || "";
}

function recoverSpeech(state) {
  // This is a recognizer outage behind an intact controller. Keep sending
  // fresh frames so the server can detect a pause. Never resend a turn.
  if (!capabilities?.remote || mic !== "active" || micTransitions.length || !speechHints.has(state)) return;
  if (state === "reconnecting") {
    turnActive = false;
    latestDraft = null;
    phase = "idle";
    cutSpeech();
    interruptMessages();
  } else if (!speechLink || speechLink === "ready") return;
  setSpeechLink(state);
  status();
}

// Snapshot for the debug strip and the native status item. The isolated
// WebKit observer sees only these fixed tokens, never content or audio.
// Do not report listening before the helper accepts the capture request.
function publishActivity() {
  const input = !capabilities || mic === "off" ? "off" :
    mic === "pending" || micTransitions.length ? "starting" :
    speechLink === "reconnecting" || speechLink === "waiting" ? "paused" : "listening";
  const transcribing = input === "listening" && phase === "hearing" && turnActive;
  const thinking = !!capabilities && phase === "thinking" && turnActive;
  // A final desktop launch can outlive its turn and run alongside another.
  const acting = !!capabilities && !!$("steps").querySelector("li.running");
  const review = !!approvals.size;
  const warning = $("notice").classList.contains("warning");
  const snapshot = [input, ...[transcribing, thinking, acting, playing, review, warning]
    .map(active => active ? "1" : "0")];
  const encoded = JSON.stringify(snapshot);
  const connection = $("connection");
  if (connection.dataset.activity !== encoded) connection.dataset.activity = encoded;

  function stage(id, value, state) {
    const item = $(id);
    if (item.textContent !== value) item.textContent = value;
    if (item.dataset.state !== state) item.dataset.state = state;
  }
  const live = "active", idle = "idle", alert = "waiting";
  stage("input-state", input[0].toUpperCase() + input.slice(1),
    input === "listening" ? live : input === "off" ? idle : alert);
  stage("asr-state", transcribing ? "Active" : input === "paused" ? "Paused" : "Idle",
    transcribing ? live : input === "paused" ? alert : idle);
  stage("agent-state", thinking ? "Working" : "Idle", thinking ? live : idle);
  // The headline already names the review. Keep concurrent work visible.
  stage("tools-state", acting ? "Running" : review ? "Review" : "Idle",
    acting ? live : review ? alert : idle);
  stage("output-state", playing ? "Speaking" : tts ? "Ready" : "Off", playing ? live : idle);
  $("scope").hidden = mic !== "active";
  return input;
}

function status() {
  const on = !!capabilities;
  const voice = capabilities?.voice;
  $("mic").disabled = $("stop").disabled = draft.disabled = $("stream").disabled = !on;
  $("send").disabled = !on || !draft.value.trim();
  for (const button of examples) button.disabled = !on;
  $("mic").querySelector("use").setAttribute("href", !on || voice ? "#mic-icon" : "#keyboard");
  $("mic").querySelector("span").textContent = on && !voice ? "Type" :
    mic === "pending" ? "Cancel" : mic === "off" ? "Start mic" : "Mute mic";
  $("mic").setAttribute("aria-pressed", String(mic !== "off"));
  $("speaker").disabled = !capabilities?.tts;
  $("task-toggle").hidden = !capabilities?.tasks;
  $("task-toggle").disabled = approvals.size > 0;
  $("reconnect").hidden = on || !token || !!suspended;
  $("speaker").setAttribute("aria-pressed", String(tts));
  $("speaker").title = capabilities?.tts ? "Toggle AI voice replies" : "AI voice unavailable";
  $("speaker").querySelector("span").textContent = tts ? "AI voice on" : "AI voice off";
  $("speaker").querySelector("use").setAttribute("href", tts ? "#audio-icon" : "#mute-icon");
  $("typing-hint").textContent = !$("stream").checked ? "Enter to send" :
    capabilities?.live ? "May move focus before Enter" : "Can act before Enter";

  const connected = $("connection");
  if (on) connected.dataset.remote = String(capabilities.remote === true);
  else delete connected.dataset.remote;
  connected.textContent = on ? (capabilities.remote ? "Controller connected" : "Connected") : "Disconnected";
  connected.classList.toggle("online", on);
  $("mode").textContent = !on ? "Offline" : !capabilities.live ? "Preview only" :
    capabilities.limited ? "Launch only" : "Live control";
  $("mode").parentElement.classList.toggle("live", !!capabilities?.live);
  $("list-windows").hidden = !capabilities?.live || mic !== "off";
  $("list-windows").disabled = approvals.size > 0;
  $("platform").hidden = !$("list-windows").hidden;
  const input = publishActivity();
  $("status").textContent =
    !on ? "Session ended" :
    approvals.size ? "Review action" :
    input === "starting" ? "Starting mic…" :
    speechLink === "reconnecting" || speechLink === "waiting" ? "Speech paused" :
    phase === "hearing" ? (mic === "off" ? "Reading…" : "Hearing you") :
    playing ? "Speaking" :
    phase === "thinking" ? "Working…" :
    mic === "active" ? "Listening" :
    speechLink === "stopped" ? "Microphone off" :
    voice ? "Ready to listen" : "Keyboard mode";
  $("hint").textContent = !on ? "Open the session link from the desktop app." :
    (!capabilities.live ? "Your desktop won’t change." :
      capabilities.limited ? "Launch only. I can open apps and list windows. Moving them requires Live control." :
      "I can move windows and check controls." + (capabilities.screen_review ? " Screenshots need your approval." : "")) +
    (capabilities.remote ? " Audio, text and action results go to your inference server." :
      capabilities.local_asr ? " Speech recognition runs locally." :
      voice ? " Mic audio goes to the speech API." : " Speech API is off.") +
    (capabilities.api_voice && tts ? " Spoken replies go to the voice API." : "");
}

const audio = new SessionAudio({
  frame({ pcm, rms }) {
    if (!capabilities || mic !== "active") return;
    // Don't send an old command after a network stall. 12 KiB is ~250 ms.
    if (socket.bufferedAmount > 12288) {
      failMic("Microphone stopped because the connection fell behind.");
      return;
    }
    // A background WebKit view may throttle timers during hands-free use.
    // Live worklet frames share the same cadence, never one ping per frame.
    if (heartbeat && !pulse(performance.now())) return;
    if (write(pcm)) scope(rms);
  },
  micError: failMic,
  playing(active) { playing = active; status(); }
});

function cutSpeech() {
  acceptAudio = false;
  audio.clear();
}

function supportsMicPrepare() {
  return capabilities?.remote === true && capabilities.mic_prepare === true;
}

function stopMic(notify = true, event) {
  const request = micRequest++;
  // Preparation owns no capture and generates no mic acknowledgement.
  // Stop and disconnect already invalidate the reservation server-side.
  if (notify && mic === "pending" && supportsMicPrepare()) send({ type: "mic_cancel", id: request });
  if (notify && mic === "active" && send({ type: "mic", enabled: false })) micTransitions.push(false);
  audio.stopMic();
  mic = "off";
  setSpeechLink(event?.reason === "spoken_stop" ? "stopped" : undefined, event?.phrase);
  scope(0, true);
  status();
}

function failMic(message) {
  stopAll();
  notice(message);
}

$("mic").onclick = async () => {
  if (!capabilities?.voice) {
    draft.focus();
    return;
  }
  if (mic !== "off") return stopMic();
  clearTimeout(timer);
  latestDraft = null;
  if (typedPartial) stopAll();
  if (!capabilities?.voice) return;
  notice("");
  const request = ++micRequest;
  const prepare = supportsMicPrepare();
  setSpeechLink();
  mic = "pending";
  status();
  try {
    // Only an explicit Start click can warm the private speech connection.
    // The helper cannot consume audio until this same request is granted.
    if (prepare && !send({ type: "mic_prepare", id: request })) return stopMic(false);
    if (!await audio.startMic() || request !== micRequest) return;
    mic = "active";
    const command = prepare ? { type: "mic_start", id: request } : { type: "mic", enabled: true };
    if (!send(command)) return stopMic(false);
    micTransitions.push(true);
    status();
  } catch (error) {
    if (request === micRequest) {
      stopMic();
      notice("Can’t start the mic. " + error.message + " You can still type.");
    }
  }
};

function setVoice(enabled) {
  ++voiceGeneration;
  tts = enabled;
  send({ type: "tts", enabled });
  if (!tts) cutSpeech();
  showPipeline();
  status();
}

function unlockVoice() {
  const generation = voiceGeneration;
  if (tts) audio.unlock().catch(error => {
    if (generation !== voiceGeneration) return;
    setVoice(false);
    notice("Playback unavailable. " + error.message);
  });
}

$("speaker").onclick = () => {
  preferVoice = !tts;
  setVoice(preferVoice);
  unlockVoice();
};

function interruptMessages() {
  invalidateApprovals("Cancelled");
  dispatched.clear();
  preview([]);
  for (const message of messages.values()) {
    message.classList.remove("partial");
    message.classList.add("cut");
  }
  messages.clear();
}

function stopAll(notify = true) {
  clearTimeout(timer);
  expireWindowList();
  expireControls();
  typedPartial = turnActive = false;
  latestDraft = null;
  ++voiceGeneration;
  cutSpeech();
  if (notify && send({ type: "stop" }) && mic === "active") micTransitions.push(false);
  interruptMessages();
  for (const row of $("steps").querySelectorAll("li.running")) {
    row.className = "cancelled";
    row.querySelector("small").textContent = "Stop requested";
  }
  phase = "idle";
  // Stop already closes capture server-side. A second mic-off would leave
  // an extra acknowledgment racing the next permission request.
  stopMic(false);
}
$("stop").onclick = () => stopAll();
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !event.isComposing) stopAll();
});

function sendDraft(final) {
  clearTimeout(timer);
  const text = draft.value;
  if (!text.trim() || !capabilities) return;
  if (new TextEncoder().encode(text).length > 16384) {
    if (typedPartial) stopAll();
    notice("Request too long. Use up to 16,384 UTF-8 bytes.");
    return;
  }
  // Moving from a completed spoken turn to typing is a change of input.
  // The Stop command deliberately forgets the last verified window. Release
  // capture first and wait for the ordered mic-off acknowledgement below
  // before accepting the typed echo. Unfinished turns still need full Stop.
  if (mic === "active" && !micTransitions.length && !speechLink &&
      phase === "listening" && turnActive && !messages.size) {
    stopMic();
  } else if (mic !== "off") {
    stopAll();
  }
  if (!typedPartial) {
    turnActive = false;
    invalidateApprovals("Superseded");
    cutSpeech();
  }
  unlockVoice();
  if (!send({ type: "text", text, final })) return;
  latestDraft = { text, final };
  typedPartial = !final;
  lastPartial = performance.now();
  if (final) {
    draft.value = "";
    draft.rows = 1;
    draft.focus();
  }
  $("send").disabled = final;
}

function changed(event) {
  clearTimeout(timer);
  if (!capabilities) return;
  draft.rows = Math.min(4, draft.value.split("\n").length);
  $("send").disabled = !draft.value.trim();
  if (event.isComposing || !$("stream").checked) return;
  if (!draft.value.trim()) {
    if (typedPartial) stopAll();
    return;
  }
  // Sample sustained typing too. A trailing-only debounce misses fast speech.
  const session = socket;
  timer = setTimeout(() => {
    if (session === socket && $("stream").checked) sendDraft(false);
  }, Math.max(0, 75 - (performance.now() - lastPartial)));
}
draft.oninput = changed;
draft.oncompositionend = changed;
draft.onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    sendDraft(true);
  }
};
$("stream").onchange = () => {
  clearTimeout(timer);
  if (typedPartial) stopAll();
  status();
};
$("compose").onsubmit = event => {
  event.preventDefault();
  sendDraft(true);
};

for (const button of examples) button.onclick = () => {
  clearTimeout(timer);
  if (typedPartial) stopAll();
  draft.value = button.textContent.trim();
  draft.focus();
  $("send").disabled = false;
};

function follow(container, update) {
  const atEnd = container.scrollHeight - container.clientHeight - container.scrollTop < 48;
  update();
  if (atEnd) container.scrollTop = container.scrollHeight;
}

function message({ type, text, final }) {
  const isUser = type === "transcript";
  if (isUser) {
    if (!messages.has(type)) {
      cutSpeech();
      interruptMessages();
    }
    if (final) {
      mayCapture = true;
      acceptAudio = true;
      preview([]);
    }
  }
  $("examples").hidden = true;
  follow($("thread"), () => {
    let row = messages.get(type);
    if (!row && text) {
      row = element("article");
      const author = element("strong", isUser ? "You" : "Realtime");
      author.className = "author";
      row.className = isUser ? "user" : "assistant";
      row.append(author, element("p"));
      messages.set(type, row);
      $("messages").append(row);
      if ($("messages").childElementCount > 100) $("messages").firstElementChild.remove();
    }
    if (!row) return;
    const line = row.lastElementChild;
    if (isUser && !final) {
      // Distinguish revisions from words repeated in the last hypothesis.
      // The emphasis is visual only. The Rust engine owns action commitment.
      const previous = line.textContent;
      let split = 0;
      while (split < text.length && previous[split] === text[split]) split++;
      if (split < text.length) split = text.lastIndexOf(" ", split) + 1;
      const tail = element("span", text.slice(split));
      tail.className = "revision";
      line.replaceChildren(document.createTextNode(text.slice(0, split)), tail);
    } else if (text || !final) line.textContent = text;
    row.classList.toggle("partial", !final);
    if (final) messages.delete(type);
  });
}

function placementLabel(target, layout) {
  return layout === "maximize" ? "Maximize " + target : "Move " + target + " to the " + layout.replace("_", " ");
}

function chromeLabel(mode) {
  if (mode === "open") return "Open Chrome";
  if (mode === "new_window") return "Open a new Chrome window";
  if (mode === "pair") return "Open two new Chrome windows side by side";
  // The layout modes are tagged objects. A follow-up only refers to the
  // previous verified window and must never look like another launch.
  if (typeof mode === "object" && mode && Object.keys(mode).length === 1) {
    const [kind, layout] = Object.entries(mode)[0];
    if (["left", "right", "top_left", "top_right", "bottom_left", "bottom_right", "maximize"].includes(layout)) {
      if (kind === "place") return placementLabel("the existing Chrome window", layout);
      if (kind === "follow") return placementLabel("the same Chrome window", layout);
      if (kind === "open_at" || kind === "new_window_at") {
        const launch = kind === "open_at" ? "Open Chrome" : "Open a new Chrome window";
        return launch + (layout === "maximize" ? " and maximize it" : " on the " + layout.replace("_", " "));
      }
    }
  }
  return "Chrome window action";
}

function describe(action) {
  const app = action.app ? action.app[0].toUpperCase() + action.app.slice(1) : "";
  const target = action.target === "it" ? "the last window" : action.target;
  switch (action.kind) {
    case "chrome": return chromeLabel(action.mode);
    case "look": return "Answer a screen question";
    case "point": return "Locate a visible button";
    case "press_visual": return "Press the matched button";
    case "gmail_search": return "Open Gmail search in Chrome";
    case "forecast": return "Check the forecast";
    case "desktop_file": return "Open the file at the " + action.corner.replace("_", " ") + " of the desktop";
    case "inspect_window": return action.goal ? "Find a control in " + target : "Inspect " + target;
    case "press_control": return "Press control " + action.number;
    case "list_windows": return "List visible windows";
    case "focus_window": return "Focus " + target;
    case "minimize_window": return "Minimize " + target;
    case "place_window": return placementLabel(target, action.layout);
    case "open_app": return "Open " + app;
    case "focus_app": return "Focus " + app;
    case "snap_window": return placementLabel(app, action.layout);
    case "type_text": return "Type in " + app;
    case "inspect_ui": return "Inspect " + app + " controls";
    case "activate_control": return "Activate a control in " + app;
    case "describe_desktop": return "Check open windows";
    default: return "Desktop action";
  }
}

// Window listing and a reviewed screenshot are separate capabilities.
// Keep the starting instructions local and update only on session changes.
function actionGuide(session) {
  const example = $("action-example"), scope = $("action-scope"), next = $("action-next");
  if (!session) {
    example.textContent = socket ? "Checking desktop access…" : "Desktop disconnected";
    scope.textContent = next.textContent = "";
    return;
  }
  const mac = session.platform === "macos";
  $("launch-app").textContent = mac ? "Open Chrome" : "Open the editor";
  if (!session.live) {
    example.textContent = "Preview “Open Calculator”";
    scope.textContent = "See the steps without reading or changing your desktop.";
    next.textContent = mac ? "To open apps, choose Launch only in Session settings."
      : "Start a live session to open apps.";
    return;
  }
  const list = "“List my windows” shows app names.";
  const screen = session.screen_review
    ? "“What’s on my screen?” asks before capture and sharing."
    : mac ? "Screen questions are off. Check setup → Screen Recording."
      : "Screen questions are off.";
  if (session.limited) {
    example.textContent = mac ? "Try “Open Chrome”" : "Try “Open Calculator”";
    scope.textContent = list + " " + screen;
    next.textContent = mac ? "To move windows, choose Live control in Session settings."
      : "Moving windows requires full live control.";
  } else {
    example.textContent = list;
    scope.textContent = "Then try “Move window one left” or “Inspect window one”.";
    next.textContent = screen;
  }
}

function preview(candidates) {
  proposals = candidates;
  const next = proposals.map(describe).filter(label => !dispatched.has(label));
  $("tentative").hidden = !next.length;
  $("tentative").querySelector("p").textContent = next.slice(0, 3).join(" → ") + (next.length > 3 ? " …" : "");
  $("waiting").hidden = !!next.length || actions.size > 0;
}

function invalidateApprovals(reason) {
  mayCapture = false;
  captured = null;
  visualPress = null;
  if (!approvals.size) return;
  for (const id of approvals.keys()) {
    const row = actions.get(id);
    if (row) {
      row.className = "cancelled";
      row.querySelector("small").textContent = reason;
    }
  }
  approvals.clear();
  showApproval();
  status();
}

// Only one capture prompt per final input. A subsequent prompt needs the
// receipt from this turn's successful capture and a distinct, fresh id.
function admitLook(event) {
  const first = mayCapture;
  const grant = captured;
  mayCapture = false;
  captured = null;
  const { action, id, detail, frame } = event;
  if (action.kind === "point" && (!capabilities.visual_buttons || capabilities.limited)) return false;
  if (!capabilities.live || event.early || approvals.size || !Number.isSafeInteger(id) || id <= 0 ||
      typeof action.question !== "string" || !action.question.trim() ||
      typeof detail !== "string" || !detail.trim()) return false;
  if (first) return frame === undefined && !grant;
  const prefix = "data:image/jpeg;base64,";
  if (action.kind === "point" && grant) event.captureId = grant.id;
  return grant?.done && id !== grant.id && action.kind === grant.kind && action.question === grant.question &&
    typeof frame === "string" && frame.length <= prefix.length + 360 * 1024 * 4 / 3 &&
    frame.startsWith(prefix) && /^\/9j\/[A-Za-z0-9+/]*={0,2}$/.test(frame.slice(prefix.length));
}

function admitVisualPress(event) {
  const grant = visualPress;
  visualPress = null;
  return capabilities.live && capabilities.visual_buttons && !capabilities.limited &&
    !event.early && !approvals.size && grant?.done && event.frame === undefined &&
    Number.isSafeInteger(event.id) && event.id > 0 && event.id !== grant.id &&
    event.id !== grant.captureId && typeof event.detail === "string" && event.detail.trim() &&
    Number.isFinite(event.remaining_ms) && event.remaining_ms > 0;
}

// A screenshot is only ever rendered in this transient panel. Keep it out of
// links, action history, status text and even the detached image after close.
function reviewImage(panel, pending, accept, valid) {
  const viewport = element("figure");
  viewport.id = "screen-review";
  viewport.tabIndex = 0;
  const image = element("img");
  image.alt = "Primary display capture for this question";
  image.draggable = false;
  image.oncontextmenu = event => event.preventDefault();
  viewport.append(image);
  const expand = element("button", "Expand preview");
  expand.type = "button";
  expand.setAttribute("aria-controls", viewport.id);
  expand.setAttribute("aria-expanded", "false");
  expand.onclick = () => {
    if (!valid()) return;
    const expanded = viewport.classList.toggle("expanded");
    expand.setAttribute("aria-expanded", String(expanded));
    expand.textContent = expanded ? "Fit preview" : "Expand preview";
    viewport.focus();
  };
  panel.classList.add("screen");
  panel.append(viewport, expand);
  accept.disabled = expand.disabled = true;
  image.onload = () => {
    if (image.isConnected && image.naturalWidth && valid()) accept.disabled = expand.disabled = false;
  };
  image.onerror = () => {
    if (!image.isConnected || !valid()) return;
    image.removeAttribute("src");
    viewport.textContent = "Can’t display this image. Decline and try again.";
  };
  image.src = pending.frame;
  delete pending.frame;
}

function showApproval() {
  const pending = approvals.values().next().value;
  if (pending && pending === displayedApproval) return;
  clearTimeout(approvalTimer);
  displayedApproval = pending;
  const panel = $("approval");
  const old = panel.querySelector("img");
  if (old) {
    old.onload = old.onerror = null;
    old.removeAttribute("src");
  }
  panel.classList.remove("screen");
  panel.replaceChildren();
  panel.hidden = !pending;
  if (!pending) return;
  const body = element("div");
  const action = pending.action;
  const sharing = action.kind === "inspect_window" && action.goal;
  const point = action.kind === "point";
  const look = action.kind === "look" || point;
  const pressing = action.kind === "press_visual";
  const review = look && pending.frame != null;
  const title = sharing ? "Share labels with the planner?" :
    point && review ? "Share this screenshot to locate a button?" :
    review ? "Share this screenshot and question?" :
    look ? "Capture the primary display locally?" : describe(action) + "?";
  body.append(element("strong", title));
  const expiry = element("small");
  body.append(expiry);
  const valid = () => {
    if (approvals.get(pending.id) !== pending || !turnActive) return false;
    if (Date.now() < pending.deadline) return true;
    invalidateApprovals("Review expired");
    notice("Review expired. Send a new request to try again.");
    return false;
  };
  function countdown() {
    if (!valid()) return;
    const ms = pending.deadline - Date.now();
    expiry.textContent = "Expires in " + Math.ceil(ms / 1000) + "s";
    approvalTimer = setTimeout(countdown, Math.min(1000, ms));
  }
  countdown();
  if (!panel.isConnected || panel.hidden) return;
  // Render the exact payload, including whitespace, without injecting HTML.
  if (look) {
    const destination = element("p", pending.detail);
    if (review) destination.tabIndex = 0;
    body.append(destination);
    const question = element("pre", action.question);
    question.tabIndex = 0;
    body.append(question);
  } else if (sharing) {
    const rows = pending.controls.map(c => c.number + ". " + c.label + " · " + c.role);
    body.append(element("p", pending.detail));
    const payload = element("pre", [action.goal, "", ...rows].join("\n"));
    payload.tabIndex = 0;
    payload.setAttribute("aria-label", "Goal and control labels to share");
    body.append(payload);
  } else if (action.kind === "inspect_ui") {
    body.append(element("p", "Visible control names and roles may be sent to the planner. Check for private information first."));
  } else if (pressing) {
    body.append(element("p", "Check the app and button below. This will activate it once."));
  } else if (action.kind === "activate_control" || action.kind === "press_control") {
    body.append(element("p", "Activating this control can change the app. Check the destination and effect."));
  } else if (action.kind === "type_text") {
    body.append(element("p", "Check the destination and insertion point. The app may save or sync this text."));
  }
  if (!sharing && !look && pending.detail && pending.detail !== action.text) body.append(element("p", pending.detail));
  if (action.text != null) body.append(element("pre", action.text));
  panel.append(body);
  if (action.kind === "type_text") {
    const edit = element("button", "Edit");
    edit.onclick = () => {
      if (!valid() || !send({ type: "approve", id: pending.id, allow: false })) return;
      approvals.delete(pending.id);
      showApproval();
      stopMic();
      clearTimeout(timer);
      $("stream").checked = typedPartial = false;
      draft.value = "Type in " + action.app + " " + action.text;
      draft.rows = Math.min(4, draft.value.split("\n").length);
      status();
      draft.focus();
      notice("Original request declined. Edit the text, then send it for a new review. Shift+Enter adds a line break.", false);
    };
    panel.append(edit);
  }
  const accept = element("button", sharing || review ? "Share once" : look ? "Capture once" :
    action.kind === "gmail_search" ? "Open search once" :
    action.kind === "desktop_file" ? "Open once" : action.kind === "press_control" || pressing ? "Press once" : "Allow once");
  if (review) reviewImage(panel, pending, accept, valid);
  for (const button of [element("button", "Decline"), accept]) {
    const allow = button === accept;
    button.type = "button";
    button.onclick = event => {
      if (!valid() || button.disabled || ((review || pressing) && allow && event.detail > 1)) return;
      if (!send({ type: "approve", id: pending.id, allow })) return;
      if (look && !review && allow) captured = { id: pending.id, question: action.question, kind: action.kind };
      if (point && review && allow) visualPress = { id: pending.id, captureId: pending.captureId };
      approvals.delete(pending.id);
      showApproval();
      status();
    };
    panel.append(button);
  }
}

function panelCommand(text) {
  if (!capabilities?.live || approvals.size || typedPartial || draft.value.trim() ||
      mic !== "off" || phase === "thinking" || phase === "hearing") {
    notice("Finish your current request or say “" + text + "”.");
    return;
  }
  draft.value = text;
  sendDraft(true);
}
$("list-windows").onclick = () => panelCommand("List my windows");

let currentList, currentControls;
function expireControls() {
  if (!currentControls) return;
  clearTimeout(currentControls.timer);
  currentControls.buttons.forEach(button => button.remove());
  currentControls.hint.textContent = "Control numbers retired. Inspect the window again to refresh.";
  currentControls = undefined;
}

function listCommand(row, title, command, list) {
  const button = element("button", title);
  button.type = "button";
  button.setAttribute("aria-label", command);
  button.onclick = () => {
    if (list !== currentList && list !== currentControls) return;
    if (Date.now() >= list.deadline) {
      if (list === currentList) expireWindowList();
      else expireControls();
      return;
    }
    panelCommand(command);
  };
  row.append(button);
  list.buttons.push(button);
}

function controlList(row, event) {
  const list = element("ol");
  list.className = "window-list control-list";
  const hint = element("p", "Say “Click control one” to review it. Numbers last 45 seconds.");
  currentControls = { hint, buttons: [], deadline: Date.now() + 45000, timer: setTimeout(expireControls, 45000) };
  for (const item of event.controls) {
    const entry = element("li");
    entry.value = item.number;
    entry.append(element("span", item.label), element("span", item.role));
    listCommand(entry, "Review", "Click control " + item.number, currentControls);
    list.append(entry);
  }
  row.append(element("p", event.detail), list, hint);
}

function expireWindowList() {
  if (!currentList) return;
  clearTimeout(currentList.timer);
  currentList.buttons.forEach(button => button.remove());
  currentList.hint.textContent = "Numbers expired. Say “List my windows” to refresh.";
  currentList = undefined;
}

function windowList(row, event) {
  const list = element("ol");
  list.className = "window-list";
  const limited = capabilities.limited;
  const hint = element("p", "Say “Inspect window one” or “Move window one to the left” within 30 seconds.");
  if (!limited) currentList = { hint, buttons: [], deadline: Date.now() + 30000, timer: setTimeout(expireWindowList, 30000) };
  for (const item of event.windows) {
    const entry = element("li");
    entry.value = item.number;
    entry.append(element("span", item.owner));
    if (item.focused) entry.append(element("span", "Focused"));
    if (!limited) {
      listCommand(entry, "Inspect", "Inspect window " + item.number, currentList);
      listCommand(entry, "Minimize", "Minimize window " + item.number, currentList);
    }
    list.append(entry);
  }
  row.append(list);
  if (limited) {
    row.append(element("p", "Launch only. Moving windows and inspecting controls require full live control."));
    return;
  }
  if (event.detail?.endsWith("More windows available by app name.")) {
    row.append(element("p", "Only the first windows are numbered."));
  }
  row.append(hint);
  if (capabilities.agent) row.append(element("p", "For a suggestion, try “In window one, find the undo button.”"));
}

function step(event) {
  const { action, id, detail, ms, early } = event;
  if (event.status === "approval" && !turnActive) return;
  const visual = action.kind === "look" || action.kind === "point";
  if (visual) {
    if (captured && captured.id === id && action.kind === captured.kind) {
      if (event.status === "done") captured.done = true;
      if (event.status === "failed" || event.status === "cancelled") captured = null;
    }
    if (action.kind === "point" && visualPress?.id === id) {
      if (event.status === "done") visualPress.done = true;
      if (event.status === "failed" || event.status === "cancelled") visualPress = null;
    }
  }
  if (event.status === "approval" && (visual ? !admitLook(event) :
      action.kind === "press_visual" ? !admitVisualPress(event) :
      event.frame != null || ["look", "point", "press_visual"].includes(approvals.get(id)?.action.kind))) {
    invalidateApprovals("Review closed");
    send({ type: "approve", id, allow: false });
    notice("Screenshot review unavailable. Ask again to take a new capture.");
    return;
  }
  dispatched.add(describe(action));
  preview(proposals);
  $("waiting").hidden = true;
  follow($("actions"), () => {
    let row = actions.get(id);
    if (!row) {
      row = element("li");
      actions.set(id, row);
      $("steps").append(row);
      if (actions.size > 100) {
        const oldest = actions.keys().next().value;
        actions.get(oldest).remove();
        actions.delete(oldest);
      }
    }
    row.className = event.status;
    const state = {
      approval: "Needs approval", running: "Running", failed: "Failed", cancelled: "Cancelled",
      done: capabilities.live || action.kind === "forecast" ? "Done" : "Previewed"
    }[event.status] || event.status;
    const meta = [state];
    if (early) meta.push("Early");
    if (Number.isFinite(ms)) meta.push(Math.round(ms) + " ms");
    let label = describe(action);
    if (visual) {
      if (event.status === "approval") label = event.frame ?
        (action.kind === "point" ? "Locate button in screenshot" : "Share screenshot and question") : "Capture primary display locally";
      else label = row.querySelector("strong")?.textContent || label;
    }
    row.replaceChildren(element("small", meta.join(" · ")), element("strong", label));
    // Keep the protocol name visible without serializing arguments. The
    // existing review flow owns sensitive fields such as text and images.
    if (/^[a-z][a-z_]{0,31}$/.test(action.kind)) row.append(element("code", action.kind));
    expireControls();
    if (action.kind === "list_windows" ||
        (action.kind === "minimize_window" && capabilities.live && !capabilities.limited)) {
      expireWindowList();
    }
    if (action.kind === "list_windows" && event.status === "done" && capabilities.live &&
        Array.isArray(event.windows) && event.windows.length) windowList(row, event);
    else if (action.kind === "inspect_window" && event.status === "done" && capabilities.live && !capabilities.limited &&
             Array.isArray(event.controls) && event.controls.length) controlList(row, event);
    else if (detail && !visual && action.kind !== "press_visual") row.append(element("p", detail));
  });
  if (event.status === "approval") {
    // The server expires unanswered operations after 45 seconds. A tab that
    // was frozen must also recheck time at the instant the user clicks.
    const remaining = Number.isFinite(event.remaining_ms) ? event.remaining_ms : 45000 - (ms || 0);
    event.deadline = approvals.get(id)?.deadline ?? Date.now() + Math.max(0, Math.min(remaining, 45000));
    approvals.set(id, event);
  }
  else approvals.delete(id);
  if (approvals.size) toggleTasks(false);
  showApproval();
  status();
}

function metric({ label, ms }) {
  if (!Number.isFinite(ms)) return;
  $("metrics").hidden = false;
  const list = $("metrics").querySelector("dl");
  if (!timings.has(label)) {
    const value = element("dd");
    list.append(element("dt", label), value);
    timings.set(label, value);
  }
  timings.get(label).textContent = Math.round(ms) + " ms";
}

let workerStates, taskRevision, taskConnection;
function taskAccess(state) {
  taskConnection = state;
  const server = capabilities?.server_tasks;
  const waiting = server && (state !== "ready" || !taskRevision);
  $("task-location").textContent = server
    ? "The private server saves requests and results in plain text. Tasks continue when you close the app, while the server runs."
    : "This computer saves requests and results. The app must stay open for work to continue.";
  const status = $("task-status");
  status.hidden = !waiting;
  status.textContent = !waiting ? "" : state === "unavailable"
    ? "Disconnected. Task status may be out of date. Reconnecting…"
    : state === "disabled" ? "Server tasks unavailable. Check the server and restart the session."
    : "Connecting to the task list…";
  const disabled = !capabilities?.tasks || !!waiting;
  $("objective").disabled = disabled;
  $("task-form").querySelector("button").disabled = disabled;
  for (const button of $("task-list").querySelectorAll("button")) button.disabled = disabled;
}
function toggleTasks(open) {
  $("tasks").hidden = !open;
  $("task-toggle").setAttribute("aria-expanded", String(open));
  if (open) {
    $("worker-result").hidden = true;
    $("objective").focus();
  }
}
$("worker-result").onclick = () => toggleTasks(true);
$("task-toggle").onclick = () => toggleTasks($("tasks").hidden);
$("close-tasks").onclick = () => toggleTasks(false);
$("task-form").onsubmit = event => {
  event.preventDefault();
  if (!capabilities?.tasks || $("objective").disabled) return;
  const objective = $("objective").value.trim();
  if (new TextEncoder().encode(objective).length > 2048) {
    notice("Task too long. Use up to 2,048 UTF-8 bytes.");
    return;
  }
  if (objective && send({ type: "task", op: "submit", objective, revision: taskRevision })) $("objective").value = "";
};
function tasks(items, revision) {
  taskRevision = revision;
  const list = $("task-list");
  const changed = items.filter(item => workerStates?.get(item.id) !== item.status);
  const feedback = $("worker-result");
  if (!items.length) feedback.hidden = true;
  if (workerStates && changed.length && $("tasks").hidden) {
    const last = changed.at(-1);
    const labels = {
      running: "Working in the background", queued: "Task queued",
      done: "Background result ready", cancelled: "Task cancelled",
      failed: "Task failed", interrupted: "Task interrupted"
    };
    feedback.textContent = labels[last.status] + " · View tasks";
    feedback.classList.toggle("problem", ["failed", "interrupted"].includes(last.status));
    feedback.hidden = false;
  }
  workerStates = new Map(items.map(item => [item.id, item.status]));
  const active = items.filter(item => ["queued", "running"].includes(item.status)).length;
  $("task-toggle").textContent = active ? "Tasks (" + active + ")" : "Tasks";
  const expanded = new Set(Array.from(list.querySelectorAll("details[open]"), d => d.dataset.id));
  const rows = items.map(item => {
    const row = element("details");
    row.dataset.id = String(item.id);
    row.open = expanded.has(row.dataset.id);
    const summary = element("summary");
    summary.append(element("small", item.status + " · "), document.createTextNode(item.objective));
    row.append(summary, element("p", item.output));
    const pending = ["queued", "running"].includes(item.status);
    const ops = pending ? ["cancel"] : item.status === "done" ? ["forget"] : ["retry", "forget"];
    for (const op of ops) {
      const button = element("button", op[0].toUpperCase() + op.slice(1));
      button.onclick = () => {
        if (!button.isConnected || button.disabled || revision !== taskRevision) return;
        if (op === "forget" && button.textContent === "Forget") {
          button.textContent = "Confirm removal";
          return;
        }
        send({ type: "task", op, id: item.id, revision });
      };
      row.append(button);
    }
    return row;
  });
  if (!rows.length) rows.push(element("p", "No saved tasks."));
  list.replaceChildren(...rows);
  taskAccess(taskConnection);
}

function receive(event) {
  if (event.data instanceof ArrayBuffer) {
    if (tts && acceptAudio) {
      try { audio.enqueue(event.data); }
      catch (error) { cutSpeech(); notice(error.message); }
    }
    return;
  }
  const m = JSON.parse(event.data);
  switch (m.type) {
    case "ready":
      if (capabilities) throw new Error("Duplicate session handshake.");
      clearTimeout(handshake);
      clearModelStatus();
      capabilities = m;
      for (const example of examples) {
        example.hidden = example.hasAttribute("data-launch") !== !!m.limited;
        const tip = example.querySelector("[data-session-tip]");
        if (tip) tip.textContent = m.screen_review ? "What’s on my screen?" :
          m.forecasts ? "Open Calculator and check the weather in Austin" :
          m.gmail_search ? "Find the latest email from Jeff" : "Open Calculator";
      }
      if (m.heartbeat === true) {
        heartbeat = { next: 0, deadline: performance.now() + ECHO_TIMEOUT_MS, pending: new Map() };
      }
      if (!monitor(socket)) return;
      taskRevision = undefined;
      if (m.tasks) taskAccess(m.server_tasks ? "connecting" : "ready");
      notice(previousConnection ? "New session. Earlier messages are still visible here. Microphone and keyboard streaming are off." : "", false);
      previousConnection = true;
      $("model").textContent = m.agent ? m.model : "Local commands";
      $("platform").textContent = m.platform;
      actionGuide(m);
      setVoice(!!m.tts && preferVoice);
      break;
    case "heartbeat": echo(m.id); break;
    case "inference": inference(m); break;
    case "speech_link": recoverSpeech(m.state); break;
    case "state":
      if (m.state === "hearing" && speechLink && speechLink !== "stopped") {
        // A fresh onset after readiness is the only way to re-arm speech.
        if (speechLink !== "ready") return;
        setSpeechLink();
      }
      phase = m.state;
      if (phase === "hearing") {
        invalidateApprovals("Superseded");
        turnActive = mic === "active" && !micTransitions.length;
        cutSpeech();
        if (!turnActive && !latestDraft) phase = "idle";
        timings.clear();
        $("metrics").querySelector("dl").replaceChildren();
        $("metrics").hidden = true;
      } else if (phase === "thinking" && !turnActive) phase = "idle";
      status();
      break;
    case "transcript":
      // A response to an older request can arrive after a newer submission.
      // A spoken request repeated by typing can match exactly. Its mic-off
      // acknowledgement precedes the real keyboard echo on this socket.
      if (latestDraft && !micTransitions.length &&
          m.text === latestDraft.text && m.final === latestDraft.final) turnActive = true;
      if (turnActive) message(m);
      break;
    case "reply": if (turnActive) message(m); break;
    case "preview": if (turnActive) preview(m.actions); break;
    case "action": step(m); break;
    case "tasks": tasks(m.items, m.revision); break;
    case "task_status": taskAccess(m.state); break;
    case "metric": metric(m); break;
    case "native_stop":
      // The server discards older commands until this acknowledgement.
      // A discarded mic command will never get its ordinary response.
      micTransitions.length = 0;
      stopAll(false);
      send({ type: "ack_stop", id: m.id });
      break;
    case "clear_audio":
      turnActive = false;
      cutSpeech();
      interruptMessages();
      publishActivity();
      break;
    case "mic":
      if (m.enabled === micTransitions[0]) micTransitions.shift();
      // Ignore older acknowledgements, but still release the current device
      // on an unsolicited server shutdown or recognizer failure.
      if (!micTransitions.length && !m.enabled && mic === "active") stopMic(false, m);
      else status();
      break;
    case "error": notice(m.message); break;
  }
}

function endSession(notify = false) {
  // Unpublish first. The browser can deliver queued socket events after
  // close(), including when restoring a frozen document.
  const old = socket;
  socket = null;
  heartbeat = null;
  clearTimeout(handshake);
  clearTimeout(socketCheck);
  if (old) {
    old.onopen = old.onmessage = old.onerror = old.onclose = null;
    if (notify && capabilities && old.readyState === WebSocket.OPEN) {
      try { old.send(JSON.stringify({ type: "stop" })); } catch { /* Transport lost. */ }
    }
    if (old.readyState < WebSocket.CLOSING) old.close();
  }
  capabilities = null;
  actionGuide(null);
  clearModelStatus();
  micTransitions.length = 0;
  toggleTasks(false);
  taskRevision = undefined;
  workerStates = null;
  $("task-list").replaceChildren();
  $("task-toggle").textContent = "Tasks";
  $("worker-result").hidden = true;
  taskAccess(undefined);
  tts = false;
  invalidateApprovals("Review closed");
  for (const row of $("steps").querySelectorAll(".running, .approval")) {
    row.className = "cancelled";
    row.querySelector("small").textContent = "Connection lost · Check the desktop";
  }
  stopAll(false);
  audio.close();
  $("stream").checked = false;
  status();
}

// Show measured input only while debugging. A hidden view keeps capture
// running and pays no animation, layout, or meter update cost.
let lastPaint = 0;
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
function scope(rms, force = false) {
  if (!force && (document.hidden || reduced.matches)) return;
  const now = performance.now();
  if (!force && now - lastPaint < 80) return;
  lastPaint = now;
  $("scope").value = force ? 0 : Math.min(1, rms * 8);
}

function connect() {
  if (!token || suspended || socket) return;
  clearModelStatus();
  $("connection").textContent = "Connecting";
  $("reconnect").hidden = true;
  actions.clear();
  $("steps").replaceChildren();
  $("waiting").hidden = false;
  timings.clear();
  $("metrics").querySelector("dl").replaceChildren();
  $("metrics").hidden = true;
  const url = new URL("/ws", location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  socket = new WebSocket(url);
  actionGuide(null);
  socket.binaryType = "arraybuffer";
  const attempt = socket;
  handshake = setTimeout(() => {
    if (socket === attempt && !capabilities) {
      notice("No response from the desktop server. Check the app and reconnect.");
      endSession();
    }
  }, 6000);
  socket.onopen = () => {
    if (socket === attempt) write(JSON.stringify({ type: "auth", token }));
  };
  socket.onmessage = event => {
    if (!connected(attempt)) return;
    try { receive(event); }
    catch {
      notice("The server sent an unreadable update. Reconnect to start a new session.");
      endSession(true);
    }
  };
  socket.onerror = () => {
    if (socket === attempt) lostTransport();
  };
  socket.onclose = () => {
    if (socket === attempt) endSession();
  };
}

function suspend({ type }) {
  // pagehide can be followed by freeze, resume, then pageshow. Keep the
  // page disconnected until it actually returns from the history cache.
  if (suspended === "pagehide") return;
  suspended = type;
  preferVoice = false;
  endSession(true);
  draft.value = $("objective").value = "";
  draft.rows = 1;
}

function restore() {
  if (!suspended) return;
  suspended = null;
  $("stream").checked = false;
  connect();
}

$("reconnect").onclick = connect;
if (token) {
  connect();
  // Ordinary backgrounding must leave hands-free desktop use working.
  window.addEventListener("pagehide", suspend);
  document.addEventListener("freeze", suspend);
  document.addEventListener("resume", () => {
    if (suspended === "freeze") restore();
  });
  window.addEventListener("pageshow", event => {
    if (event.persisted) restore();
  });
} else endSession();
