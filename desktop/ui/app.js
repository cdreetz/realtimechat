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
let tts = false, playing = false, acceptAudio = false;
let typedPartial = false, timer, lastPartial = 0;
let previousConnection = false;
const messages = new Map();
const actions = new Map();
const approvals = new Map();
const timings = new Map();
const dispatched = new Set();
let proposals = [];

function send(message) {
  if (!capabilities || socket.readyState !== WebSocket.OPEN) return false;
  socket.send(JSON.stringify(message));
  return true;
}

function notice(message) {
  $("notice").querySelector("span").textContent = message;
  $("notice").hidden = !message;
}
$("dismiss").onclick = () => notice("");

function status() {
  const on = !!capabilities;
  const voice = capabilities?.voice;
  $("mic").disabled = $("stop").disabled = draft.disabled = $("stream").disabled = !on;
  $("send").disabled = !on || !draft.value.trim();
  for (const button of examples) button.disabled = !on;
  $("mic").querySelector("use").setAttribute("href", !on || voice ? "#mic-icon" : "#keyboard");
  $("mic").querySelector("span").textContent = on && !voice ? "Type" :
    mic === "pending" ? "Cancel" : mic === "off" ? "Start mic" : "Mic off";
  $("mic").setAttribute("aria-pressed", String(mic !== "off"));
  $("speaker").disabled = !capabilities?.tts;
  $("task-toggle").hidden = !capabilities?.tasks;
  $("reconnect").hidden = on || !token;
  $("speaker").setAttribute("aria-pressed", String(tts));
  $("speaker").title = capabilities?.tts ? "Toggle AI voice replies" : "AI voice unavailable";
  $("speaker").querySelector("span").textContent = tts ? "AI voice on" : "AI voice off";
  $("speaker").querySelector("use").setAttribute("href", tts ? "#audio-icon" : "#mute-icon");
  $("typing-hint").textContent = !$("stream").checked ? "Enter to send" :
    capabilities?.live ? "May move focus before Enter" : "Can act before Enter";

  const connected = $("connection");
  connected.textContent = on ? "Connected" : "Disconnected";
  connected.classList.toggle("online", on);
  $("mode").textContent = !on ? "Offline" : capabilities.live ? "Live control" : "Preview only";
  $("mode").parentElement.classList.toggle("live", !!capabilities?.live);
  $("status").textContent =
    !on ? "Session ended" :
    approvals.size ? "Review action" :
    mic === "pending" ? "Starting mic…" :
    phase === "hearing" ? (mic === "off" ? "Reading…" : "Hearing you") :
    playing ? "Speaking" :
    phase === "thinking" ? "Working…" :
    mic === "active" ? "Listening" :
    voice ? "Ready to listen" : "Keyboard mode";
  $("hint").textContent = !on ? "Open the session link from the desktop app." :
    (capabilities.live ? "Actions can change your desktop." : "Your desktop won’t change.") +
    (capabilities.local_asr ? " Speech recognition runs locally." :
      voice ? " Mic audio goes to the speech API." : " Speech API is off.");
}

const audio = new SessionAudio({
  frame({ pcm, rms }) {
    if (!capabilities || mic !== "active" || socket.readyState !== WebSocket.OPEN) return;
    // Don't send an old command after a network stall. 12 KiB is ~250 ms.
    if (socket.bufferedAmount > 12288) {
      failMic("Microphone stopped because the connection fell behind.");
      return;
    }
    socket.send(pcm);
    scope(rms);
  },
  micError: failMic,
  playing(active) { playing = active; status(); }
});

function cutSpeech() {
  acceptAudio = false;
  audio.clear();
}

function stopMic(notify = true) {
  ++micRequest;
  if (notify && mic === "active") send({ type: "mic", enabled: false });
  audio.stopMic();
  mic = "off";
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
  if (typedPartial) stopAll();
  notice("");
  const request = ++micRequest;
  mic = "pending";
  status();
  try {
    if (!await audio.startMic() || request !== micRequest) return;
    mic = "active";
    send({ type: "mic", enabled: true });
    status();
  } catch (error) {
    if (request === micRequest) {
      stopMic();
      notice("Can’t start the mic. " + error.message + " You can still type.");
    }
  }
};

function setVoice(enabled) {
  tts = enabled;
  send({ type: "tts", enabled });
  if (!tts) cutSpeech();
  status();
}

function unlockVoice() {
  if (tts) audio.unlock().catch(error => {
    setVoice(false);
    notice("Playback unavailable. " + error.message);
  });
}

$("speaker").onclick = () => {
  setVoice(!tts);
  unlockVoice();
};

function interruptMessages() {
  dispatched.clear();
  preview([]);
  for (const message of messages.values()) {
    message.classList.remove("partial");
    message.classList.add("cut");
  }
  messages.clear();
}

function stopAll() {
  clearTimeout(timer);
  typedPartial = false;
  send({ type: "stop" });
  cutSpeech();
  interruptMessages();
  approvals.clear();
  showApproval();
  phase = "idle";
  stopMic();
}
$("stop").onclick = stopAll;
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
  if (mic !== "off") stopAll();
  if (!typedPartial) cutSpeech();
  unlockVoice();
  if (!send({ type: "text", text, final })) return;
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
  draft.rows = Math.min(4, draft.value.split("\n").length);
  $("send").disabled = !draft.value.trim();
  if (event.isComposing || !$("stream").checked) return;
  if (!draft.value.trim()) {
    if (typedPartial) stopAll();
    return;
  }
  // Sample sustained typing too. A trailing-only debounce misses fast speech.
  timer = setTimeout(() => sendDraft(false), Math.max(0, 75 - (performance.now() - lastPartial)));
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
    if (text || !final) row.lastElementChild.textContent = text;
    row.classList.toggle("partial", !final);
    if (final) messages.delete(type);
  });
}

function describe(action) {
  const app = action.app ? action.app[0].toUpperCase() + action.app.slice(1) : "";
  switch (action.kind) {
    case "open_app": return "Open " + app;
    case "focus_app": return "Focus " + app;
    case "snap_window": return action.layout === "maximize" ? "Maximize " + app : "Move " + app + " to the " + action.layout;
    case "type_text": return "Type in " + app;
    case "inspect_ui": return "Inspect " + app + " controls";
    case "activate_control": return "Activate a control in " + app;
    case "describe_desktop": return "Check open windows";
    default: return "Desktop action";
  }
}

function preview(candidates) {
  proposals = candidates;
  const next = proposals.map(describe).find(label => !dispatched.has(label));
  $("tentative").hidden = !next;
  $("tentative").querySelector("p").textContent = next || "";
  $("waiting").hidden = !!next || actions.size > 0;
}

function showApproval() {
  const pending = approvals.values().next().value;
  const panel = $("approval");
  panel.replaceChildren();
  panel.hidden = !pending;
  if (!pending) return;
  const body = element("div");
  body.append(element("strong", describe(pending.action) + "?"));
  // Render the exact payload, including whitespace, without injecting HTML.
  const action = pending.action;
  if (action.kind === "inspect_ui") {
    body.append(element("p", "Visible control names and roles may be sent to the planner. Check for private information first."));
  } else if (action.kind === "activate_control") {
    body.append(element("p", "Activating this control can change the app. Check the destination and effect."));
  } else if (action.kind === "type_text") {
    body.append(element("p", "Check the destination and insertion point. The app may save or sync this text."));
  }
  if (pending.detail && pending.detail !== action.text) body.append(element("p", pending.detail));
  if (action.text != null) body.append(element("pre", action.text));
  panel.append(body);
  if (action.kind === "type_text") {
    const edit = element("button", "Edit");
    edit.onclick = () => {
      if (approvals.get(pending.id) !== pending || !send({ type: "approve", id: pending.id, allow: false })) return;
      approvals.delete(pending.id);
      showApproval();
      stopMic();
      clearTimeout(timer);
      $("stream").checked = typedPartial = false;
      draft.value = "Type in " + action.app + " " + action.text;
      draft.rows = Math.min(4, draft.value.split("\n").length);
      status();
      draft.focus();
      notice("Original request declined. Edit the text, then send it for a new review. Shift+Enter adds a line break.");
    };
    panel.append(edit);
  }
  for (const allow of [false, true]) {
    const button = element("button", allow ? "Allow once" : "Decline");
    button.type = "button";
    button.onclick = () => {
      if (approvals.get(pending.id) !== pending) return;
      if (!send({ type: "approve", id: pending.id, allow })) return;
      approvals.delete(pending.id);
      showApproval();
      status();
    };
    panel.append(button);
  }
}

function step(event) {
  const { action, id, detail, ms, early } = event;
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
      done: capabilities.live ? "Done" : "Previewed"
    }[event.status] || event.status;
    const meta = [state];
    if (early) meta.push("Early");
    if (Number.isFinite(ms)) meta.push(Math.round(ms) + " ms");
    row.replaceChildren(element("small", meta.join(" · ")), element("strong", describe(action)));
    if (detail) row.append(element("p", detail));
  });
  if (event.status === "approval") approvals.set(id, event);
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

function toggleTasks(open) {
  $("tasks").hidden = !open;
  $("task-toggle").setAttribute("aria-expanded", String(open));
  if (open) $("objective").focus();
}
$("task-toggle").onclick = () => toggleTasks($("tasks").hidden);
$("close-tasks").onclick = () => toggleTasks(false);
$("task-form").onsubmit = event => {
  event.preventDefault();
  const objective = $("objective").value.trim();
  if (new TextEncoder().encode(objective).length > 2048) {
    notice("Task too long. Use up to 2,048 UTF-8 bytes.");
    return;
  }
  if (objective && send({ type: "task", op: "submit", objective })) $("objective").value = "";
};
function tasks(items) {
  const list = $("task-list");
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
        if (op === "forget" && button.textContent === "Forget") {
          button.textContent = "Confirm removal";
          return;
        }
        send({ type: "task", op, id: item.id });
      };
      row.append(button);
    }
    return row;
  });
  if (!rows.length) rows.push(element("p", "No saved tasks."));
  list.replaceChildren(...rows);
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
      capabilities = m;
      notice(previousConnection ? "New session. Earlier messages are still visible here. Microphone and keyboard streaming are off." : "");
      previousConnection = true;
      $("model").textContent = m.agent ? m.model : "Local commands";
      $("platform").textContent = m.platform;
      setVoice(!!m.tts);
      break;
    case "state":
      phase = m.state;
      if (phase === "hearing") cutSpeech();
      status();
      break;
    case "transcript":
    case "reply": message(m); break;
    case "preview": preview(m.actions); break;
    case "action": step(m); break;
    case "tasks": tasks(m.items); break;
    case "metric": metric(m); break;
    case "clear_audio": cutSpeech(); interruptMessages(); break;
    case "mic":
      if (!m.enabled) stopMic(false);
      break;
    case "error": notice(m.message); break;
  }
}

function endSession() {
  capabilities = null;
  toggleTasks(false);
  tts = false;
  stopAll();
  audio.close();
  $("stream").checked = false;
  status();
}

// A resting waveform is decorative. During capture its amplitude follows
// measured RMS. Don't run an animation loop while idle or hidden.
let amplitude = 0, lastPaint = 0;
const canvas = $("scope");
const copy = document.querySelector(".console-copy");
const controls = document.querySelector(".controls");
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
function scope(rms, force = false) {
  const now = performance.now();
  if (!force && (reduced.matches || document.hidden || now - lastPaint < 30)) return;
  lastPaint = now;
  amplitude = force ? 0 : Math.max(Math.min(1, rms * 8), amplitude * 0.83);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = Math.min(devicePixelRatio, 2);
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  // Keep the waveform in the space left by the current label and buttons.
  const start = copy.offsetLeft + copy.offsetWidth + 16;
  const width = controls.offsetLeft - start - 16;
  if (width < 48) return;
  ctx.translate(start, h * .49);
  ctx.scale(width, h * (.52 + amplitude * .33));
  const color = ctx.createLinearGradient(0, 0, 1, 0);
  color.addColorStop(0, "#77ffbf00");
  color.addColorStop(.36, "#56f4cb99");
  color.addColorStop(.63, "#b0fad8e0");
  color.addColorStop(1, "#a2efe000");
  ctx.strokeStyle = color;
  ctx.globalAlpha = w < 760 ? .27 : .8;
  ctx.lineWidth = 1 / width;
  for (let i = 0; i < 33; i++) {
    const d = i / 32;
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.bezierCurveTo(.21, 0, .25, .33 - d * .63, .37, .08);
    ctx.bezierCurveTo(.49, .44 - d * 1.2, .51, d * 1.19 - .59, .64, .02);
    ctx.bezierCurveTo(.79, .39 - d * .77, .85, 0, 1, 0);
    ctx.stroke();
  }
}
const resize = new ResizeObserver(() => scope(0, true));
for (const node of [canvas, copy, controls]) resize.observe(node);

function connect() {
  if (!token || (socket && socket.readyState < WebSocket.CLOSING)) return;
  $("connection").textContent = "Connecting";
  $("reconnect").hidden = true;
  actions.clear();
  $("steps").replaceChildren();
  $("waiting").hidden = false;
  timings.clear();
  $("metrics").querySelector("dl").replaceChildren();
  $("metrics").hidden = true;
  $("task-list").replaceChildren();
  const url = new URL("/ws", location.href);
  url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
  socket = new WebSocket(url);
  socket.binaryType = "arraybuffer";
  const attempt = socket;
  const timeout = setTimeout(() => {
    if (socket === attempt && !capabilities) {
      notice("No response from the desktop server. Check the app and reconnect.");
      attempt.close();
    }
  }, 6000);
  socket.onopen = () => attempt.send(JSON.stringify({ type: "auth", token }));
  socket.onmessage = event => {
    if (socket !== attempt) return;
    try { receive(event); }
    catch {
      stopAll();
      notice("The server sent an unreadable update. Reconnect to start a new session.");
      attempt.close();
    }
  };
  socket.onerror = () => {
    if (socket === attempt) notice("Can’t reach the desktop server. Reconnect or restart preview in the app.");
  };
  socket.onclose = () => {
    clearTimeout(timeout);
    if (socket === attempt) endSession();
  };
}
$("reconnect").onclick = connect;
if (token) {
  connect();
  window.addEventListener("pagehide", () => {
    stopAll();
    socket.close();
  });
  window.addEventListener("pageshow", event => {
    if (event.persisted) connect();
  });
} else endSession();
