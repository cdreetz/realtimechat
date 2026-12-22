"use strict";
// A named SharedWorker bridges a normal reload in memory. The history entry
// has only a random worker name. A new visit to / cannot retrieve a launch.
if (typeof document === "undefined") {
  let launch = "";
  self.onconnect = ({ports: [port]}) => {
    port.onmessage = ({data}) => {
      if (!launch && typeof data === "string") launch = data;
      port.postMessage(launch);
    };
  };
} else {
  const valid = value => /^#[a-f0-9]{64}(?:\.\d{1,5}\.[a-f0-9]{64})?$/.test(value);
  const initial = valid(location.hash) ? location.hash : "";
  const reload = !location.hash && performance.getEntriesByType("navigation")[0]?.type === "reload";
  const id = initial ? crypto.randomUUID() : reload && history.state?.labWindow;
  if (location.hash) history.replaceState(initial ? {labWindow:id} : null, "", location.pathname);
  // Hold the port open for this document's lifetime.
  let bridge;
  window.takeVoiceLabLaunch = async () => {
    delete window.takeVoiceLabLaunch;
    let launch = initial;
    if (id && typeof SharedWorker !== "undefined") {
      try {
        bridge = new SharedWorker("/pointer.js", {name:id, extendedLifetime:true});
        launch = await new Promise(resolve => {
          const timer = setTimeout(() => resolve(initial), 1500);
          bridge.onerror = () => { clearTimeout(timer); resolve(initial); };
          bridge.port.onmessage = ({data}) => {
            clearTimeout(timer);
            resolve(valid(data) ? data : initial);
          };
          bridge.port.postMessage(initial);
        });
      } catch { /* The full private link also works without worker support. */ }
    }
    if (!valid(launch)) return "";
    window.reloadVoiceLab = () => {
      history.replaceState(null, "", location.pathname + launch);
      location.reload();
    };
    installHelper(launch);
    return launch.slice(1,65);
  };
}

// The optional display helper is scoped to this launcher process. It receives
// commands and drawing dimensions, never images, voice or the lab token.
function installHelper(launch) {
  const match = /^#([a-f0-9]{64})\.(\d{1,5})\.([a-f0-9]{64})$/.exec(launch);
  if (!match) return;
  const base = "http://127.0.0.1:" + match[2];
  let shown = false;
  let sequence = 0;
  const validPoint = (x, y) => [x,y].every(n => Number.isInteger(n) && n >= 0 && n <= 1000);
  function post(path, line, signal, keepalive = false) {
    // Also checked by the native helper at dispatch. Expire delayed requests,
    // never retry a click, and keep ordering monotonic across a lab reload.
    sequence = Math.max(Date.now() * 1000, sequence + 1);
    return fetch(base + path, {method:"POST", body:match[3] + " " + sequence + " " + line,
      credentials:"omit", cache:"no-store", redirect:"error", referrerPolicy:"no-referrer",
      keepalive:keepalive || path === "/mark", signal});
  }
  async function inputRequest(path, line, signal, keepalive = false, action) {
    if (signal?.aborted) return "click_cancelled";
    const cancel = new AbortController();
    const abort = () => cancel.abort();
    signal?.addEventListener("abort",abort,{once:true});
    // Permission checks can relaunch the helper after a macOS permission
    // change. Real clicks always retain the original short timeout.
    const timer = setTimeout(abort, line === "authorize" ? 3500 : 900);
    try {
      const response = await post(path, line, cancel.signal, keepalive);
      const status = response.ok && await response.text();
      // Updated menu launchers paint locally at the native acknowledgement.
      // Existing tunnels can use the passive point helper without a relaunch.
      if (action && !cancel.signal.aborted && response.headers.get("X-Voice-Lab-Indicator") !== "native") {
        feedback(action, status);
      }
      const helper = path === "/action" ? "VoiceLabControls" : "VoiceLabClicks";
      if (status === "accessibility_denied" && response.headers.get("X-Voice-Lab-Helper") !== helper) return "old_launcher";
      if (line === "authorize" && status === "ready") return status;
      if (line !== "authorize" && status === "posted") return status;
      if (path === "/action" && ["invalid_arguments","input_failed","input_busy",
           "draw_failed","drawn","released"].includes(status)) return status;
      if (["accessibility_denied","multiple_displays","click_expired","click_cancelled",
           "click_failed"].includes(status)) return status;
      return "helper_unavailable";
    } catch {
      return signal?.aborted ? "click_cancelled" : "helper_unavailable";
    } finally {
      clearTimeout(timer);
      signal?.removeEventListener("abort",abort);
    }
  }
  window.voiceLabClickStatus = signal => inputRequest("/click", "authorize", signal);
  window.voiceLabClick = async (x,y,signal) =>
    validPoint(x,y) ? inputRequest("/click", x + " " + y, signal, false, {op:"click",x,y}) : "click_failed";
  window.voiceLabControlsStatus = signal => inputRequest("/action", "authorize", signal);
  window.voiceLabAction = async (payload,signal) => {
    // UTF-8 preserves non-ASCII typing and labels. Keep the local wire format
    // one whitespace-free field even for literal newlines or multiple strokes.
    const bytes = new TextEncoder().encode(JSON.stringify(payload));
    if (bytes.length > 65536) return "invalid_arguments";
    let binary = "";
    for (let i = 0; i < bytes.length; i += 8192) {
      binary += String.fromCharCode(...bytes.subarray(i, i + 8192));
    }
    const line = btoa(binary);
    return inputRequest("/action", line, signal, payload.op === "reset" || payload.op === "release", payload);
  };
  async function mark(x, y) {
    const valid = validPoint(x, y);
    if (!valid && !shown) return;
    shown = valid;
    const line = valid ? x + " " + y : "hide";
    const cancel = new AbortController();
    const timer = setTimeout(() => cancel.abort(), 750);
    try {
      // Both Mac launcher versions acknowledge the pipe write with 204.
      // We do not have a receipt from the window compositor.
      const response = await post("/mark",line,cancel.signal);
      return response.status === 204 ? "sent" : "helper_unconfirmed";
    } catch {
      return cancel.signal.aborted ? "helper_timeout" : "helper_unavailable";
    } finally {
      clearTimeout(timer);
    }
  }

  // Legacy launchers have a single passive marker. Coalesce rapid moves so
  // painting never waits on, retries, or queues ahead of the next input.
  let pending, dismiss, held, feedbackVisible = false;
  function clearFeedback() {
    clearTimeout(pending);
    clearTimeout(dismiss);
    held = null;
    if (feedbackVisible) void mark();
    feedbackVisible = false;
  }
  function feedback({op,x,y,button,key}, status) {
    if (op === "reset") return clearFeedback();
    if (op === "release" && status === "released") {
      if (held && !key && (!button || held === button)) {
        held = null;
        clearTimeout(dismiss);
        dismiss = setTimeout(clearFeedback, 550);
      }
      return;
    }
    if (status !== "posted" || !["click","drag","move"].includes(op)) return;
    if (op === "drag") held = button || "left";
    if (!validPoint(x,y)) return; // Only the native launcher can read the cursor.
    clearTimeout(pending);
    clearTimeout(dismiss);
    pending = setTimeout(() => {
      feedbackVisible = true;
      void mark(x,y);
    }, 32);
    dismiss = setTimeout(clearFeedback, held ? 5000 : 650);
  }
  window.voiceLabPointer = (x,y) => {
    // A real show_click owns its own full lifetime. Never let a delayed
    // input fade hide a newer point.
    clearTimeout(pending);
    clearTimeout(dismiss);
    held = null;
    feedbackVisible = false;
    return mark(x,y);
  };
}
