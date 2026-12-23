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
  let shown = false, markedScreen;
  const dimensions = screen => Array.isArray(screen) && screen.length === 2 &&
    screen.every(n => Number.isInteger(n) && n > 0 && n <= 32768) ? screen.join("x") : "";
  let sequence = 0, protocol = null, inspectedAt = 0;
  const needsV2 = action => ["hotkey","list_windows","set_window_frame"].includes(action?.op) ||
    (["hold","press"].includes(action?.op) && /^f(?:[1-9]|1[0-2])$/i.test(action.key));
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
    const authorizing = /^authorize(?:_windows)?(?: |$)/.test(line);
    const timer = setTimeout(abort, authorizing ? 3500 : 900);
    try {
      const request = post(path, line, cancel.signal, keepalive);
      const issued = sequence;
      const response = await request;
      const status = response.ok && await response.text();
      // Updated menu launchers paint locally at the native acknowledgement.
      // Existing tunnels can use the passive point helper without a relaunch.
      if (action && !cancel.signal.aborted && response.headers.get("X-Voice-Lab-Indicator") !== "native") {
        feedback(action, status);
      }
      const helper = path === "/action" ? "VoiceLabControls" : "VoiceLabClicks";
      if (path === "/action" && !cancel.signal.aborted) {
        const header = response.headers.get("X-Voice-Lab-Protocol");
        const known = response.ok && response.headers.get("X-Voice-Lab-Helper") === helper &&
          (header === "1" || header === "2");
        // A delayed inspection must never overwrite an authorization that
        // restarted the helper and negotiated a different protocol.
        if (issued >= inspectedAt && (known || authorizing || line === "capabilities")) {
          protocol = known ? Number(header) : null;
          inspectedAt = issued;
        }
        if (line === "capabilities") {
          if (response.status === 403) return "old_launcher";
          if (!known) return status === "ready" ? "old_launcher" : "helper_unavailable";
          if (header === "2" && status === "ready") return "ready";
          if (header === "1" && status === "controls_update_required") return status;
          return "helper_unavailable";
        }
        if (status === "controls_update_required") return status;
        if (needsV2(action) && !known && (response.status === 403 || status === "invalid_arguments")) {
          return "old_launcher";
        }
      }
      if (line.startsWith("authorize_windows") && (response.status === 403 || status === "invalid_arguments")) {
        return "controls_update_required";
      }
      if (status === "accessibility_denied" && response.headers.get("X-Voice-Lab-Helper") !== helper) return "old_launcher";
      if (typeof status === "string" && status.startsWith("window ") && status.length <= 16384 &&
          path === "/action" && ["list_windows","set_window_frame"].includes(action?.op) &&
          response.headers.get("X-Voice-Lab-Helper") === helper) {
        const bytes = Uint8Array.from(atob(status.slice(7)), c => c.charCodeAt(0));
        return JSON.parse(new TextDecoder("utf-8",{fatal:true}).decode(bytes));
      }
      if (authorizing && status === "ready") return status;
      if (!authorizing && status === "posted") return status;
      if (path === "/action" && ["invalid_arguments","input_failed","input_busy",
           "draw_failed","drawn","released"].includes(status)) return status;
      if (["accessibility_denied","multiple_displays","display_changed","click_expired","click_cancelled",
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
  // Unlike voiceLabControlsStatus, inspection never requests permission.
  // null means an older launcher or no reliable helper response.
  window.voiceLabControlsProtocol = () => protocol;
  window.voiceLabNeedsUpdate = payload => protocol === 1 && needsV2(payload);
  window.voiceLabInspectControls = async signal => {
    const status = await inputRequest("/action","capabilities",signal);
    return {protocol:status === "ready" || status === "controls_update_required" ? protocol : null, status};
  };
  // Passive share lifecycle. Neither command grants or posts input.
  window.voiceLabCursor = (active,screen) => {
    if (screen && !dimensions(screen)) return;
    const prefix = screen ? "screen " + dimensions(screen) + " " : "";
    void post("/mark",prefix + (active ? "begin" : "end")).catch(() => {});
  };
  window.voiceLabBlocked = (x,y,screen) => {
    if (!validPoint(x,y) || (screen && !dimensions(screen))) return;
    const prefix = screen ? "screen " + dimensions(screen) + " " : "";
    void post("/mark",prefix + "blocked " + x + " " + y).catch(() => {});
  };
  window.voiceLabClick = async (x,y,signal) =>
    validPoint(x,y) ? inputRequest("/click", x + " " + y, signal, false, {op:"click",x,y}) : "click_failed";
  window.voiceLabControlsStatus = (signal, screen, layout = false) => {
    if (screen && !dimensions(screen)) return "display_changed";
    const op = layout ? "authorize_windows" : "authorize";
    return inputRequest("/action", screen ? op + " " + dimensions(screen) : op, signal);
  };
  window.voiceLabAction = async (payload,signal,screen) => {
    if (window.voiceLabNeedsUpdate(payload)) return "controls_update_required";
    // Capture geometry comes from the live browser track, never tool arguments.
    if (screen && !dimensions(screen)) return "display_changed";
    if (screen) payload = {...payload,_screen:screen};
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
  async function mark(x, y, screen) {
    const valid = validPoint(x, y);
    if (!valid && !shown) return;
    if (valid && screen && !dimensions(screen)) return "display_changed";
    const target = valid ? screen : markedScreen;
    markedScreen = valid ? screen : null;
    shown = valid;
    const prefix = target ? "screen " + dimensions(target) + " " : "";
    const line = prefix + (valid ? (target ? "point " : "") + x + " " + y : "hide");
    const cancel = new AbortController();
    const timer = setTimeout(() => cancel.abort(), 750);
    try {
      const response = await post("/mark",line,cancel.signal);
      if (response.status === 204) return "sent";
      const reason = response.ok && await response.text();
      return ["multiple_displays","helper_timeout","helper_unavailable"].includes(reason) ?
        reason : "helper_unconfirmed";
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
  window.voiceLabPointer = (x,y,screen) => {
    // A real show_click owns its own full lifetime. Never let a delayed
    // input fade hide a newer point.
    clearTimeout(pending);
    clearTimeout(dismiss);
    held = null;
    feedbackVisible = false;
    return mark(x,y,screen);
  };
}
