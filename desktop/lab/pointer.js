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
// only a pair of normalized integers, never images, voice or the lab token.
function installHelper(launch) {
  const match = /^#([a-f0-9]{64})\.(\d{1,5})\.([a-f0-9]{64})$/.exec(launch);
  if (!match) return;
  const base = "http://127.0.0.1:" + match[2];
  let shown = false;
  let sequence = 0;
  const validPoint = (x, y) => [x,y].every(n => Number.isInteger(n) && n >= 0 && n <= 1000);
  function post(path, line, signal) {
    // Also checked by the native helper at dispatch. Expire delayed requests,
    // never retry a click, and keep ordering monotonic across a lab reload.
    sequence = Math.max(Date.now() * 1000, sequence + 1);
    return fetch(base + path, {method:"POST", body:match[3] + " " + sequence + " " + line,
      credentials:"omit", cache:"no-store", redirect:"error", referrerPolicy:"no-referrer",
      keepalive:path === "/mark", signal});
  }
  async function clickRequest(line, signal) {
    if (signal?.aborted) return "click_cancelled";
    const cancel = new AbortController();
    const abort = () => cancel.abort();
    signal?.addEventListener("abort",abort,{once:true});
    // Permission checks can relaunch the helper after a macOS permission
    // change. Real clicks always retain the original short timeout.
    const timer = setTimeout(abort, line === "authorize" ? 3500 : 900);
    try {
      const response = await post("/click", line, cancel.signal);
      const status = response.ok && await response.text();
      if (status === "accessibility_denied" && response.headers.get("X-Voice-Lab-Helper") !== "VoiceLabClicks") return "old_launcher";
      if (status === (line === "authorize" ? "ready" : "posted")) return status;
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
  window.voiceLabClickStatus = signal => clickRequest("authorize", signal);
  window.voiceLabClick = async (x,y,signal) =>
    validPoint(x,y) ? clickRequest(x + " " + y, signal) : "click_failed";
  window.voiceLabPointer = async (x, y) => {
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
  };
}
