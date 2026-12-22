"use strict";
// The optional display helper is scoped to this launcher process. It receives
// only a pair of normalized integers, never images, voice or the lab token.
(() => {
  const launch = location.hash;
  if (/^#[a-f0-9]{64}(?:\.\d{1,5}\.[a-f0-9]{64})?$/.test(launch)) {
    // A deliberate dev refresh reuses the original launch for one navigation.
    // The opening page immediately removes it again. Keep keys out of storage.
    window.reloadVoiceLab = () => {
      history.replaceState(null, "", location.pathname + launch);
      location.reload();
    };
  }
  const match = /^#([a-f0-9]{64})\.(\d{1,5})\.([a-f0-9]{64})$/.exec(location.hash);
  if (!match) return;
  history.replaceState(null, "", location.pathname + "#" + match[1]);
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
})();
