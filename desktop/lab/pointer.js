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
  const url = "http://127.0.0.1:" + match[2] + "/mark";
  let shown = false;
  let sequence = 0;
  window.voiceLabPointer = (x, y) => {
    const valid = [x,y].every(n => Number.isInteger(n) && n >= 0 && n <= 1000);
    if (!valid && !shown) return;
    shown = valid;
    const line = valid ? x + " " + y : "hide";
    fetch(url, {method:"POST", body:match[3] + " " + (++sequence) + " " + line,
      credentials:"omit", cache:"no-store", redirect:"error", referrerPolicy:"no-referrer",
      keepalive:true}).catch(() => {}); // The in-page marker is always available.
  };
})();
