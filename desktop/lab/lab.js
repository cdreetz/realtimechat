"use strict";
(() => {
  const token = location.hash.slice(1);
  if (location.hash) history.replaceState(null, "", location.pathname);
  const $ = id => document.getElementById(id);
  const defaults = ["af_heart", "af_bella", "af_sarah", "af_sky", "am_michael", "am_adam"];
  let socket, ready = false, state = "", partial, answer, stream, processor, micSource;
  let pendingSample, sampleEcho, finalWait = false;
  let starting = false, micEpoch = 0, turnEpoch = 0, audio, allowAudio = true, playback = false, until = 0, tail;
  let image = "", queued = false, captureStream, imageEpoch = 0, capturing = false;
  let tools = false, sharing, frame, point;
  const sources = new Set();
  const connected = () => ready && socket?.readyState === WebSocket.OPEN;

  function send(message) {
    if (!connected()) return false;
    socket.send(JSON.stringify(message));
    return true;
  }
  function notice(text = "", error = false) {
    $("notice").hidden = !text;
    $("notice").textContent = text;
    $("notice").dataset.kind = error ? "error" : "note";
  }
  function refresh() {
    const online = connected();
    for (const id of ["voice", "sample", "stop", "question"]) $(id).disabled = !online;
    $("mic").disabled = !online || starting || !navigator.mediaDevices?.getUserMedia;
    $("mic").setAttribute("aria-pressed", String(!!stream));
    $("micLabel").textContent = starting ? "Starting…" : stream ? "Mute mic" : "Start mic";
    const display = !!navigator.mediaDevices?.getDisplayMedia;
    $("sharing").hidden = !sharing;
    $("share").hidden = !tools || !!sharing || !display;
    $("share").disabled = !online || !!image || capturing;
    $("shareInfo").hidden = !tools || !display;
    $("capture").disabled = !online || !!image || !display || !!sharing || capturing;
    $("upload").disabled = !online || !!image || !!sharing || capturing;
    $("send").disabled = !online || !$("question").value.trim() || (!!image && queued !== true);
    $("playing").hidden = !playback;
    $("status").textContent = !online ? $("connection").textContent :
      starting ? "Waiting for microphone" : playback && stream && !$("barge").checked ? "Mic paused" :
      state || (stream ? "Listening" : "Ready · Mic off");
  }
  function entry(kind, label, text) {
    const chat = $("chat");
    const follow = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 65;
    $("blank").hidden = true;
    const row = document.createElement("div");
    row.className = "entry " + kind;
    const tag = document.createElement("b");
    tag.textContent = label;
    const body = document.createElement("span");
    body.textContent = text;
    row.append(tag, body);
    chat.append(row);
    if (follow || kind === "user") chat.scrollTop = chat.scrollHeight;
    return body;
  }
  function transcript(text, final) {
    if (!text) {
      if (partial) partial.parentElement.remove();
      partial = null;
      return;
    }
    if (!partial) partial = entry("partial", "Hearing", "");
    partial.textContent = text;
    if (final) {
      partial.previousElementSibling.textContent = "You";
      partial.parentElement.className = "entry user";
      partial = null;
    }
  }
  function resetTimings() {
    $("metrics").replaceChildren();
    $("waiting").textContent = "Measuring…";
    $("waiting").hidden = false;
    finalWait = false;
  }
  function metrics(values) {
    if (!values || typeof values !== "object") return;
    if ("Final wait (ms)" in values) {
      resetTimings();
      finalWait = true;
    }
    for (const [key, value] of Object.entries(values)) {
      let cell = Array.from($("metrics").children).find(item => item.dataset.metric === key);
      if (!cell) {
        const name = document.createElement("dt");
        name.textContent = key.replace(/_ms$/i, "").replaceAll("_", " ").replace(/^./, c => c.toUpperCase());
        cell = document.createElement("dd");
        cell.dataset.metric = key;
        $("metrics").append(name, cell);
      }
      cell.textContent = value == null ? "—" : typeof value === "number" ?
        String(Math.round(value * 100) / 100) + (/_ms$/i.test(key) ? " ms" : "") : String(value);
    }
    $("waiting").hidden = !!$("metrics").childElementCount;
  }
  function voices(list) {
    const current = $("voice").value || "af_heart";
    const names = Array.isArray(list) && list.length ? list : defaults;
    $("voice").replaceChildren(...names.map(name => new Option(name, name)));
    if (names.includes(current)) $("voice").value = current;
  }
  const controls = new Map();
  const client = {inputGain:1, playbackGain:1, echoTail:400, noiseSuppression:true,
    echoCancellation:true, autoGainControl:false, jpegQuality:.82};
  const localFields = [
    ["inputGain","Input gain ×",0,4,.05], ["playbackGain","Playback gain ×",0,2,.05],
    ["echoTail","Echo tail (ms)",0,1600,10], ["noiseSuppression","Noise suppression"],
    ["echoCancellation","Echo cancellation"], ["autoGainControl","Automatic gain"],
    ["jpegQuality","JPEG quality",.25,1,.01]
  ];
  let timer, outputGain, slot = "A", initial, saved = {}, drafts = {}, pending = 0;
  const storageKey = id => "realtime.voice.lab.v1." + id;
  function snapshot(local = true) {
    const out = {voice:$("voice").value, barge:$("barge").checked};
    controls.forEach(({input, browser}, key) => {
      if (local || !browser) out[key] = input.type === "checkbox" ? input.checked : +input.value;
    });
    return out;
  }
  function apply(data) {
    if (!data || typeof data !== "object") return;
    if ([...$("voice").options].some(option => option.value === data.voice)) $("voice").value = data.voice;
    if (typeof data.barge === "boolean") $("barge").checked = data.barge;
    controls.forEach(({input}, key) => {
      const v = data[key];
      if (input.type === "checkbox") {
        if (typeof v === "boolean") input.checked = v;
      } else if (Number.isFinite(v) && v >= +input.min - 1e-6 && v <= +input.max + 1e-6) {
        // A Rust f32 at the inclusive lower bound may arrive a few ULPs below it.
        input.value = Math.max(+input.min, Math.min(+input.max, v));
      }
    });
    reflect();
  }
  function reflect() {
    controls.forEach(({input,number,browser}, key) => {
      if (number && number !== document.activeElement) number.value = input.value;
      if (browser) client[key] = input.type === "checkbox" ? input.checked : +input.value;
    });
    if (outputGain) outputGain.gain.value = client.playbackGain;
    $("echo").textContent = $("barge").checked ?
      "Mic stays on while speaking. Use headphones to prevent feedback." :
      "Mic pauses during playback and for " + client.echoTail + " ms after.";
    refresh();
  }
  function flush() {
    clearTimeout(timer);
    timer = null;
    if (send({type:"settings", ...snapshot(false)})) {
      pending++;
      $("sync").textContent = "Applying…";
    }
  }
  function settings() {
    reflect();
    clearTimeout(timer);
    timer = setTimeout(flush, 120);
    $("sync").textContent = "Editing";
  }
  function bind(key, input, number, browser = false) {
    controls.set(key, {input,number,browser});
    const changed = browser ? () => { reflect(); $("sync").textContent = "Local change"; } : settings;
    input.oninput = changed;
    if (!number) return;
    for (const attr of ["min","max","step"]) number[attr] = input[attr];
    number.oninput = () => {
      if (number.value && number.validity.valid) { input.value = number.value; changed(); }
    };
    number.onchange = () => {
      if (number.value) input.value = number.value;
      number.value = input.value;
      changed();
    };
  }
  function tune(msg) {
    const previous = initial && snapshot();
    controls.clear();
    pending = 0;
    $("tune").replaceChildren();
    for (const id of ["threshold","onset","endpoint"]) {
      bind(id === "threshold" ? id : id + "_ms", $(id), $(id + "Val"));
    }
    const groups = new Map();
    function knob(field, browser) {
      const {key,label,group,min,max,step,type} = field;
      if (typeof key !== "string" || !/^[A-Za-z][A-Za-z0-9_]{0,62}$/.test(key) ||
          ["type","voice","barge","constructor"].includes(key) || controls.has(key)) return;
      const check = type === "boolean";
      if (!check && !(Number.isFinite(min) && Number.isFinite(max) && max > min)) return;
      let box = groups.get(group);
      if (!box) {
        const section = document.createElement("section");
        box = document.createElement("details");
        const summary = document.createElement("summary");
        summary.textContent = group || "More settings";
        box.append(summary);
        section.append(box);
        $("tune").append(section);
        groups.set(group, box);
      }
      const row = document.createElement("div");
      row.className = "row";
      const input = document.createElement("input");
      input.type = check ? "checkbox" : "range";
      input.id = "setting-" + key;
      const caption = document.createElement("label");
      caption.htmlFor = input.id;
      caption.textContent = label || key;
      let number;
      if (check) {
        row.append(caption,input);
        box.append(row);
      } else {
        input.min = min; input.max = max; input.step = step || "any";
        number = document.createElement("input");
        number.type = "number";
        number.setAttribute("aria-label", (label || key) + " value");
        row.append(caption,number);
        box.append(row,input);
      }
      bind(key,input,number,browser);
    }
    for (const field of msg.schema || []) {
      if (!Object.hasOwn(client, field.key)) knob(field,false);
    }
    for (const [key,label,min,max,step] of localFields) {
      knob({key,label,min,max,step,group:"Browser controls",type:min == null ? "boolean" : "number"},true);
    }
    const hint = document.createElement("small");
    hint.className = "hint";
    hint.textContent = "Noise suppression, echo cancellation and automatic gain apply on the next mic start. JPEG quality applies on the next capture.";
    groups.get("Browser controls").append(hint);
    apply({...msg.tuning, ...client});
    initial = snapshot();
    for (const id of ["A","B"]) {
      try { saved[id] = JSON.parse(localStorage.getItem(storageKey(id))) || initial; }
      catch { saved[id] = initial; }
      drafts[id] ??= saved[id];
    }
    if (!previous) {
      try {
        const pending = JSON.parse(sessionStorage.getItem(storageKey("refresh")));
        sessionStorage.removeItem(storageKey("refresh"));
        if (pending && ["A", "B"].includes(pending.slot)) {
          slot = pending.slot;
          drafts = pending.drafts;
          for (const name of ["A","B"]) $("slot" + name).setAttribute("aria-pressed", String(slot === name));
          $("save").textContent = "Save " + slot;
        }
      } catch {}
    }
    apply(previous || drafts[slot]);
    $("update").disabled = !window.reloadVoiceLab;
    flush();
  }
  function choose(id) {
    if (!initial || id === slot) return;
    drafts[slot] = snapshot();
    slot = id;
    for (const name of ["A","B"]) $("slot" + name).setAttribute("aria-pressed", String(slot === name));
    $("save").textContent = "Save " + slot;
    apply({...initial,...drafts[id]});
    flush();
  }
  async function unlockAudio() {
    if (!audio || audio.state === "closed") {
      audio = new AudioContext();
      outputGain = audio.createGain();
      outputGain.gain.value = client.playbackGain;
      outputGain.connect(audio.destination);
    }
    if (audio.state !== "running") await audio.resume();
    return audio;
  }
  function setPlayback(active) {
    if (playback === active) return;
    playback = active;
    send({type:"playback", active});
    if (active && !$("barge").checked) level(0);
    refresh();
  }
  function silence(tailGuard = false) {
    clearTimeout(tail);
    for (const source of sources) {
      source.onended = null;
      try { source.stop(); } catch {}
      source.disconnect();
    }
    sources.clear();
    until = 0;
    if (tailGuard && playback) tail = setTimeout(() => setPlayback(false), client.echoTail);
    else setPlayback(false);
  }
  function play(data) {
    if (!allowAudio || !audio || !data.byteLength || data.byteLength % 4) return;
    const view = new DataView(data);
    const buffer = audio.createBuffer(1, data.byteLength / 4, 24000);
    const pcm = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) pcm[i] = view.getFloat32(i * 4, true);
    const src = audio.createBufferSource();
    src.buffer = buffer;
    src.connect(outputGain);
    clearTimeout(tail);
    setPlayback(true);
    sources.add(src);
    src.onended = () => {
      sources.delete(src);
      src.disconnect();
      if (!sources.size) tail = setTimeout(() => setPlayback(false), client.echoTail);
    };
    const start = until > audio.currentTime ? until : audio.currentTime + .025;
    src.start(start);
    until = start + buffer.duration;
  }
  function level(prob) {
    const p = Math.min(1, Math.max(0, +prob || 0));
    $("level").style.transform = "scaleX(" + p + ")";
    $("prob").textContent = Math.round(p * 100) + "%";
  }
  function mute() {
    micEpoch++;
    starting = false;
    if (processor) {
      processor.onaudioprocess = null;
      processor.disconnect();
      micSource.disconnect();
      processor = micSource = null;
    }
    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      stream = null;
      send({type:"mic", active:false});
    }
    level(0);
    state = "";
    refresh();
  }
  async function startMic() {
    const epoch = ++micEpoch;
    starting = true;
    notice();
    refresh();
    try {
      const ctx = await unlockAudio();
      if (epoch !== micEpoch) return;
      const opened = await navigator.mediaDevices.getUserMedia({video:false, audio:{
        channelCount:1, noiseSuppression:client.noiseSuppression,
        echoCancellation:client.echoCancellation, autoGainControl:client.autoGainControl
      }});
      if (epoch !== micEpoch || !connected()) {
        opened.getTracks().forEach(track => track.stop());
        return;
      }
      stream = opened;
      opened.getAudioTracks()[0].onended = () => { if (epoch === micEpoch) mute(); };
      micSource = ctx.createMediaStreamSource(stream);
      processor = ctx.createScriptProcessor(2048, 1, 1);
      // Integrate fractional bins across callbacks to avoid 44.1 kHz drift.
      const ratio = ctx.sampleRate / 16000;
      let used = 0, sum = 0;
      processor.onaudioprocess = event => {
        if (epoch !== micEpoch || !connected() || !stream || (playback && !$("barge").checked)) {
          used = sum = 0;
          return;
        }
        if (socket.bufferedAmount > 1048576) {
          stop();
          notice("The connection fell behind. Start the mic again when it stabilizes.", true);
          return;
        }
        const input = event.inputBuffer.getChannelData(0);
        const out = new DataView(new ArrayBuffer((Math.ceil(input.length / ratio) + 1) * 4));
        let bytes = 0;
        for (const x of input) {
          let left = 1;
          while (left > 1e-9) {
            const n = Math.min(left, ratio - used);
            sum += x * n;
            used += n;
            left -= n;
            if (used >= ratio - 1e-9) {
              out.setFloat32(bytes, Math.max(-1, Math.min(1, sum / ratio * client.inputGain)), true);
              bytes += 4;
              used = sum = 0;
            }
          }
        }
        if (bytes) socket.send(out.buffer.slice(0, bytes));
      };
      micSource.connect(processor);
      processor.connect(ctx.destination); // Output is silent.
      state = "";
      starting = false;
      allowAudio = true;
      send({type:"mic", active:true});
      refresh();
    } catch {
      if (epoch !== micEpoch) return;
      mute();
      notice("Microphone unavailable. Check browser and macOS permissions or type a question.", true);
    }
  }
  function closeCapture() {
    captureStream?.getTracks().forEach(t => t.stop());
    captureStream = null;
    capturing = false;
  }
  function discard(notify = true) {
    imageEpoch++;
    closeCapture();
    if (queued && notify) send({type:"image", image:""});
    queued = false;
    image = "";
    $("thumb").removeAttribute("src");
    $("imageReview").hidden = true;
    refresh();
  }
  function encode(source, width, height) {
    if (!(width > 0 && height > 0)) throw Error();
    const canvas = document.createElement("canvas");
    let scale = Math.min(1, 1536 / Math.max(width, height));
    let jpeg;
    for (let attempt = 0; attempt < 10; attempt++) {
      canvas.width = Math.max(1, Math.round(width * scale));
      canvas.height = Math.max(1, Math.round(height * scale));
      canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
      jpeg = canvas.toDataURL("image/jpeg", client.jpegQuality).split(",")[1];
      if (jpeg && jpeg.length <= 360 * 1024 * 4 / 3) break;
      scale *= .77;
    }
    if (!jpeg || jpeg.length > 360 * 1024 * 4 / 3) throw Error();
    return jpeg;
  }
  function preview(source, width, height) {
    image = encode(source, width, height);
    $("thumb").src = "data:image/jpeg;base64," + image;
    $("imageReview").hidden = false;
    $("imageLabel").textContent = "Local preview. Use once shares it for your next question.";
    $("use").hidden = false;
    notice();
    refresh();
  }
  async function pickDisplay() {
    const controller = window.CaptureController && new window.CaptureController();
    const display = await navigator.mediaDevices.getDisplayMedia({video:true, audio:false, controller});
    try { controller?.setFocusBehavior("no-focus-change"); } catch {}
    return display;
  }
  function closeInspect() {
    if ($("inspectView").open) $("inspectView").close();
    $("inspectPhoto").replaceChildren();
    $("inspectLabel").textContent = "";
  }
  function clearPoint() {
    frame = null;
    try { window.voiceLabPointer?.(); } catch {}
    closeInspect();
    point?.remove();
    point = null;
  }
  function stopShare() {
    const old = sharing;
    sharing = null;
    clearPoint();
    if (!old) return;
    old.stream?.getTracks().forEach(track => {
      track.onended = track.onmute = track.onunmute = null;
      track.stop();
    });
    if (old.video) old.video.srcObject = null;
    if (old.active) send({type:"share",active:false});
    refresh();
  }
  async function startShare() {
    if (!connected() || !tools || sharing || image || capturing) return;
    const session = sharing = {};
    $("shareStatus").textContent = "Choose a tab, window or screen…";
    notice();
    refresh();
    try {
      const display = await pickDisplay();
      if (sharing !== session) { display.getTracks().forEach(t => t.stop()); return; }
      session.stream = display;
      const track = session.track = display.getVideoTracks()[0];
      track.onended = () => { if (session === sharing) stopShare(); };
      const surface = {monitor:"screen",window:"window",browser:"tab"}[track.getSettings?.().displaySurface] || "view";
      const status = () => {
        if (session !== sharing) return;
        if (track.muted) clearPoint();
        $("shareStatus").textContent = track.muted ? "Sharing paused" : "Sharing " + surface + " on request";
      };
      track.onmute = track.onunmute = status;
      const video = session.video = document.createElement("video");
      video.muted = video.playsInline = true;
      video.srcObject = display;
      let timeout;
      try {
        await Promise.race([video.play(), new Promise((_, reject) => {timeout = setTimeout(reject, 3500);})]);
      } finally { clearTimeout(timeout); }
      if (sharing !== session) return;
      if (track.readyState !== "live" || !send({type:"share",active:true})) throw Error();
      session.active = true;
      status();
    } catch {
      if (sharing !== session) return;
      stopShare();
      notice("Sharing unavailable or cancelled. You can upload an image instead.");
    }
  }
  function live(session) {
    return session?.active && sharing === session && session.track.readyState === "live" &&
      session.track.enabled && !session.track.muted && session.video.readyState >= 2;
  }
  function requestedFrame(id) {
    if (!Number.isSafeInteger(id)) return;
    clearPoint();
    const session = sharing;
    if (live(session)) {
      const {video} = session;
      const width = video.videoWidth, height = video.videoHeight;
      try {
        const jpeg = encode(video,width,height);
        if (live(session)) frame = {jpeg,session,width,height,at:performance.now()};
      } catch { notice("Couldn’t read the shared view. Try sharing it again.", true); }
    }
    send({type:"frame",id,image:frame?.jpeg || ""});
  }
  function matchesScreen(still) {
    if (!live(still.session) || performance.now() - still.at > 4000) return false;
    const {track,video} = still.session;
    if (track.getSettings?.().displaySurface !== "monitor" || window.screen?.isExtended !== false) return false;
    return video.videoWidth === still.width && video.videoHeight === still.height &&
      Math.abs((still.width / still.height) / (window.screen.width / window.screen.height) - 1) < .01;
  }
  function showClick({x,y,label}) {
    const still = frame;
    if (!still || (still.session && !live(still.session)) ||
        ![x,y].every(n => Number.isInteger(n) && n >= 0 && n <= 1000)) return;
    frame = null;
    const card = point = document.createElement("figure");
    card.className = "point-preview";
    const photo = document.createElement("div");
    photo.className = "point-photo";
    const img = document.createElement("img");
    img.alt = "Frozen view with a location marked by the agent";
    img.src = "data:image/jpeg;base64," + still.jpeg;
    const ring = document.createElement("span");
    ring.className = "point-ring";
    ring.style.left = x / 10 + "%";
    ring.style.top = y / 10 + "%";
    photo.append(img,ring);
    const caption = document.createElement("figcaption");
    caption.className = "row";
    const name = document.createElement("span");
    name.className = "point-label";
    name.textContent = typeof label === "string" && label.trim() ? label.slice(0,200) : "Suggested location";
    const inspect = document.createElement("button");
    inspect.className = "inspect slim";
    inspect.textContent = "Inspect";
    inspect.onclick = () => {
      $("inspectLabel").textContent = name.textContent;
      $("inspectPhoto").replaceChildren(photo.cloneNode(true));
      $("inspectView").showModal();
    };
    const dismiss = document.createElement("button");
    dismiss.className = "dismiss slim";
    dismiss.textContent = "Dismiss";
    dismiss.onclick = clearPoint;
    caption.append(name,inspect,dismiss);
    card.append(photo,caption);
    $("blank").hidden = true;
    $("chat").append(card);
    img.onload = () => { if (point === card) $("chat").scrollTop = $("chat").scrollHeight; };
    if (matchesScreen(still)) {
      try { window.voiceLabPointer?.(x,y); } catch {}
    }
  }
  async function capture() {
    if (!connected() || sharing || image || capturing) return;
    const epoch = ++imageEpoch;
    capturing = true;
    refresh();
    try {
      const display = await pickDisplay();
      if (epoch !== imageEpoch) { display.getTracks().forEach(t => t.stop()); return; }
      captureStream = display;
      const video = document.createElement("video");
      video.muted = true;
      video.playsInline = true;
      video.srcObject = display;
      let timer;
      try {
        await Promise.race([video.play(), new Promise((_, reject) => { timer = setTimeout(reject, 3500); })]);
        if (epoch === imageEpoch && display.getVideoTracks()[0]?.readyState === "live") preview(video, video.videoWidth, video.videoHeight);
      } finally {
        clearTimeout(timer);
        video.srcObject = null;
      }
    } catch {
      if (epoch === imageEpoch) notice("Capture unavailable or cancelled. Drop or upload an image instead.");
    } finally { if (epoch === imageEpoch) { closeCapture(); refresh(); } }
  }
  async function upload(file) {
    if (!file || image || !connected() || sharing || capturing) return;
    const epoch = ++imageEpoch;
    capturing = true;
    refresh();
    try {
      if (!["image/png", "image/jpeg", "image/webp"].includes(file.type) || file.size > 20 * 1024 * 1024) throw Error();
      const bitmap = await createImageBitmap(file);
      try { if (epoch === imageEpoch) preview(bitmap, bitmap.width, bitmap.height); }
      finally { bitmap.close(); }
    } catch { if (epoch === imageEpoch) notice("Choose a PNG, JPEG or WebP under 20 MB.", true); }
    finally { if (epoch === imageEpoch) { capturing = false; refresh(); } }
  }
  function markQueued() {
    queued = true;
    $("use").hidden = true;
    $("imageLabel").textContent = "Shared for the next question only.";
    refresh();
  }
  function stop() {
    turnEpoch++;
    stopShare();
    send({type:"stop"});
    allowAudio = false;
    silence();
    mute();
    discard(false);
    pendingSample = sampleEcho = null;
    answer = null;
    if (partial) partial.parentElement.remove();
    partial = null;
    state = "";
    refresh();
  }
  async function submit(type, field) {
    const text = field.value.trim();
    if (!text || !connected()) return;
    const epoch = ++turnEpoch;
    clearPoint();
    try { await unlockAudio(); } catch { notice("Playback unavailable. Check your browser’s audio settings.", true); }
    if (epoch !== turnEpoch || !connected() || (type === "text" && image && queued !== true)) return;
    allowAudio = true;
    answer = null;
    notice();
    if (timer) flush();
    if (!send({type, text})) return;
    pendingSample = type === "sample" ? {text, voice: $("voice").value} : null;
    if (type === "text") field.value = "";
    refresh();
  }
  function receive(msg) {
    const text = typeof msg.text === "string" ? msg.text : "";
    switch (msg.type) {
      case "ready":
        ready = true;
        tools = msg.tools === true;
        $("connection").textContent = "Connected";
        $("connection").classList.add("ready");
        $("models").textContent = [msg.asr, msg.model, msg.tts].filter(Boolean).join("  ·  ");
        voices(msg.voices);
        tune(msg);
        break;
      case "settings":
        pending = Math.max(0, pending - 1);
        if (!timer && !pending) {
          const response = {...msg.tuning};
          for (const key of Object.keys(client)) delete response[key];
          apply(response);
          $("sync").textContent = "Applied";
        }
        break;
      case "state":
        state = String(msg.state || "").replaceAll("_", " ");
        state = state.replace(/^./, c => c.toUpperCase());
        refresh();
        break;
      case "partial": transcript(text, false); break;
      case "transcript":
        answer = null;
        if (!finalWait) resetTimings();
        finalWait = false;
        sampleEcho = pendingSample?.text === text ? text : null;
        if (sampleEcho) {
          transcript("", false);
          entry("sample", "Voice sample · " + pendingSample.voice, text);
        } else transcript(text, true);
        pendingSample = null;
        break;
      case "delta": {
        if (sampleEcho === text) { sampleEcho = null; break; }
        if (!answer) answer = entry("assistant", "Realtime", "");
        const chat = $("chat");
        const follow = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 65;
        answer.textContent += text;
        if (follow) chat.scrollTop = chat.scrollHeight;
        break;
      }
      case "answer_done": frame = answer = sampleEcho = null; break;
      case "metrics": metrics(msg.values); break;
      case "error": case "note":
        if (msg.type === "error" && queued === "sending") discard();
        entry(msg.type, msg.type === "error" ? "Error" : "Session", text);
        break;
      case "clear": clearPoint(); silence(true); answer = null; break;
      case "view_window": requestedFrame(msg.id); break;
      case "show_click": showClick(msg); break;
      case "image":
        if (msg.active === false && queued === true) {
          clearPoint();
          frame = {jpeg:image};
          discard(false);
        }
        else if (msg.active && queued === "sending") markQueued();
        break;
      case "level": level(msg.prob); break;
    }
  }
  function connect() {
    ready = false;
    notice();
    $("reconnect").hidden = true;
    $("connection").textContent = "Connecting";
    refresh();
    if (!/^[a-f0-9]{64}$/i.test(token)) {
      $("connection").textContent = "Missing link";
      notice("Open the full private lab link again. Reloading removes the session key.", true);
      refresh();
      return;
    }
    const ws = new WebSocket((location.protocol === "https:" ? "wss://" : "ws://") + location.host + "/ws", ["lab", token]);
    socket = ws;
    ws.binaryType = "arraybuffer";
    ws.onmessage = event => {
      if (ws !== socket) return;
      if (ws.protocol !== "lab") { ws.close(); return; }
      try {
        if (event.data instanceof ArrayBuffer) play(event.data);
        else receive(JSON.parse(event.data));
      } catch { notice("Unexpected server response.", true); }
    };
    ws.onclose = () => {
      if (ws !== socket) return;
      ready = false;
      $("connection").textContent = "Disconnected";
      $("connection").classList.remove("ready");
      $("reconnect").hidden = false;
      stop();
      notice("Check your private server and SSH tunnel, then reconnect.");
    };
  }
  document.addEventListener("DOMContentLoaded", () => {
    voices(defaults);
    $("mic").onclick = () => stream ? mute() : startMic();
    $("stop").onclick = stop;
    $("reconnect").onclick = connect;
    for (const id of ["barge", "voice"]) $(id).oninput = settings;
    $("slotA").onclick = () => choose("A");
    $("slotB").onclick = () => choose("B");
    $("save").onclick = () => {
      if (!initial) return;
      saved[slot] = drafts[slot] = snapshot();
      try {
        localStorage.setItem(storageKey(slot), JSON.stringify(saved[slot]));
        $("sync").textContent = "Saved " + slot;
      } catch { $("sync").textContent = "Saved in tab"; }
    };
    $("revert").onclick = () => { if (initial) { apply({...initial,...saved[slot]}); flush(); } };
    $("reset").onclick = () => { if (initial) { apply(initial); flush(); } };
    $("update").onclick = () => {
      if (!initial || !window.reloadVoiceLab) return;
      drafts[slot] = snapshot();
      try { sessionStorage.setItem(storageKey("refresh"), JSON.stringify({slot,drafts})); }
      catch { notice("Unable to preserve tuning. Reload cancelled.", true); return; }
      stop();
      window.reloadVoiceLab();
    };
    $("sample").onclick = () => submit("sample", $("sampleText"));
    $("composer").onsubmit = e => { e.preventDefault(); submit("text", $("question")); };
    $("question").oninput = refresh;
    $("question").onkeydown = e => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("composer").requestSubmit(); }
    };
    $("capture").onclick = capture;
    $("share").onclick = startShare;
    $("stopShare").onclick = stopShare;
    $("closePreview").onclick = closeInspect;
    $("upload").onclick = () => $("file").click();
    $("file").onchange = e => { upload(e.target.files[0]); e.target.value = ""; };
    $("use").onclick = () => {
      if (!image || !send({type:"image", image})) return;
      queued = "sending";
      $("use").hidden = true;
      $("imageLabel").textContent = "Sharing image…";
      refresh();
    };
    $("discard").onclick = () => discard();
    document.addEventListener("keydown", e => { if (e.key === "Escape") stop(); });
    document.ondragover = e => { e.preventDefault(); if (!image && !sharing && !capturing) $("surface").classList.add("drop"); };
    document.ondragleave = () => $("surface").classList.remove("drop");
    document.ondrop = e => {
      e.preventDefault();
      $("surface").classList.remove("drop");
      upload(e.dataTransfer.files[0]);
    };
    window.addEventListener("pagehide", () => { stop(); socket?.close(); audio?.close(); });
    connect();
  });
})();
