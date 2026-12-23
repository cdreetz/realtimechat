"use strict";
(() => {
  const launch = window.takeVoiceLabLaunch();
  let token = "";
  const $ = id => document.getElementById(id);
  const defaults = ["af_heart", "af_bella", "af_sarah", "af_sky", "am_michael", "am_adam"];
  let socket, ready = false, state = "", partial = "", answer, stream, processor, micSource;
  let pendingSample, sampleEcho, hearing = false, voiceMuted = false;
  // A turn can be transcribing while the preceding one is still using tools.
  // Only an actually dispatched transcript owns chat, clicks and speech output.
  const waiting = new Map();
  let starting = false, micEpoch = 0, turnEpoch = 0, audio, allowAudio = true, playback = false, until = 0, tail;
  let image = "", queued = false, captureStream, imageEpoch = 0, capturing = false;
  let tools = false, sharing, pendingMarker;
  let checkingClicks, postingClick, turnStartedAt;
  let checkingControls, postingAction, activeBatch;
  let chatModel = "", switching = false, turnBusy = false, asr = "", tts = "";
  const onPrime = model => model.startsWith("Qwen/");
  const localSpeech = document.documentElement.hasAttribute("data-mlx");
  let customQwen = false, nativeQwen = false;
  // Local frame IDs are for display only. A capture request always reads fresh pixels.
  const markerFrames = new Map();
  let captureSupported = false, captureTag = 0, turnPhotoHost;
  const sources = new Set();
  const connected = () => ready && socket?.readyState === WebSocket.OPEN;
  const pauseMic = () => playback && !$("barge").checked && !hearing;

  // Match the last voiced sample on Prime to the mic callback on this Mac.
  // Only sample counts and local monotonic times are retained, never PCM.
  let micSamples = 0, typedAt;
  const micTimes = [], localStart = new Map(), operations = new Map();
  function timing(msg) {
    if (msg.event === "endpoint" && msg.source === "speech") {
      hearing = false;
      waiting.set(msg.turn,{text:partial});
      partial = "";
      renderInbox();
      refresh();
    }
    if (["done","error","interrupted"].includes(msg.event)) {
      if (waiting.delete(msg.turn)) {
        renderInbox();
        refresh();
      }
      for (const [tag,still] of sharing?.pending || []) {
        if (still.turn === msg.turn) sharing.pending.delete(tag);
      }
    }
    if (msg.event === "speech_end" && Number.isSafeInteger(msg.sample_end)) {
      const block = micTimes.find(b => b.start < msg.sample_end && msg.sample_end <= b.end);
      if (block) localStart.set(msg.turn, block.at - (block.end - msg.sample_end) / 16);
    }
    if (msg.event === "submitted" && msg.source === "typed" && typedAt != null) {
      localStart.set(msg.turn, typedAt);
      typedAt = null;
    }
    if (localStart.size > 24) localStart.delete(localStart.keys().next().value);
    if (msg.event === "tool_dispatch") {
      const row = receipts.get(msg.call_id);
      if (row) row.start = msg.ms;
    }
    if (msg.event === "tool_result") {
      const row = receipts.get(msg.call_id);
      if (row && row.start != null) row.time.textContent = Math.round(msg.ms - row.start) + " ms";
    }
    window.labTiming?.receive(msg);
  }
  function browserStart({id,tool,frame_id}) {
    if (operations.size >= 16) operations.delete(operations.keys().next().value);
    operations.set(id,{turn:activeTurn,tool,frame_id,at:performance.now()});
  }
  function send(message) {
    if (!connected()) return false;
    const op = operations.get(message.id);
    if (op && ["click_result","action_result","marker_result","frame"].includes(message.type)) {
      const now = performance.now(), origin = localStart.get(op.turn);
      const posted = op.tool === "click" && message.ok;
      if (sharing && message.ok && ["click_result","action_result"].includes(message.type)) {
        sharing.lastInput = {id:message.id, at:now, turn:op.turn, frame:op.frame_id,
          armed:sharing.armed, controls:sharing.controls};
      }
      const local = {type:"timing",event:"browser",id:message.id,turn:op.turn,tool:op.tool,
        local_ms:now-op.at,status:posted ? "posted" : message.error || message.status || (message.ok || message.image ? "ok" : "failed")};
      const firstClick = posted ? now : op.firstClick;
      if (firstClick != null && origin != null) local.end_to_ack_ms = firstClick - origin;
      if (op.capture != null) local.capture_ms = op.capture;
      operations.delete(message.id);
      message.local_ms = local.local_ms;
      window.labTiming?.receive(local);
    }
    socket.send(JSON.stringify(message));
    return true;
  }
  function notice(text = "", error = false) {
    $("notice").hidden = !text;
    $("notice").textContent = text;
    $("notice").dataset.kind = error ? "error" : "note";
  }
  function refresh() {
    const online = connected() && !switching;
    const locked = starting || stream ? "Mute the mic to switch." :
      turnBusy || waiting.size ? "Wait for this turn or press Stop to switch." :
      image || capturing ? "Send or discard the image to switch." :
      sharing && !sharing.active ? "Finish choosing a view to switch." : "";
    const picker = $("chatModel");
    picker.disabled = !online || !!locked || picker.options.length < 2;
    const hint = switching ? "Switching models…" : locked ||
      (picker.options.length < 2 ? "Only the GPU model is configured." :
       "Switching starts a new chat and ends sharing. OpenAI receives new text and images when selected.");
    if ($("modelHint").textContent !== hint) $("modelHint").textContent = hint;
    $("stop").disabled = !connected();
    for (const id of ["voice", "sample", "question"]) $(id).disabled = !online;
    $("mic").disabled = !online || starting || !navigator.mediaDevices?.getUserMedia;
    $("mic").setAttribute("aria-pressed", String(!!stream));
    $("micLabel").textContent = starting ? "Starting…" : stream ? "Mute mic" : "Start mic";
    const display = !!navigator.mediaDevices?.getDisplayMedia;
    $("sharing").hidden = !sharing;
    refreshClicks();
    $("share").hidden = !tools || !!sharing || !display;
    $("share").disabled = !online || !!image || capturing;
    const restore = rememberedInput();
    $("share").textContent = restore === "layout" ? "Share + window controls" : restore === "controls" ? "Share + mouse & keyboard" :
      restore === "clicks" ? "Share + clicks" : "Share view";
    $("forgetInput").hidden = !restore || $("share").hidden;
    $("shareInfo").hidden = !tools || !display || !!sharing;
    $("eachTurnLabel").hidden = !captureSupported || !display || !!image || capturing;
    $("eachTurn").disabled = !online || !enabled("view_window");
    const auto = captureSupported && client.eachTurn && enabled("view_window");
    $("shareInfo").textContent = !enabled("view_window") ? "View Window is disabled in Tools." :
      auto ? "While sharing, the selected model sees the screen with each message" +
        (controls.get("observe_actions")?.input.checked ? " and after actions." : ".") :
        "While sharing, the model can request a screenshot with View Window.";
    if (sharing?.active && auto !== sharing.eachTurn) {
      sharing.eachTurn = auto;
      sharing.pending.clear();
      sharing.latest = null;
      cancelClick();
      cancelAction();
      send({type:"share",active:true,each_turn:auto});
      sharing.status();
    }
    $("capture").disabled = !online || !!image || !display || !!sharing || capturing;
    $("upload").disabled = !online || !!image || !!sharing || capturing;
    $("send").disabled = !online || !$("question").value.trim() || (!!image && queued !== true);
    $("playing").hidden = !sources.size;
    $("status").textContent = !connected() ? $("connection").textContent :
      starting ? "Waiting for microphone" : stream && pauseMic() ? "Mic paused" :
      hearing && stream ? "Transcribing" :
      state || (stream ? "Listening" : "Ready · Mic off");
  }
  function displayModel(id) {
    chatModel = id;
    $("chatModel").value = id;
    const custom = customQwen && onPrime(id);
    $("models").textContent = [asr,custom ? id + "-FP8 · H200" + (nativeQwen ? " v3" : "") : id,tts].filter(Boolean).join("  ·  ");
    for (const key of ["temperature","top_p","top_k","repeat_penalty","qwen_low_reasoning"]) {
      const control = controls.get(key);
      if (!control) continue;
      const fixed = custom && !nativeQwen && key !== "qwen_low_reasoning";
      control.input.disabled = !onPrime(id) || fixed;
      control.input.title = fixed ? "The custom engine uses greedy decoding at temperature 0." : "";
      if (control.number) {
        control.number.disabled = control.input.disabled;
        control.number.title = control.input.title;
      }
    }
    refresh();
  }
  function selectModel() {
    const picker = $("chatModel");
    const id = picker.value;
    picker.value = chatModel;
    if (picker.disabled || !id || id === chatModel) return;
    switching = send({type:"model",model:id});
    refresh();
  }
  // The model can stream hundreds of deltas between browser paints. Keep
  // transcript data synchronous for the trace, but measure the chat at most
  // once per frame so forced layout doesn't hold up incoming PCM or input.
  let pendingScroll = 0;
  function appendDelta(text) {
    const chat = $("chat");
    if (!pendingScroll) {
      const follow = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 65;
      const originalTop = chat.scrollTop;
      pendingScroll = requestAnimationFrame(() => {
        pendingScroll = 0;
        if (follow && chat.scrollTop >= originalTop) chat.scrollTop = chat.scrollHeight;
      });
    }
    if (answer.firstChild) answer.firstChild.appendData(text);
    else answer.textContent = text;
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
  // Keep trace state in the tab only. The original transcript is independent.
  const traces = [], receipts = new Map();
  let inspectingTrace, calledThisTurn = false;
  const historyRows = [];
  let historySize = 0, dropped = 0, latestTurn = null, latestStage = "", tailBracket;
  let effective = {}, activeTurn = null;
  function traceContext() {
    // Only include recognized controls. Never copy arbitrary server fields,
    // browser media device IDs, connection parameters or credentials.
    const settings = snapshot();
    for (const key of Object.keys(snapshot(false))) {
      if (typeof effective[key] === typeof settings[key]) settings[key] = effective[key];
    }
    const track = stream?.getAudioTracks()[0]?.getSettings?.();
    for (const key of ["noiseSuppression","echoCancellation","autoGainControl"]) {
      if (typeof track?.[key] === "boolean") settings[key] = track[key];
    }
    return {type:"context",turn:activeTurn,model:chatModel,sharing:!!sharing?.active,each_turn:!!sharing?.eachTurn,
      clicksAllowed:enabled("click") && !!(sharing?.armed || sharing?.controls),
      controlsAllowed:!!sharing?.controls,windowLayoutAllowed:!!sharing?.controls?.layout,settings};
  }
  function updateTraceStatus() {
    $("traceLatest").disabled = !historyRows.length;
    if (!historyRows.length && !dropped) {
      $("traceStatus").textContent = "No events yet. Ask a question to see the model requests and replies.";
      return;
    }
    const latest = latestTurn == null ? "Agent history" : "Latest turn " + latestTurn;
    $("traceStatus").textContent = [latest,latestStage,historyRows.length + " events",
      dropped ? dropped + " older events dropped" : ""].filter(Boolean).join(" · ");
  }
  function latestTrace() {
    const area = $("traceJSON");
    const start = historyRows.findLast(r => r.node.className === "transcript") || historyRows[0];
    if (start) area.scrollTop += start.node.getBoundingClientRect().top - area.getBoundingClientRect().top - 12;
  }
  function record(event, item = null) {
    const area = $("traceJSON");
    if (!historyRows.length) {
      area.textContent = "[";
      tailBracket = document.createElement("span");
      tailBracket.textContent = "\n]";
    }
    // Append one node per event instead of rewriting the reader's selection.
    const node = document.createElement("span");
    if (event.type === "transcript") node.className = "transcript";
    const json = "  " + JSON.stringify(event,null,2).replaceAll("\n","\n  ");
    node.textContent = (historyRows.length ? ",\n" : "\n") + json;
    const size = new TextEncoder().encode(node.textContent).length;
    if (item?.option) item.option.traceNode = node;
    historyRows.push({node,size,item});
    historySize += size;
    area.append(node,tailBracket);
    if (event.type === "transcript") { latestTurn = event.turn; latestStage = ""; }
    if (event.type === "trace" && event.kind === "request") latestStage = event.stage + " request";
    while (traces.length > 1024 || historyRows.length > 2048 || historySize > 16 * 1024 * 1024) {
      const oldest = historyRows.shift();
      historySize -= oldest.size;
      dropped++;
      oldest.node.remove();
      if (oldest.item) {
        traces.shift();
        removeThumbnail(oldest.item);
        oldest.item.row.remove();
      }
      const first = historyRows[0]?.node;
      if (first) first.textContent = first.textContent.slice(1);
    }
    $("clearTrace").hidden = false;
    updateTraceStatus();
  }
  // Keep a bounded set of unique JPEGs. Multiple requests can reference one
  // image, but only the original live frame can authorize a click.
  const debugFrames = new Map();
  function forgetFrame(frame, reason) {
    if (inspectingTrace === frame) closeInspect();
    frame.gallery.remove();
    for (const button of frame.buttons) {
      button.replaceWith(missingImage(frame.id,reason));
    }
    frame.buttons.clear();
    debugFrames.delete(frame.id);
  }
  function removeThumbnail(item) {
    if (item.receipt) {
      item.receipt.row.remove();
      if (receipts.get(item.receipt.id) === item.receipt) receipts.delete(item.receipt.id);
    }
    for (const {frame,button} of item.thumbnails) {
      frame.buttons.delete(button);
      button.remove();
      if (!frame.buttons.size && debugFrames.get(frame.id) === frame) forgetFrame(frame,"expired");
    }
    item.option?.remove();
    updateCallMenu();
  }
  function updateCallMenu() {
    const menu = $("traceCalls");
    menu.disabled = menu.options.length < 2;
    menu.options[0].textContent = menu.disabled ? "No tool calls" : "Jump to tool…";
  }
  function clearTrace() {
    window.labTiming?.clear();
    if ($("traceDialog").open) $("traceDialog").close();
    $("traceJSON").replaceChildren();
    $("traceStatus").textContent = "";
    historyRows.length = historySize = dropped = 0;
    tailBracket = latestTurn = null;
    latestStage = "";
    for (const item of traces.splice(0)) {
      removeThumbnail(item);
      item.row.remove();
    }
    $("clearTrace").hidden = true;
  }
  function purgeScreen() {
    // Ending capture revokes access to pixels, not the history of tool calls.
    cancelClick();
    disarmControls();
    clearPoint();
    sharing?.pending?.clear();
    markerFrames.clear();
    for (const frame of debugFrames.values()) forgetFrame(frame,"removed when sharing stopped");
  }
  function trimTraceImages() {
    while (debugFrames.size > client.traceImages) {
      forgetFrame(debugFrames.values().next().value,client.traceImages ? "preview expired" : "previews off");
    }
  }
  function missingImage(id, reason) {
    const note = document.createElement("span");
    note.className = "trace-missing";
    note.textContent = "[image:" + id + "] · " + reason;
    return note;
  }
  function makeFrameButton(frame, label) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "trace-inspect";
    const img = document.createElement("img");
    img.dataset.frameId = String(frame.id);
    img.className = "trace-frame";
    img.alt = "Inspect image " + frame.id;
    img.src = frame.src;
    const caption = document.createElement("span");
    caption.textContent = label + " · [image:" + frame.id + "]";
    button.append(img,caption);
    button.onclick = event => {
      event.preventDefault();
      event.stopPropagation();
      inspectingTrace = frame;
      const photo = img.cloneNode(true);
      photo.className = "";
      photo.onclick = () => photo.classList.toggle("full-size");
      $("inspectLabel").textContent = "Image " + frame.id + " · " + img.naturalWidth + " × " + img.naturalHeight + " · Click to zoom";
      $("inspectPhoto").replaceChildren(photo);
      $("inspectView").showModal();
    };
    return button;
  }
  function attachFrame(item, id, source) {
    let frame = debugFrames.get(id);
    const still = markerFrames.get(id);
    const fresh = !frame && still && !still.traced && still.turn === activeTurn;
    if (fresh) {
      still.traced = true;
      if (client.traceImages > 0) {
        frame = {id,turn:activeTurn,src:"data:image/jpeg;base64," + still.jpeg,buttons:new Set()};
        frame.gallery = makeFrameButton(frame,"Turn " + activeTurn);
        debugFrames.set(id,frame);
        $("traceFrames").prepend(frame.gallery);
        if (still.automatic && !still.postAction && turnPhotoHost) {
          const thumb = makeFrameButton(frame,"Shared view");
          thumb.classList.add("turn-photo");
          thumb.lastChild.textContent = "Shared view";
          frame.buttons.add(thumb);
          item.thumbnails.push({frame,button:thumb});
          turnPhotoHost.append(thumb);
        }
      }
    }
    if (!frame) {
      item.photos.append(missingImage(id,client.traceImages ? "preview unavailable" : "previews off in Screenshots"));
      return;
    }
    const label = fresh ? source : frame.turn === activeTurn ? "This turn" : "From turn " + frame.turn;
    const button = makeFrameButton(frame,label);
    if (fresh) button.classList.add("trace-new");
    frame.buttons.add(button);
    item.thumbnails.push({frame,button});
    item.photos.append(button);
  }
  function traceImages(item, messages) {
    const ids = new Set();
    for (const message of messages || []) {
      const parts = message?.type === "function_call_output" ? message.output : message?.content;
      if (!Array.isArray(parts)) continue;
      for (const part of parts) {
        const url = part?.type === "input_image" ? part.image_url : part?.image_url?.url;
        const match = typeof url === "string" && /^\[image:(\d+)\]$/.exec(url);
        if (match) ids.add(Number(match[1]));
      }
    }
    for (const id of [...ids].reverse()) attachFrame(item,id,"Attached");
    return ids.size;
  }
  function scrollLabel({dx,dy,x,y}) {
    const delta = [dy && (dy > 0 ? "↑ " : "↓ ") + Math.abs(dy),
      dx && (dx > 0 ? "→ " : "← ") + Math.abs(dx)].filter(Boolean).join(" ");
    const at = Number.isInteger(x) && Number.isInteger(y) ? x + ", " + y : "at pointer";
    return "Scroll " + delta + " px · " + at;
  }
  function activity(item, kind, data) {
    if (kind === "tool_call") {
      const row = document.createElement("details");
      row.className = "receipt";
      row.dataset.tool = data.name;
      const summary = document.createElement("summary"), title = document.createElement("strong");
      const outcome = document.createElement("span"), time = document.createElement("time");
      const pre = document.createElement("pre");
      outcome.className = "outcome";
      title.textContent = ({view_window:"Screenshot",show_click:"Point",action:"Action",click:"Click",move:"Move",drag:"Drag",
        scroll:"Scroll",press:"Press",hold:"Hold",hotkey:"Shortcut",list_windows:"List windows",set_window_frame:"Arrange window",release:"Release",text:"Type",draw:"Draw",sleep:"Sleep",wait:"Wait"})[data.name] || data.name;
      const a = data.arguments;
      if (data.name === "action" && Array.isArray(a?.commands)) {
        title.textContent += " · " + a.commands.length + (a.commands.length === 1 ? " step" : " steps");
        const wheel = a.commands.find(c => c?.op === "scroll");
        if (wheel) title.textContent += " · " + scrollLabel(wheel);
      }
      if (a?.button) title.textContent += " · " + a.button;
      if (a?.key) title.textContent += " · " + (typeof a.modifiers === "string" ? a.modifiers + "+" + a.key : a.key);
      if (Number.isInteger(a?.window_id)) title.textContent += " #" + a.window_id;
      if (data.name === "scroll" && a) title.textContent = scrollLabel(a);
      else if (Number.isInteger(a?.x) && Number.isInteger(a?.y)) title.textContent += " · " + a.x + ", " + a.y;
      const drag = data.name === "drag" ? a : Array.isArray(a?.commands) && a.commands.find(c => c?.op === "drag");
      if (Number.isInteger(drag?.to_x) && Number.isInteger(drag?.to_y)) {
        if (data.name === "action") title.textContent += " · Drag " + drag.x + ", " + drag.y;
        title.textContent += " → " + drag.to_x + ", " + drag.to_y;
      }
      outcome.textContent = "Running…";
      pre.textContent = JSON.stringify({call:data},null,2);
      summary.append(title,outcome,time);
      row.append(summary,pre);
      item.receipt = {row,summary,pre,outcome,time,id:data.id,call:data,turn:activeTurn};
      receipts.set(data.id,item.receipt);
      $("chat").append(row);
    } else if (kind === "tool_result") {
      const r = receipts.get(data.id);
      if (!r || r.turn !== activeTurn) return;
      const result = data.result || {};
      r.complete = true;
      r.row.dataset.state = data.status === "ok" ? "ok" : "failed";
      r.outcome.textContent = data.status === "controls_not_enabled" ? "Turn on Allow mouse & keyboard for this share" :
        data.status === "fresh_screenshot_required" ? "Needs a new shared-screen capture" :
        data.status === "controls_update_required" ? "Update Voice Lab Controls.app to use this tool" :
        data.status === "old_launcher" ? "Reopen Voice Lab with the updated launcher" :
        data.status === "action_unconfirmed_do_not_retry" ? "Unconfirmed · check the screen before repeating" :
        data.status === "window_access_disabled" ? "Enable window titles & layout for this share" :
        data.status === "no_progress" ? "Stopped repeated drag · target unchanged" :
        data.status === "window_mismatch" ? "Actual bounds differ from requested layout" :
        data.status !== "ok" ? String(data.status).replaceAll("_"," ") :
        data.tool === "list_windows" ? (result.windows?.length ?? 0) + " windows" :
        data.tool === "set_window_frame" ? (result.verified ? "Bounds verified" : "Unconfirmed") :
        data.tool === "click" ? (result.input_posted ? "Mouse input posted" : "Unconfirmed") :
        data.tool === "scroll" ? (result.input_posted ? "Wheel sent" : "Unconfirmed") :
        data.tool === "show_click" ? "Sent to shared display" :
        data.tool === "view_window" ? "Captured" : data.tool === "draw" ? "Annotation only" :
        data.tool === "release" ? "Released" : result.input_posted ? "Input posted" : "Done";
      if (data.tool === "action") {
        if (data.status === "ok") r.outcome.textContent = "Steps sent";
        else if (Number.isInteger(result.failed_step)) r.outcome.textContent =
          "Step " + result.failed_step + " · " + r.outcome.textContent;
      }
      if (data.status === "ok" && result.screen_unchanged) {
        r.outcome.textContent = "Input posted · Screen unchanged";
      } else if (data.status === "ok" && result.verified && result.observed_drag) {
        const {dx_px:x, dy_px:y} = result.observed_drag;
        const motion = [x && Math.abs(x) + " px " + (x > 0 ? "right" : "left"),
          y && Math.abs(y) + " px " + (y > 0 ? "down" : "up")].filter(Boolean).join(", ");
        r.outcome.textContent = "Visible movement · " + motion;
      } else if (data.tool !== "view_window") {
        if (data.image) r.outcome.textContent += " · Screen captured";
        else if (result.screen_error) r.outcome.textContent += " · Screen unavailable";
      }
      r.pre.textContent = JSON.stringify({call:r.call,result:data},null,2);
      // Keep post-action frames in the raw trace without filling the chat.
      const frame = data.tool === "view_window" && item.thumbnails[0]?.frame;
      if (frame) {
        const button = makeFrameButton(frame,"Inspect screenshot");
        frame.buttons.add(button);
        item.thumbnails.push({frame,button});
        r.summary.insertBefore(button,r.time);
      }
    }
  }
  function finishActions() {
    for (const r of receipts.values()) {
      if (!r.complete && r.turn === activeTurn) {
        r.complete = true;
        r.row.dataset.state = "failed";
        r.outcome.textContent = "No result received";
      }
    }
  }
  function finishMessage() {
    if (!answer) return;
    const raw = answer.textContent;
    record({type:"assistant",turn:activeTurn,text:raw});
    // Format simple emphasis safely while leaving raw output byte-for-byte intact.
    if (raw.includes("**")) {
      const parts = raw.split(/\*\*([^*\n]+)\*\*/g);
      answer.replaceChildren(...parts.map((s,i) => {
        if (!(i % 2)) return document.createTextNode(s);
        const bold = document.createElement("strong");
        bold.textContent = s;
        return bold;
      }));
    }
    if (!calledThisTurn) {
      const badge = document.createElement("small");
      badge.className = "no-tools";
      badge.textContent = "Text only · No tool calls";
      answer.previousElementSibling.append(badge);
    }
    answer = null;
  }
  function trace(msg) {
    const {kind,stage,data} = msg;
    if (stage === "chat" && kind === "attachment" && data) {
      const session = sharing;
      const still = session?.pending.get(data.tag);
      session?.pending.delete(data.tag);
      if (data.status === "ok" && data.frame_id === activeTurn && still && live(session) &&
          still.epoch === turnEpoch && session.eachTurn && (!still.turn || still.turn === activeTurn)) {
        session.latest = data.frame_id;
        session.keyboardFrame = null;
        rememberFrame({...still,id:data.frame_id});
      }
    }
    if (stage !== "chat" || !data || typeof data !== "object" ||
        !["request","response","tool_call","tool_result"].includes(kind)) {
      record(msg);
      return;
    }
    const chat = $("chat");
    const follow = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 65;
    const row = document.createElement("details");
    row.className = "trace";
    row.dataset.stage = stage;
    row.dataset.kind = kind;
    const summary = document.createElement("summary");
    const title = document.createElement("strong");
    const info = document.createElement("span");
    const photos = document.createElement("span");
    photos.className = "trace-photos";
    const item = {row,photos,thumbnails:[]};
    summary.append(title,info);
    if (kind === "request") {
      const input = data.messages ?? data.input;
      const n = traceImages(item,input);
      title.textContent = data.tool_choice === "none" ? "Model input · Text-only reply" : "Model input";
      info.textContent = " · " + (n ? n + (n === 1 ? " image" : " images") : "No images") + " · View request JSON";
    } else if (kind === "tool_call" || kind === "tool_result") {
      const call = kind === "tool_call";
      const name = call ? data.name : data.tool;
      title.textContent = (call ? "Tool call · " : "Tool result · ") + name;
      if (!call) {
        info.textContent = " · " + data.status;
        if (data.status !== "ok") {
          row.dataset.status = "error";
          if (sharing) sharing.keyboardFrame = null;
          // A malformed tool call can fail on the server without ever
          // reaching the browser. Never carry a modifier past that failure.
          if (sharing?.held.size) cancelAction();
        }
        const match = /^\[image:(\d+)\]$/.exec(data.image || "");
        if (match) attachFrame(item,Number(match[1]),"Screenshot");
      }
      const value = document.createElement("code");
      const payload = call ? data.arguments : data.result;
      value.textContent = typeof payload === "string" ? payload : JSON.stringify(payload,null,2);
      summary.append(value);
      item.option = new Option("Turn " + activeTurn + " · " + (call ? "Call " : "Result ") + name,kind + "-" + data.id);
      $("traceCalls").add(item.option);
      updateCallMenu();
    } else {
      const output = Array.isArray(data.output) ? data.output : [];
      const calls = data.tool_calls ?? output.filter(m => m.type === "function_call");
      title.textContent = "Model output";
      info.textContent = calls.length ? " · " + calls.map(c => c.function?.name || c.name).join(", ") :
        data.status === "incomplete" || data.status === "failed" ? " · " + data.status :
        (calledThisTurn ? " · No further calls" : " · No tool calls");
      if (calls.length) calledThisTurn = true;
      finishMessage();
    }
    summary.append(photos);
    const raw = document.createElement("pre");
    raw.textContent = JSON.stringify(msg,null,2);
    row.append(summary,raw);
    $("blank").hidden = true;
    chat.append(row);
    activity(item,kind,data);
    traces.push(item);
    record(msg,item);
    trimTraceImages();
    if (follow) chat.scrollTop = chat.scrollHeight;
  }
  function finishTrace() {
    finishActions();
    finishMessage();
    if (activeTurn != null && sampleEcho) record({type:"assistant",turn:activeTurn,text:sampleEcho});
    activeTurn = null;
    trimMarkerFrames();
  }
  function renderInbox() {
    const inbox = $("voiceInbox");
    const rows = [];
    function line(label, text, id) {
      const row = document.createElement("div");
      const tag = document.createElement("b");
      const body = document.createElement("span");
      if (id != null) row.dataset.turn = id;
      tag.textContent = label;
      body.textContent = body.title = text;
      row.append(tag,body);
      rows.push(row);
    }
    for (const [turn,item] of waiting) {
      if (item.text) line(item.queued ? "Queued" : "Transcribing",item.text,turn);
    }
    if (partial) line("Hearing",partial);
    inbox.replaceChildren(...rows);
    inbox.scrollTop = inbox.scrollHeight;
  }
  function resetInbox() {
    hearing = false;
    partial = "";
    waiting.clear();
    renderInbox();
  }
  function resetTimings() {
    $("metrics").replaceChildren();
    $("waiting").textContent = "Measuring…";
    $("waiting").hidden = false;
  }
  function metrics(values, turn) {
    if (!values || typeof values !== "object") return;
    if (waiting.has(turn)) {
      waiting.get(turn).metrics = {...waiting.get(turn).metrics,...values};
      return;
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
  const client = {eachTurn:true, inputGain:1, playbackGain:1, echoTail:400, noiseSuppression:true,
    echoCancellation:true, autoGainControl:false, jpegQuality:.82, maxImageEdge:1536, traceImages:8};
  const windowTools = ["list_windows","set_window_frame"];
  const inputTools = ["move","click","drag","scroll","press","hold","hotkey","text",...windowTools];
  const visualTools = ["view_window","show_click","draw","action","sleep","wait",...inputTools];
  const enabled = tool => visualTools.includes(tool) && controls.get(tool + "_enabled")?.input.checked !== false &&
    (tool !== "hotkey" || (enabled("hold") && enabled("press"))) &&
    (tool !== "set_window_frame" || enabled("list_windows"));
  const historyLimit = () => Number(controls.get("screenshot_history")?.input.value) || 0;
  const localFields = [
    ["inputGain","Input gain ×",0,4,.05], ["playbackGain","Playback gain ×",0,2,.05],
    ["echoTail","Echo tail (ms)",0,1600,10], ["noiseSuppression","Noise suppression"],
    ["echoCancellation","Echo cancellation"], ["autoGainControl","Automatic gain"],
    ["jpegQuality","JPEG quality",.25,1,.01], ["maxImageEdge","Max image edge (px)",512,1536,32],
    ["traceImages","Keep frames in trace",0,32,1]
  ];
  let timer, outputGain, slot = "A", initial, saved = {}, drafts = {}, pending = 0;
  const storageKey = id => "realtime.voice.lab.v1." + id;
  // Only remember a successful choice, never a live grant or helper credentials.
  // A fresh browser picker, live monitor and new Mac check are always required.
  function inputPreference() {
    try { return localStorage.getItem(storageKey("input")); }
    catch { return "never"; }
  }
  function rememberedInput() {
    const mode = inputPreference();
    return mode === "layout" || mode === "controls" || mode === "clicks" ? mode : "";
  }
  function saveInput(session) {
    if (session !== sharing || !session) return;
    const mode = !$("rememberInput").checked ? "never" :
      session.controls?.layout ? "layout" : session.controls ? "controls" : session.armed ? "clicks" : "";
    try { localStorage.setItem(storageKey("input"), mode); }
    catch { notice("Browser storage is unavailable. Controls will apply only to this share."); }
  }
  function restoreTuning(data) {
    // The v2 adapter ignored the saved sampling sliders. Applying those
    // dormant values on first v3 launch would silently enable sampling.
    if (nativeQwen && data && !data.nativeSampling) {
      data = {...data, nativeSampling:true};
      for (const key of ["temperature","top_p","top_k","repeat_penalty"]) data[key] = initial[key];
    }
    // Old saved profiles could silently turn off microphone capture during replies.
    // Respect explicit changes saved with this version, including disabling it.
    if (!data || data.interruptionVersion === 2) return data;
    const updated = {...data, barge:true};
    if (updated.barge_ms === 390) updated.barge_ms = initial.barge_ms;
    if (Math.abs(updated.barge_threshold - .86) < .00001) updated.barge_threshold = initial.barge_threshold;
    return updated;
  }
  function saveForReload() {
    drafts[slot] = snapshot();
    sessionStorage.setItem(storageKey("refresh"), JSON.stringify({slot,drafts,model:chatModel}));
  }
  function snapshot(local = true) {
    const out = {voice:$("voice").value, barge:$("barge").checked};
    if (local) out.interruptionVersion = 2;
    if (local && nativeQwen) out.nativeSampling = true;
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
    trimMarkerFrames();
    trimTraceImages();
    $("echo").textContent = $("barge").checked ?
      (controls.get("interrupt_actions")?.input.checked ?
        "Speech mutes the voice. A new transcript interrupts running tools." :
        "Speech mutes the voice. Actions continue. Press Stop to cancel.") :
      "An ongoing request keeps recording. New speech pauses during playback and for " + client.echoTail + " ms after.";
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
    bind("eachTurn",$("eachTurn"),null,true);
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
        summary.textContent = group === "Sampling" ? "Sampling · Qwen only" : group || "More settings";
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
      const group = ["jpegQuality","maxImageEdge","traceImages"].includes(key) ? "Screenshots" : "Browser controls";
      knob({key,label,min,max,step,group,type:min == null ? "boolean" : "number"},true);
    }
    for (const [group, text] of [
      ["Browser controls","Noise suppression, echo cancellation and automatic gain apply on the next mic start."],
      ["Screenshots","With Attach every turn on, actions can return a fresh screen. The wait ends early when the view settles. On demand, the model can request get_screen in an action. Requests retain up to 2 images on Qwen and 8 on OpenAI."]
    ]) {
      const hint = document.createElement("small");
      hint.className = "hint";
      hint.textContent = text;
      groups.get(group).append(hint);
    }
    apply({...msg.tuning, ...client});
    initial = snapshot();
    for (const id of ["A","B"]) {
      try { saved[id] = restoreTuning(JSON.parse(localStorage.getItem(storageKey(id)))) || initial; }
      catch { saved[id] = initial; }
      drafts[id] ??= saved[id];
    }
    let resumeModel = chatModel;
    if (!previous) {
      try {
        const pending = JSON.parse(sessionStorage.getItem(storageKey("refresh")));
        sessionStorage.removeItem(storageKey("refresh"));
        if (pending && ["A", "B"].includes(pending.slot) &&
            performance.getEntriesByType("navigation")[0]?.type === "reload") {
          resumeModel = pending.model;
          slot = pending.slot;
          for (const name of ["A","B"]) drafts[name] = restoreTuning(pending.drafts?.[name]) || saved[name];
          for (const name of ["A","B"]) $("slot" + name).setAttribute("aria-pressed", String(slot === name));
          $("save").textContent = "Save " + slot;
        }
      } catch {}
    }
    apply(previous || drafts[slot]);
    $("update").disabled = !window.reloadVoiceLab;
    flush();
    return resumeModel;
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
    if (playback !== active) {
      playback = active;
      send({type:"playback", active});
      if (pauseMic()) level(0);
    }
    refresh();
  }
  function endPlayback() {
    if (!$("barge").checked && client.echoTail > 0) {
      tail = setTimeout(() => setPlayback(false), client.echoTail);
      refresh();
    } else setPlayback(false);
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
    if (tailGuard && playback) endPlayback();
    else setPlayback(false);
  }
  function play(data) {
    if (!allowAudio || voiceMuted || !audio || !data.byteLength || data.byteLength % 4) return;
    const view = new DataView(data);
    const buffer = audio.createBuffer(1, data.byteLength / 4, 24000);
    const pcm = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) pcm[i] = view.getFloat32(i * 4, true);
    const src = audio.createBufferSource();
    src.buffer = buffer;
    src.connect(outputGain);
    clearTimeout(tail);
    const first = !sources.size;
    sources.add(src);
    src.onended = () => {
      sources.delete(src);
      src.disconnect();
      if (!sources.size) endPlayback();
    };
    // Schedule the first chunk immediately, then join later chunks at the
    // previous buffer's exact end without waiting for the rest of the reply.
    const start = Math.max(until,audio.currentTime);
    src.start(start);
    until = start + buffer.duration;
    if (first) setPlayback(true);
  }
  function level(prob) {
    const p = Math.min(1, Math.max(0, +prob || 0));
    $("level").style.transform = "scaleX(" + p + ")";
    $("prob").textContent = Math.round(p * 100) + "%";
  }
  function mute() {
    micEpoch++;
    starting = false;
    hearing = false;
    partial = "";
    renderInbox();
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
        if (epoch !== micEpoch || !connected() || !stream || pauseMic()) {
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
        if (bytes) {
          const start = micSamples;
          micSamples += bytes / 4;
          micTimes.push({start,end:micSamples,at:performance.now()});
          if (micTimes.length > 256) micTimes.shift();
          socket.send(out.buffer.slice(0, bytes));
        }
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
  function encode(source, width, height, picture) {
    if (!(width > 0 && height > 0)) throw Error();
    const canvas = document.createElement("canvas");
    let scale = Math.min(1, client.maxImageEdge / Math.max(width, height));
    let quality = client.jpegQuality;
    let jpeg;
    for (let attempt = 0; attempt < 10; attempt++) {
      canvas.width = Math.max(1, Math.round(width * scale));
      canvas.height = Math.max(1, Math.round(height * scale));
      canvas.getContext("2d").drawImage(source, 0, 0, canvas.width, canvas.height);
      jpeg = canvas.toDataURL("image/jpeg", quality).split(",")[1];
      if (jpeg && jpeg.length <= 360 * 1024 * 4 / 3) break;
      if (quality > .55 && attempt < 2) quality = Math.max(.55, quality * .8);
      else scale *= .77;
    }
    if (!jpeg || jpeg.length > 360 * 1024 * 4 / 3) throw Error();
    if (picture) {
      picture.width = canvas.width;
      picture.height = canvas.height;
    }
    return jpeg;
  }
  function preview(source, width, height) {
    image = encode(source, width, height);
    $("thumb").src = "data:image/jpeg;base64," + image;
    $("imageReview").hidden = false;
    $("imageLabel").textContent = "Local preview. Attach to share this image with your next question. Screenshot history applies.";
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
    inspectingTrace = null;
    if ($("inspectView").open) $("inspectView").close();
    $("inspectPhoto").replaceChildren();
    $("inspectLabel").textContent = "";
  }
  function clearPoint() {
    pendingMarker?.(false);
    try { window.voiceLabPointer?.(); } catch {}
    if (!inspectingTrace) closeInspect();
  }
  function stopShare(keepTrace = false) {
    const old = sharing;
    old?.inspection?.abort();
    if (old?.cursor) window.voiceLabCursor?.(false,old.screen);
    disarmControls();
    disarmClicks();
    sharing = null;
    if (!keepTrace) purgeScreen();
    if (!old) return;
    old.stream?.getTracks().forEach(track => {
      track.onended = track.onmute = track.onunmute = null;
      track.stop();
    });
    if (old.video) { old.video.onresize = null; old.video.srcObject = null; }
    if (old.active) {
      resetInbox();
      send({type:"share",active:false});
    }
    refresh();
  }
  async function startShare(event) {
    if (!connected() || !tools || sharing || image || capturing) return;
    if (activeBatch) cancelAction();
    const restore = event?.isTrusted ? rememberedInput() : "";
    $("rememberInput").checked = inputPreference() !== "never";
    const session = sharing = {pending:new Map(),held:new Set()};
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
      const status = session.status = () => {
        if (session !== sharing) return;
        if (track.muted) purgeScreen();
        const cursor = !!session.active && surface === "screen" && !displayBlock(session);
        if (cursor !== !!session.cursor) {
          session.cursor = cursor;
          window.voiceLabCursor?.(cursor,session.screen);
        }
        $("shareStatus").textContent = track.muted ? "Sharing paused" :
          "Sharing " + surface + (session.eachTurn ? " · every turn" : " on request");
        refreshClicks();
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
      session.eachTurn = captureSupported && client.eachTurn && enabled("view_window");
      if (track.readyState !== "live" || !send({type:"share",active:true,each_turn:session.eachTurn})) throw Error();
      // Chrome's screen object describes the monitor containing this tab,
      // which may be a different display from the one being shared.
      if (surface === "screen" && window.screen?.isExtended !== false) {
        session.screen = [video.videoWidth,video.videoHeight];
      }
      video.onresize = status;
      session.active = true;
      status();
      refresh();
      if (!displayBlock(session) && window.voiceLabInspectControls) {
        // Discovery is passive. A deliberate grant always takes precedence.
        const inspection = session.inspection = new AbortController();
        window.voiceLabInspectControls(inspection.signal).then(({status}) => {
          if (session !== sharing || session.inspection !== inspection || inspection.signal.aborted) return;
          session.compatibility = status === "old_launcher" || status === "controls_update_required" ? status : "";
          refreshControls();
        });
      }
      if (restore && restore === rememberedInput() && !displayBlock(session)) {
        if (restore === "controls" || restore === "layout") await setControls(session, true, restore === "layout");
        else await setClicks(session, true);
      }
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
  const clickHints = {
    tool_disabled:"Enable Click in Tools first.",
    sharing_not_enabled:"Waiting for a live share.",
    monitor_required:"Share your entire screen instead of a tab or window.",
    multiple_displays:"The Mac couldn’t uniquely identify the shared display. Choose a screen with a distinct aspect ratio.",
    display_changed:"The display changed. Share your entire screen again.",
    helper_unavailable:"Open ~/Applications/Open Voice Lab.app to connect Voice Lab Clicks.app.",
    old_launcher:"This tab uses the old Mac helper. Open ~/Applications/Open Voice Lab.app and use the new tab.",
    accessibility_denied:"Clicks only requires ~/Applications/Voice Lab Clicks.app in Device Control and Data Access. If you use Allow mouse & keyboard, it already includes clicks.",
    click_expired:"The request expired. Check the screen and try again.",
    click_cancelled:"The click was cancelled.",
    click_failed:"The Mac helper could not confirm the click. Check the screen before retrying."
  };
  function displayBlock(session) {
    if (!connected() || !live(session)) return "sharing_not_enabled";
    if (session.track.getSettings?.().displaySurface !== "monitor") return "monitor_required";
    const screen = window.screen;
    const {videoWidth:w,videoHeight:h} = session.video;
    if (session.screen) return screen?.isExtended === false || !w || !h ||
      w !== session.screen[0] || h !== session.screen[1] ? "display_changed" : "";
    if (screen?.isExtended !== false) return "display_changed";
    if (!(Math.abs((w/h) / (screen.width/screen.height) - 1) < .01)) return "display_changed";
    return "";
  }
  function clickBlock(session) {
    if (!enabled("click")) return "tool_disabled";
    if (session?.screen) return controlsBlock(session);
    return displayBlock(session) || (typeof window.voiceLabClick !== "function" ||
      typeof window.voiceLabClickStatus !== "function" ? "helper_unavailable" : "");
  }
  function cancelClick() {
    postingClick?.abort();
    postingClick = null;
  }
  function disarmClicks(error = "") {
    cancelClick();
    checkingClicks?.abort();
    checkingClicks = null;
    if (sharing) {
      sharing.armed = null;
      sharing.clickError = error;
    }
    $("allowClicks").checked = false;
    $("sharing").dataset.armed = "false";
  }
  function refreshClicks() {
    const block = clickBlock(sharing);
    if (block && (sharing?.armed || checkingClicks)) disarmClicks();
    const armed = !!sharing?.armed;
    $("allowClicks").disabled = !!block || !!checkingClicks || !!checkingControls || switching;
    $("allowClicks").checked = armed;
    const reason = (sharing?.screen ? controlHints : clickHints)[block || sharing?.clickError] ||
      "Choose clicks only, or allow mouse & keyboard for both.";
    const status = checkingClicks ? "Checking Mac access…" : armed ?
      "Clicks on · The agent can click your Mac without further prompts." : "Clicks off · " + reason;
    refreshControls();
    $("clickStatus").hidden = !armed && !!sharing?.controls && !sharing.clickError && !checkingClicks;
    if ($("clickStatus").textContent !== status) $("clickStatus").textContent = status;
    $("sharing").dataset.armed = String(armed || !!sharing?.controls);
  }
  async function toggleClicks(event) {
    const session = sharing;
    if (!session || !event.isTrusted || event.target.disabled) return refreshClicks();
    await setClicks(session,event.target.checked);
    saveInput(session);
  }
  async function setClicks(session,allow) {
    // Choosing clicks only always revokes keyboard and layout, including
    // on one display where the two input modes use different Mac helpers.
    if (allow && session.controls) disarmControls();
    if (!allow) cancelAction(!!session.screen);
    disarmClicks();
    if (!allow || clickBlock(session)) return refreshClicks();
    const check = checkingClicks = new AbortController();
    refreshClicks();
    let status;
    try {
      if (session.cleanup) await session.cleanup;
      if (check !== checkingClicks) return;
      status = session.screen ? await window.voiceLabControlsStatus(check.signal,session.screen) :
        await window.voiceLabClickStatus(check.signal);
    }
    catch { status = "helper_unavailable"; }
    if (check !== checkingClicks) return;
    checkingClicks = null;
    if (status === "ready" && !clickBlock(session)) session.armed = {};
    else session.clickError = Object.hasOwn(clickHints,status) ? status : "helper_unavailable";
    refreshClicks();
  }
  function showBlocked(session,tool,args,error) {
    if (["click","drag","scroll"].includes(tool) && (error === "fresh_screenshot_required" || error === "input_busy") &&
        (session?.controls || session?.armed) && !displayBlock(session) &&
        Number.isInteger(args?.x) && Number.isInteger(args?.y)) {
      window.voiceLabBlocked?.(args.x,args.y,session.screen);
    }
  }
  async function click({id,tool,frame_id,x,y}, batch) {
    if (!Number.isSafeInteger(id)) return;
    const ws = socket, session = sharing;
    const reply = error => {
      if (error) showBlocked(session,tool,{x,y},error);
      if (batch) return error ? {error} : {status:"posted"};
      if (error && !activeBatch && sharing?.held.size) cancelAction();
      if (socket === ws) send({type:"click_result",id,ok:!error,error});
    };
    if (activeBatch && activeBatch !== batch) return reply("input_busy");
    if (tool !== "click" || ![x,y].every(n => Number.isInteger(n) && n >= 0 && n <= 1000)) return reply("invalid_arguments");
    if (sharing?.controls) return action({id,tool,frame_id,args:{x,y,button:"left"}}, "click_result", batch);
    const block = clickBlock(session);
    if (block) { refreshClicks(); return reply(block); }
    if (!session.armed) return reply(session.clickError || "clicks_not_enabled");
    if (switching || postingClick || postingAction || activeTurn == null || turnStartedAt !== turnEpoch) return reply("click_cancelled");
    const still = markerFrames.get(frame_id);
    if (!still || still.turn !== activeTurn || still.session !== session || still.armed !== session.armed ||
        session.latest !== frame_id || performance.now() - still.at > 12000) return reply("fresh_screenshot_required");
    if (frameResized(still)) {
      disarmClicks("display_changed");
      refreshClicks();
      return reply("display_changed");
    }
    session.latest = null; // An attempted click consumes this frame.
    session.keyboardFrame = null;
    if (batch) batch.consumed = still;
    const request = postingClick = new AbortController();
    if (still.automatic || batch) {
      // An automatic capture can predate the end of transcription. Recheck
      // this target locally before allowing a click on possibly changed UI.
      let changed = true;
      try {
        const img = new Image();
        img.src = "data:image/jpeg;base64," + still.jpeg;
        await img.decode();
        changed = !!targetBlock(still,img,x,y);
      } catch {}
      if (request !== postingClick) return reply("click_cancelled");
      if (changed || clickBlock(session) || still.armed !== session.armed || activeTurn !== still.turn ||
          session.latest != null || performance.now() - still.at > 12000) {
        postingClick = null;
        return reply("fresh_screenshot_required");
      }
    }
    let status;
    try {
      status = session.screen ?
        await window.voiceLabAction({op:"click",x,y,button:"left"},request.signal,session.screen) :
        await window.voiceLabClick(x,y,request.signal);
    }
    catch { status = "click_failed"; }
    if (request !== postingClick) return reply("click_cancelled");
    postingClick = null;
    if (status === "posted") return reply();
    const error = Object.hasOwn(clickHints,status) ? status : "click_failed";
    disarmClicks(error);
    refreshClicks();
    return reply(error);
  }
  // Mouse and keyboard grants are scoped to a single live share. A new
  // grant gets a new identity so that earlier captures cannot authorize input.
  const controlHints = {
    ...clickHints,
    controls_update_required:"Window layout, shortcut chords and F-keys need the updated Voice Lab Controls.app. Changing Mac permissions won’t update it.",
    old_launcher:"Update and reopen Open Voice Lab.app to check window and shortcut support.",
    tool_disabled:"Enable an input tool and View Window in Tools first.",
    helper_unavailable:"Open ~/Applications/Open Voice Lab.app to connect Voice Lab Controls.app.",
    accessibility_denied:"In Device Control and Data Access, add ~/Applications/Voice Lab Controls.app and turn it on. Then check Allow mouse & keyboard again.",
    click_cancelled:"Input cancelled.",
    hold_expired:"The held key or button expired. Start the shortcut or drag again.",
    input_busy:"The Mac is busy. Check the screen before trying again.",
    input_failed:"The Mac couldn’t confirm input. Check the screen before trying again.",
    draw_failed:"The Mac couldn’t confirm the drawing."
  };
  function controlsBlock(session) {
    if (!enabled("view_window") || !inputTools.some(enabled)) return "tool_disabled";
    return displayBlock(session) || (typeof window.voiceLabControlsStatus !== "function" ||
      typeof window.voiceLabAction !== "function" ? "helper_unavailable" : "");
  }
  function cancelAction(reset = false) {
    if (activeBatch) {
      activeBatch.abort();
      cancelClick();
    }
    const session = sharing;
    const pending = postingAction;
    postingAction = null;
    pending?.abort();
    if (!session) return;
    session.keyboardFrame = null;
    const held = session.held.size || pending?.mayHold;
    session.held.clear();
    if (!held && !(reset && (session.controls || session.drawing || pending || checkingControls ||
        (session.screen && (session.armed || checkingClicks))))) return;
    // A cancelled down event may already have been posted on the Mac. Send
    // an independent release even if the original request was aborted.
    const op = reset ? "reset" : "release";
    const cleanup = session.cleanup = window.voiceLabAction({op},undefined,session.screen).catch(() => "input_failed");
    cleanup.then(status => {
      if (session.cleanup !== cleanup) return;
      session.cleanup = null;
      if (status !== "released" && sharing === session) {
        if (!reset && session.controls) disarmControls("input_failed");
        refreshClicks();
        notice("The Mac didn’t confirm cleanup. Check held keys, mouse buttons and drawings.", true);
      }
    });
  }
  function disarmControls(error = "") {
    cancelAction(true);
    checkingControls?.abort();
    checkingControls = null;
    if (sharing) {
      sharing.controls = sharing.drawing = null;
      sharing.controlsError = error;
    }
    $("allowControls").checked = false;
    $("clearDrawing").hidden = true;
  }
  function refreshControls() {
    const session = sharing, block = controlsBlock(session);
    if ((block && (session?.controls || checkingControls)) ||
        (session?.drawing && (!enabled("draw") || displayBlock(session)))) disarmControls();
    else if ((activeBatch && (!enabled("action") || activeBatch.commands.some(c => c.op !== "release" && !enabled(c.op)))) ||
             (postingAction && postingAction.tool !== "release" && !enabled(postingAction.tool)) ||
             (session && [...session.held].some(name => !enabled(name.startsWith("key:") ? "hold" : "drag")))) cancelAction();
    const armed = !!session?.controls;
    const legacy = window.voiceLabControlsProtocol?.() === 1;
    const compatibility = legacy ? "controls_update_required" : session?.compatibility;
    $("allowControls").disabled = !!block || !!checkingControls || !!checkingClicks || switching;
    $("allowControls").checked = armed;
    $("windowAccess").hidden = !armed;
    $("allowWindows").disabled = !!checkingControls || (legacy && !session?.controls?.layout);
    $("allowWindows").checked = !!session?.controls?.layout;
    $("clearDrawing").hidden = !session?.drawing;
    const hint = controlHints[block || session?.controlsError || compatibility];
    const status = checkingControls ? "Checking Mac access…" : armed ?
      (session.controls.layout ? "Mouse, keyboard and window layout on · The model can see titles of covered windows on this display." :
      compatibility ? "Basic mouse & keyboard on · " + controlHints[compatibility] :
      "Mouse & keyboard on · The agent can type, use shortcuts, click and drag.") :
      (block && block === clickBlock(session) ? "" : hint || "");
    $("controlsStatus").hidden = !status;
    if ($("controlsStatus").textContent !== status) $("controlsStatus").textContent = status;
  }
  async function toggleControls(event) {
    const session = sharing;
    if (!session || !event.isTrusted || event.target.disabled) return refreshClicks();
    await setControls(session,event.target.checked);
    saveInput(session);
  }
  async function setControls(session,allow,layout = false) {
    if (allow && (session.armed || session.clickError)) disarmClicks();
    if (!allow || controlsBlock(session)) {
      disarmControls();
      refreshClicks();
      return;
    }
    if (activeBatch) cancelAction();
    session.inspection?.abort();
    session.compatibility = "";
    const check = checkingControls = new AbortController();
    refreshClicks();
    let status;
    try {
      if (session.cleanup) await session.cleanup;
      if (check !== checkingControls) return;
      status = await window.voiceLabControlsStatus(check.signal,session.screen,layout);
    } catch { status = "helper_unavailable"; }
    if (check !== checkingControls) return;
    checkingControls = null;
    if (status === "ready" && !controlsBlock(session)) {
      session.controls = {layout};
      session.controlsError = "";
    } else session.controlsError = Object.hasOwn(controlHints,status) ? status : "helper_unavailable";
    refreshClicks();
  }
  async function clearDrawing() {
    const session = sharing;
    if (!session?.drawing || postingAction || activeBatch) return;
    const request = postingAction = new AbortController();
    request.tool = "draw";
    try {
      const status = await window.voiceLabAction({op:"draw",commands:"clear",...session.drawing},request.signal,session.screen);
      if (request !== postingAction) return;
      if (status !== "drawn") throw Error();
      session.drawing = null;
    } catch {
      if (request !== postingAction) return;
      notice(controlHints.draw_failed,true);
    } finally {
      if (request === postingAction) postingAction = null;
      refreshControls();
    }
  }
  const modifiers = ["cmd","ctrl","option","shift","fn"];
  const keyId = key => key === " " ? "space" : key.toLowerCase().replaceAll(" ","");
  const physicalKey = key => typeof key === "string" && (
    /^[ -~]$/.test(key) || /^(backspace|delete|down|up|end|enter|escape|home|left|right|page ?down|page ?up|space|tab|f[1-9]|f1[0-2])$/i.test(key));
  const holdable = key => physicalKey(key) || (typeof key === "string" && modifiers.includes(key.toLowerCase()));
  function validAction(tool, args) {
    if (!args || typeof args !== "object" || Array.isArray(args)) return false;
    const {x,y,button,key,dx,dy,text,commands} = args;
    const point = [x,y].every(n => Number.isInteger(n) && n >= 0 && n <= 1000);
    const mouse = button === undefined || ["left","right","middle"].includes(button);
    const named = typeof key === "string" && key.length > 0 && key.length <= 64;
    const delta = n => Number.isInteger(n) && Math.abs(n) <= 10000;
    switch (tool) {
      case "move": return point;
      case "drag":
        if (args.to_x !== undefined || args.to_y !== undefined) {
          return mouse && point && [args.to_x,args.to_y].every(n => Number.isInteger(n) && n >= 0 && n <= 1000) &&
            (x !== args.to_x || y !== args.to_y);
        }
        return mouse && (point || (x === undefined && y === undefined));
      case "click": return mouse && (point || (x === undefined && y === undefined));
      case "scroll": return (point || (x === undefined && y === undefined)) &&
        delta(dy) && (dx === undefined || delta(dx)) && !!(dy || dx);
      case "list_windows": return Object.keys(args).length === 0;
      case "set_window_frame":
        return Object.keys(args).length === 5 && Number.isInteger(args.window_id) &&
          args.window_id > 0 && args.window_id <= 4294967295 && point &&
          Number.isInteger(args.width) && args.width > 0 && x + args.width <= 1000 &&
          Number.isInteger(args.height) && args.height > 0 && y + args.height <= 1000;
      case "hotkey": return Object.keys(args).length === 2 && physicalKey(key) &&
        Array.isArray(args.modifiers) && args.modifiers.length > 0 &&
        args.modifiers.every(m => modifiers.includes(m)) && new Set(args.modifiers).size === args.modifiers.length;
      case "press": return named;
      case "hold": return holdable(key);
      case "release": return mouse && (key === undefined || (holdable(key) && button === undefined));
      case "text": return typeof text === "string" && text.length > 0;
      case "draw": return typeof commands === "string" && commands.trim().length > 0;
      default: return false;
    }
  }
  function actionBlock(session, tool, frame_id, still, batch, legacy = false) {
    if (tool !== "release" && !enabled(tool)) return "tool_disabled";
    const reason = legacy ? clickBlock(session) : displayBlock(session);
    if (reason) return reason;
    const drawing = tool === "draw";
    if (legacy) {
      if (!session.armed) return session.clickError || "clicks_not_enabled";
    } else {
      if (!drawing && !session.controls) return session.controlsError || "controls_not_enabled";
      if (windowTools.includes(tool) && window.voiceLabControlsProtocol?.() === 1) return "controls_update_required";
      if (windowTools.includes(tool) && !session.controls?.layout) return "window_access_disabled";
      if (typeof window.voiceLabAction !== "function") return "helper_unavailable";
    }
    // Releasing a held key must still work after the frame expires.
    if (tool === "release") return "";
    // Do not send an unmodified key or pointer move after the Mac watchdog
    // released a chord/drag. Leave a margin for delivery to the helper.
    if (!drawing && session.held.size && performance.now() >= session.holdUntil) return "hold_expired";
    if (activeTurn == null || turnStartedAt !== turnEpoch) return "click_cancelled";
    // A click spends this pointer target outside its original sequence.
    // Only a posted click allows follow-up keys, with all share checks intact.
    const reserved = batch && session.latest === null && batch.consumed === still;
    const layout = tool === "set_window_frame" && session.latest === null && session.layoutFrame === frame_id;
    const keyboard = session.latest === null && session.keyboardFrame === frame_id &&
      ["text","hold","press","hotkey"].includes(tool);
    if (!still || (batch && batch.frame !== still) || still.session !== session || still.turn !== activeTurn ||
        (!reserved && !keyboard && !layout && session.latest !== frame_id) || performance.now() - still.at > 12000 ||
        (legacy ? still.armed !== session.armed : !drawing && still.controls !== session.controls)) {
      return "fresh_screenshot_required";
    }
    if (frameResized(still)) return "display_changed";
    return "";
  }
  async function action({id,tool,frame_id,args}, resultType = "action_result", batch) {
    if (!Number.isSafeInteger(id)) return;
    if (tool === "action" && !batch) return runBatch(id,frame_id,args?.commands);
    const ws = socket, session = sharing, turn = activeTurn;
    const reply = (error,status,windowResult) => {
      if (error) showBlocked(session,tool,args,error);
      if (batch) return {error,status};
      if (error && !activeBatch && session === sharing && turn === activeTurn && session?.held.size) cancelAction();
      if (socket === ws) send({type:resultType,id,ok:!error,error,status,window_result:windowResult});
    };
    if (!batch && tool === "hold") return reply("hold_requires_release_in_same_action");
    if (!validAction(tool,args)) return reply("invalid_arguments");
    if (postingClick || postingAction || switching || (activeBatch && activeBatch !== batch)) return reply("input_busy");
    const drawing = tool === "draw", releasing = tool === "release";
    const still = markerFrames.get(frame_id);
    const targeted = tool === "scroll" && args.x !== undefined;
    const completeDrag = tool === "drag" && args.to_x !== undefined;
    const blocked = () => actionBlock(session, tool, frame_id, still, batch) ||
      ((targeted || completeDrag) && !enabled("move") ? "tool_disabled" :
       (targeted || completeDrag) && [...session.held].some(k => k.startsWith("button:")) ? "input_busy" : "");
    let reason = blocked();
    if (reason) { refreshClicks(); return reply(reason); }
    const request = postingAction = new AbortController();
    request.tool = tool;
    request.mayHold = tool === "hold" || tool === "drag";
    let status;
    try {
      if (session.cleanup) await session.cleanup;
      if (request !== postingAction) return reply("click_cancelled");
      if ((tool === "click" || tool === "drag" || targeted) && args.x !== undefined) {
        // Decode the reference once per sequence. Sample the current shared
        // video again at each target, even for back-to-back clicks.
        let img = batch?.reference;
        if (!img) {
          img = new Image();
          img.src = "data:image/jpeg;base64," + still.jpeg;
          await img.decode();
          if (batch) batch.reference = img;
        }
        if (targetBlock(still,img,args.x,args.y)) reason = "fresh_screenshot_required";
      }
      if (request !== postingAction) return reply("click_cancelled");
      reason ||= blocked();
      if (reason) {
        postingAction = null;
        return reply(reason);
      }
      // The tool name is authoritative. Arguments must never change the op
      // (in particular, drawing does not require an input grant).
      const payload = {...args,op:tool};
      if (targeted) {
        // The signed Mac helper wheels at the cursor. Give the target a
        // frame to receive the move, then recheck the share before wheeling.
        // A move immediately before a wheel step may already have positioned
        // the pointer. Reuse only that acknowledgement in this same batch.
        const last = batch?.lastMove;
        status = last && last.x === args.x && last.y === args.y && performance.now() - last.at < 50
          ? last.status
          : await window.voiceLabAction({op:"move",x:args.x,y:args.y},request.signal,session.screen);
        if (request !== postingAction) return reply("click_cancelled");
        if (status === "posted") {
          await waitStep(20,request.signal);
          if (request !== postingAction) return reply("click_cancelled");
          reason = blocked();
          if (reason) {
            postingAction = null;
            return reply(reason);
          }
          delete payload.x;
          delete payload.y;
        }
      }
      if (tool === "click") {
        if (batch) batch.consumed = still;
        session.latest = null;
        session.keyboardFrame = null;
      }
      if (drawing) {
        Object.assign(payload,still.picture);
        // Preserve Clear even if a helper posts a drawing but its reply is lost.
        session.drawing = still.picture;
      }
      if (!drawing && !releasing) session.holdUntil = performance.now() + 4500;
      if (completeDrag) {
        const {x,y,to_x,to_y,button = "left"} = args;
        const post = op => window.voiceLabAction(op,request.signal,session.screen);
        status = await post({op:"drag",x,y,button});
        if (status === "posted" && request === postingAction) {
          try {
            // The original frame and grant must still be valid, even if the
            // user interrupted or disabled Move during the mouse-down.
            status = blocked() || await post({op:"move",x:to_x,y:to_y});
          } finally {
            // cancelAction owns emergency release if this request was aborted.
            if (request === postingAction && await post({op:"release",button}) !== "released") {
              status = "input_failed";
            }
          }
        }
      } else if (!targeted || status === "posted") {
        status = await window.voiceLabAction(payload,request.signal,session.screen);
      }
    } catch { status = drawing ? "draw_failed" : "input_failed"; }
    if (request !== postingAction) return reply("click_cancelled");
    postingAction = null;
    if (windowTools.includes(tool)) {
      if (blocked()) return reply("click_cancelled");
      if (status && typeof status === "object" && typeof status.ok === "boolean") {
        if (tool === "set_window_frame") {
          // Never allow a click or key press on the old geometry.
          session.layoutFrame = status.ok ? frame_id : null;
          session.latest = session.keyboardFrame = null;
        }
        return status.ok ? reply(undefined,"window",status) : reply(status.error || "window_unavailable","window",status);
      }
      if (status === "invalid_arguments") return reply("old_launcher");
      if (status === "helper_unavailable" || status === "input_failed") {
        return reply(tool === "set_window_frame" ? "action_unconfirmed_do_not_retry" : "helper_unavailable");
      }
      return reply(Object.hasOwn(controlHints,status) ? status : "window_unavailable");
    }
    if (status !== (drawing ? "drawn" : releasing ? "released" : "posted")) {
      const error = Object.hasOwn(controlHints,status) || status === "invalid_arguments" ?
        status : drawing ? "draw_failed" : "input_failed";
      if (!drawing && !["invalid_arguments","input_busy","controls_update_required","old_launcher"].includes(error)) disarmControls(error);
      if (error === "controls_update_required" || error === "old_launcher") session.compatibility = error;
      refreshClicks();
      return reply(error);
    }
    if (tool === "click" && session.latest === null) session.keyboardFrame = frame_id;
    if (drawing) {
      session.drawing = args.commands.trim() === "clear" ? null : still.picture;
      refreshControls();
    } else if (tool === "hold") session.held.add("key:" + keyId(args.key));
    else if (tool === "drag" && !completeDrag) session.held.add("button:" + (args.button || "left"));
    else if (releasing) {
      if (args.key) session.held.delete("key:" + keyId(args.key));
      else if (args.button) session.held.delete("button:" + args.button);
      else session.held.clear();
    }
    return reply(undefined,status);
  }
  function delayStep(op,args,now = Date.now()) {
    if (op === "sleep") return args.ms === undefined ? 250 : args.ms;
    if (args.ms !== undefined) return Object.keys(args).length === 1 ? args.ms : NaN;
    return Number.isSafeInteger(args.timestamp) && args.timestamp >= 0 ?
      Math.max(0,args.timestamp - now) : NaN;
  }
  function waitStep(ms,signal) {
    return new Promise(resolve => {
      const done = () => {
        clearTimeout(timer);
        signal.removeEventListener("abort",done);
        resolve(signal.aborted ? {error:"click_cancelled"} : {status:"waited"});
      };
      const timer = setTimeout(done,ms);
      signal.addEventListener("abort",done,{once:true});
    });
  }
  async function runBatch(id,frame_id,commands) {
    const ws = socket, session = sharing, turn = activeTurn, steps = [];
    const reply = (error,failed_step) => {
      if (error && !activeBatch && session === sharing && activeTurn === turn && session?.held.size) cancelAction();
      if (ws === socket) send({type:"action_result",id,ok:!error,error,failed_step,
        status:error ? "failed" : "completed",steps});
    };
    if (activeBatch || postingAction || postingClick || switching) return reply("input_busy");
    if (!enabled("action")) return reply("tool_disabled");
    if (!Array.isArray(commands) || !commands.length || commands.length > 16) return reply("invalid_arguments");
    if (turn == null || turnStartedAt !== turnEpoch) return reply("click_cancelled");
    // Validate the complete list before posting any input. Every step then
    // reuses the single-tool checks, including the comparison at click time.
    const plan = [], now = Date.now(), keys = new Map();
    const buttons = new Set([...(session?.held || [])].filter(k => k.startsWith("button:")));
    let delay = 0, legacyClick = false;
    for (const [i,command] of commands.entries()) {
      if (!command || typeof command !== "object" || Array.isArray(command)) return reply("invalid_arguments",i+1);
      const {op,label,...args} = command;
      const timer = op === "sleep" || op === "wait";
      if (windowTools.includes(op)) return reply("invalid_arguments",i+1);
      if (!timer && !validAction(op,args)) return reply("invalid_arguments",i+1);
      if (op !== "release" && !enabled(op)) return reply("tool_disabled",i+1);
      // Reject a known-incompatible suffix before posting the first step.
      if (session?.controls && window.voiceLabNeedsUpdate?.(command)) return reply("controls_update_required",i+1);
      if ((op === "press" || op === "hold") && keys.size && !enabled("hotkey")) return reply("tool_disabled",i+1);
      if (op === "hotkey" && (keys.size || buttons.size)) return reply("invalid_arguments",i+1);
      if (op === "hold") {
        const key = keyId(args.key);
        if (keys.has(key)) return reply("invalid_arguments",i+1);
        keys.set(key,i+1);
      }
      if (op === "release" && !args.button) {
        if (args.key) keys.delete(keyId(args.key));
        else keys.clear();
      }
      if (op === "drag" && args.to_x === undefined) buttons.add("button:" + (args.button || "left"));
      if (op === "release" && !args.key) {
        if (args.button) buttons.delete("button:" + args.button);
        else buttons.clear();
      }
      if ((op === "scroll" && args.x !== undefined) || (op === "drag" && args.to_x !== undefined)) {
        if (!enabled("move")) return reply("tool_disabled",i+1);
        if (buttons.size) return reply("input_busy",i+1);
      }
      const legacy = op === "click" && !session?.controls && args.x !== undefined &&
        (args.button === undefined || args.button === "left");
      if (timer) {
        const ms = delayStep(op,args,now + delay);
        if (!Number.isSafeInteger(ms) || ms < 0 || delay + ms > 10000) return reply("invalid_arguments",i+1);
        delay += ms;
      } else {
        if (legacy && legacyClick) return reply("fresh_screenshot_required",i+1);
        const reason = actionBlock(session,op,frame_id,markerFrames.get(frame_id),null,legacy);
        if (reason) {
          showBlocked(session,op,args,reason);
          return reply(reason,i+1);
        }
        legacyClick ||= legacy;
      }
      plan.push({op,args,timer,legacy});
    }
    if (keys.size) return reply("hold_requires_release_in_same_action",keys.values().next().value);
    const batch = activeBatch = new AbortController();
    batch.commands = plan;
    batch.frame = markerFrames.get(frame_id);
    let error;
    try {
      for (const {op,args,timer,legacy} of plan) {
        const start = performance.now();
        let result;
        if (batch.signal.aborted || session !== sharing || turn !== activeTurn ||
            turnStartedAt !== turnEpoch || !connected()) result = {error:"click_cancelled"};
        else if (!enabled("action") || (op !== "release" && !enabled(op))) result = {error:"tool_disabled"};
        else if (timer) {
          // Recompute absolute deadlines after earlier steps have run.
          const ms = delayStep(op,args);
          result = ms > 10000 ? {error:"invalid_arguments"} : await waitStep(ms,batch.signal);
        } else if (legacy) {
          result = await click({id,tool:op,frame_id,x:args.x,y:args.y},batch);
        } else {
          result = await action({id,tool:op,frame_id,args},"action_result",batch);
        }
        error = result.error;
        const end = performance.now();
        batch.lastMove = op === "move" && !error && result.status === "posted"
          ? {x:args.x,y:args.y,status:result.status,at:end} : null;
        if (op === "click" && result.status === "posted" && !error) {
          const timing = operations.get(id);
          if (timing) timing.firstClick ??= end;
        }
        steps.push({op,status:error ? "failed" : result.status,error,ms:Math.round((end-start)*100)/100});
        if (error) break;
      }
    } catch {
      error = batch.signal.aborted ? "click_cancelled" : "input_failed";
      steps.push({op:plan[steps.length].op,status:"failed",error,ms:0});
    } finally {
      activeBatch = null;
    }
    if (error && session) session.keyboardFrame = null;
    reply(error,error ? steps.length : undefined);
  }
  function trimMarkerFrames() {
    const current = activeTurn ?? ((latestTurn ?? 0) + 1);
    const oldest = current - historyLimit();
    for (const [id,still] of markerFrames) {
      if (still.turn < oldest || still.turn > current || markerFrames.size > 8 ||
          (still.session && !live(still.session))) markerFrames.delete(id);
    }
  }
  function rememberFrame(still) {
    markerFrames.set(still.id,{...still,turn:activeTurn,traced:false});
    trimMarkerFrames();
  }
  function captureShared(session) {
    if (!live(session) || !enabled("view_window")) return;
    const {video} = session;
    const width = video.videoWidth, height = video.videoHeight;
    try {
      const at = performance.now();
      const picture = {};
      const jpeg = encode(video,width,height,picture);
      if (live(session)) return {jpeg,picture,session,width,height,at,armed:session.armed,controls:session.controls,
        capture_ms:performance.now()-at,screenWidth:window.screen.width,screenHeight:window.screen.height};
    } catch { notice("Couldn’t read the shared view. Try sharing it again.", true); }
  }
  function turnCapture(turn) {
    const session = sharing;
    if (!session?.eachTurn || !session.active || image) return;
    const still = captureShared(session);
    if (!still) return;
    const tag = ++captureTag;
    // Keep an active capture and up to six queued turns plus one typed frame.
    // The echoed tag and turn must both match before a frame can authorize input.
    if (session.pending.size >= 8) session.pending.delete(session.pending.keys().next().value);
    session.pending.set(tag,{...still,turn,epoch:turnEpoch,automatic:true});
    return {tag,image:still.jpeg,capture_ms:still.capture_ms};
  }
  function requestedFrame(id, tool = "view_window") {
    if (!Number.isSafeInteger(id)) return;
    clearPoint();
    markerFrames.delete(id);
    const session = sharing;
    if (session) session.keyboardFrame = null;
    const captured = activeTurn != null && enabled(tool) && captureShared(session);
    if (captured) {
      captured.id = session.latest = id;
      const op = operations.get(id);
      if (op) op.capture = captured.capture_ms;
    }
    if (send({type:"frame",id,image:captured?.jpeg || ""}) && captured) rememberFrame(captured);
  }
  async function waitForScreen(session,input,budget,permitted,verifiedLayout) {
    const deadline = input.at + Math.min(2000,budget);
    if (performance.now() >= deadline) return "budget";
    // Sample tiny thumbnails locally. A click can be posted before a page
    // paints, or while a menu is still sliding. Only the final JPEG is sent.
    const before = markerFrames.get(input.frame);
    const canvas = document.createElement("canvas");
    canvas.width = 96;
    canvas.height = 54;
    const ctx = canvas.getContext("2d",{willReadFrequently:true});
    const pixels = source => {
      ctx.drawImage(source,0,0,96,54);
      return ctx.getImageData(0,0,96,54).data;
    };
    const changed = (a,b,min) => {
      let different = 0;
      for (let i=0;i<a.length;i+=4) {
        const delta = Math.abs(a[i]-b[i])+Math.abs(a[i+1]-b[i+1])+Math.abs(a[i+2]-b[i+2]);
        if (delta > 85 && ++different >= min) return true;
      }
      return false;
    };
    const original = new Image();
    if (before) {
      original.src = "data:image/jpeg;base64," + before.jpeg;
      await original.decode();
    }
    if (!permitted()) return;
    const reference = before ? pixels(original) : null;
    // A covered window can move without changing any pixels. Only when
    // native bounds have already been verified can a new capture plus a
    // quiet sample suffice. A callback is evidence of presentation, never
    // evidence that an input worked. Navigation still needs visible change.
    const video = session.video;
    let fresh = false, callback;
    const presented = (now,meta) => {
      callback = undefined;
      if (!permitted() || now >= deadline) return;
      const at = meta.captureTime ?? meta.presentationTime;
      if (at >= input.at) fresh = true;
      else callback = video.requestVideoFrameCallback(presented);
    };
    if (verifiedLayout && before && typeof video.requestVideoFrameCallback === "function" &&
        typeof video.cancelVideoFrameCallback === "function") {
      callback = video.requestVideoFrameCallback(presented);
    }
    try {
      let prior, priorFresh = false, steady = 0;
      for (let i=0;i<42 && performance.now()<deadline;i++) {
        await new Promise(resolve => setTimeout(resolve,Math.min(50,deadline-performance.now())));
        if (!permitted()) return;
        const frame = pixels(video);
        const still = prior && !changed(prior,frame,4);
        if (priorFresh && still) return "window_frame";
        if (still && (!reference || changed(reference,frame,16))) {
          if (++steady >= 3) return "stable_change";
        } else steady = 0;
        prior = frame;
        priorFresh = fresh;
      }
      return "budget";
    } finally {
      if (callback !== undefined) video.cancelVideoFrameCallback(callback);
    }
  }
  async function actionFrame({id,explicit,stale,delay_ms,window_verified}) {
    if (!Number.isSafeInteger(id)) return;
    const session = sharing, turn = activeTurn, epoch = turnEpoch, ws = socket;
    const input = session?.lastInput?.id === id ? session.lastInput : null;
    const permitted = () => live(session) && turn != null && turn === activeTurn && turnEpoch === epoch &&
      enabled("view_window") && (explicit || ((input || stale) && session.eachTurn && controls.get("observe_actions")?.input.checked)) &&
      (!input || (session.lastInput === input && input.turn === turn &&
        input.armed === session.armed && input.controls === session.controls));
    const fail = () => { if (ws === socket) send({type:"frame",id,image:""}); };
    if (!permitted()) return fail();
    const verifiedLayout = window_verified === true && !stale && !explicit && input?.controls?.layout &&
      Number.isSafeInteger(input.frame) && session.latest === null && session.layoutFrame === input.frame;
    const started = performance.now();
    let settle_reason = "immediate";
    try {
      if (input) settle_reason = await waitForScreen(session,input,delay_ms,permitted,verifiedLayout);
    } catch { return fail(); }
    if (!permitted() || socket !== ws) return fail();
    const settle_ms = performance.now() - started;
    const captured = captureShared(session);
    if (!captured) return fail();
    session.latest = id;
    session.keyboardFrame = null;
    rememberFrame({...captured,id,automatic:true,postAction:true});
    send({type:"frame",id,image:captured.jpeg,capture_ms:captured.capture_ms,settle_ms,settle_reason});
  }
  // Compare the target patch locally, without sending another screenshot.
  // A mismatch can veto input. A match never authorizes it.
  function frameResized(still) {
    const {video,screen} = still.session;
    return video.videoWidth !== still.width || video.videoHeight !== still.height ||
      (!screen && (still.screenWidth !== window.screen.width || still.screenHeight !== window.screen.height));
  }
  function targetBlock(still, img, x, y) {
    if (!still.session) return "image_only";
    if (!live(still.session)) return "share_ended";
    const {video} = still.session;
    const block = displayBlock(still.session);
    if (block) return block;
    if (frameResized(still)) return "display_changed";
    const w = img.naturalWidth, h = img.naturalHeight;
    const cx = Math.min(w-1,Math.floor(w*x/1000)), cy = Math.min(h-1,Math.floor(h*y/1000));
    const radius = Math.max(8, Math.min(48, Math.round(22*w/still.screenWidth)));
    const left = Math.max(0,cx-radius), top = Math.max(0,cy-radius);
    const canvas = document.createElement("canvas");
    canvas.width = Math.min(w,cx+radius+1)-left;
    canvas.height = Math.min(h,cy+radius+1)-top;
    const ctx = canvas.getContext("2d",{willReadFrequently:true});
    const pixels = source => {
      ctx.drawImage(source,-left,-top,w,h);
      return ctx.getImageData(0,0,canvas.width,canvas.height).data;
    };
    const before = pixels(img), current = pixels(video);
    // Allow JPEG noise. Check the middle separately so a small icon that
    // has moved cannot hide in a larger patch of unchanged background.
    let total = 0, center = 0, changed = 0;
    for (let py=0, i=0; py<canvas.height; py++) {
      for (let px=0; px<canvas.width; px++, i+=4) {
        const diff = (Math.abs(current[i]-before[i]) + Math.abs(current[i+1]-before[i+1]) +
          Math.abs(current[i+2]-before[i+2])) / 3;
        total += diff;
        if (Math.abs(px+left-cx) <= radius/2 && Math.abs(py+top-cy) <= radius/2) {
          center++;
          if (diff > 40) changed++;
        }
      }
    }
    return total > 13*canvas.width*canvas.height || changed > .08*center ? "target_changed" : "";
  }
  const markerReasons = {
    image_only:"Attached image",
    share_ended:"Share ended",
    monitor_required:"A tab or window is shared",
    multiple_displays:"The display could not be identified",
    display_changed:"Display changed",
    target_changed:"The area has changed since capture",
    comparison_failed:"Couldn’t check the current view",
    helper_unavailable:"Mac helper unavailable",
    helper_timeout:"Mac helper timed out",
    helper_unconfirmed:"Mac helper did not confirm the request"
  };
  async function showClick({id,frame_id,x,y,tool = "show_click"}) {
    clearPoint();
    const done = pendingMarker = (ok, reason) => {
      if (pendingMarker !== done) return;
      pendingMarker = null;
      if (reason) notice("No desktop marker. " + markerReasons[reason],true);
      if (Number.isSafeInteger(id)) send({type:"marker_result",id,ok,surface:ok ? "desktop" : undefined,reason});
    };
    trimMarkerFrames();
    const still = markerFrames.get(frame_id);
    if (!still || activeTurn == null || tool !== "show_click" || !enabled(tool) ||
        ![x,y].every(n => Number.isInteger(n) && n >= 0 && n <= 1000)) return done(false,"comparison_failed");
    // Check the reference pixels in memory. Never present a marked screenshot as a pointer.
    let reason;
    try {
      const img = new Image();
      img.src = "data:image/jpeg;base64," + still.jpeg;
      await img.decode();
      if (pendingMarker !== done) return;
      if (!enabled(tool) || markerFrames.get(frame_id) !== still) return done(false,"share_ended");
      reason = targetBlock(still,img,x,y);
    } catch { reason = "comparison_failed"; }
    if (reason) return done(false,reason);
    if (typeof window.voiceLabPointer !== "function") return done(false,"helper_unavailable");
    try {
      const ack = await window.voiceLabPointer(x,y,still.session.screen);
      if (pendingMarker !== done) return;
      if (!enabled(tool) || !live(still.session)) return clearPoint();
      if (ack !== "sent") return done(false,Object.hasOwn(markerReasons,ack) ? ack : "helper_unconfirmed");
      done(true);
    } catch { done(false,"helper_unavailable"); }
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
    if (!file || image || !connected() || switching || sharing || capturing) return;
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
    $("imageLabel").textContent = "Attached to the next question. Screenshot history applies.";
    refresh();
  }
  function stop() {
    turnEpoch++;
    turnBusy = false;
    stopShare();
    send({type:"stop"});
    allowAudio = false;
    silence();
    mute();
    discard(false);
    pendingSample = sampleEcho = null;
    answer = null;
    resetInbox();
    state = "";
    refresh();
  }
  async function submit(type, field) {
    const text = field.value;
    if (!text.trim() || !connected() || switching) return;
    const epoch = ++turnEpoch;
    cancelClick();
    cancelAction();
    clearPoint();
    try { await unlockAudio(); } catch { notice("Playback unavailable. Check your browser’s audio settings.", true); }
    if (epoch !== turnEpoch || !connected() || switching || (type === "text" && image && queued !== true)) return;
    allowAudio = true;
    answer = null;
    notice();
    if (timer) flush();
    if (type === "text") typedAt = performance.now();
    const capture = type === "text" ? turnCapture() : undefined;
    if (!send({type, text, capture})) return;
    turnBusy = true;
    pendingSample = type === "sample" ? {text, voice: $("voice").value} : null;
    if (type === "text") field.value = "";
    refresh();
  }
  function receive(msg) {
    const text = typeof msg.text === "string" ? msg.text : "";
    switch (msg.type) {
      case "ready":
        resetInbox();
        micTimes.length = micSamples = 0;
        typedAt = null;
        localStart.clear();
        operations.clear();
        window.labTiming?.clear();
        ready = true;
        effective = msg.tuning || {};
        tools = msg.tools === true;
        captureSupported = msg.each_turn === true;
        $("connection").textContent = "Connected";
        $("connection").classList.add("ready");
        asr = msg.asr;
        tts = msg.tts;
        customQwen = msg.custom_qwen === true;
        nativeQwen = msg.qwen_engine === "qwen4-h200-v3";
        switching = turnBusy = false;
        $("modelChoice").hidden = $("modelHint").hidden = !Array.isArray(msg.models);
        $("chatModel").replaceChildren(...(msg.models || []).map(id =>
          new Option(onPrime(id) ? (customQwen ? "H200" + (nativeQwen ? " v3" : "") + " · Qwen4-35B-A3B-FP8" : "Prime GPU · " + id.slice(5)) : "OpenAI · " + id, id)));
        voices(msg.voices);
        const resumeModel = tune(msg);
        displayModel(msg.model || "");
        if (resumeModel && resumeModel !== chatModel && msg.models?.includes(resumeModel)) {
          $("chatModel").value = resumeModel;
          selectModel();
        }
        break;
      case "model":
        switching = false;
        if (msg.error) {
          notice(msg.error,true);
          refresh();
          break;
        }
        turnEpoch++;
        silence();
        clearPoint();
        markerFrames.clear();
        stopShare(true);
        discard(false);
        resetInbox();
        resetTimings();
        $("waiting").textContent = "Waiting for a turn";
        notice();
        displayModel(msg.model);
        record(msg);
        entry("note","New conversation",chatModel + " · No earlier messages or images carried over. Sharing is off.");
        break;
      case "settings":
        effective = msg.tuning || {};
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
        if (state === "Transcribing") hearing = true;
        refresh();
        break;
      case "partial":
        if (waiting.has(msg.turn)) waiting.get(msg.turn).text = text;
        else partial = text;
        renderInbox();
        break;
      case "queued":
        if (Number.isSafeInteger(msg.turn) && msg.turn !== activeTurn) {
          waiting.set(msg.turn,{...waiting.get(msg.turn),text,queued:true});
          renderInbox();
          refresh();
        }
        break;
      case "superseded":
        if (activeTurn !== msg.turn) break;
        cancelClick();
        cancelAction();
        clearPoint();
        silence();
        voiceMuted = true;
        record(msg);
        for (const {id,result} of msg.receipts || []) {
          const row = receipts.get(id);
          if (!row || row.complete || row.turn !== msg.turn) continue;
          activity({thumbnails:[]},"tool_result",{tool:row.call.name,id,status:result.error || "ok",result});
        }
        finishTrace();
        turnBusy = false;
        entry("note","Interrupted","Turn " + msg.turn + " stopped for your next instruction.");
        refresh();
        break;
      case "silence":
        // Onset mutes only the voice. A confirmed transcript can supersede tools.
        voiceMuted = true;
        silence();
        break;
      case "turn_capture":
        if (Number.isSafeInteger(msg.turn)) {
          send({type:"turn_frame",turn:msg.turn,capture:turnCapture(msg.turn)});
        }
        break;
      case "trace": trace(msg); break;
      case "transcript": {
        cancelClick();
        cancelAction();
        voiceMuted = false;
        turnStartedAt = turnEpoch;
        turnBusy = true;
        activeTurn = Number.isSafeInteger(msg.turn) ? msg.turn : (latestTurn ?? 0) + 1;
        const incoming = waiting.get(activeTurn);
        waiting.delete(activeTurn);
        renderInbox();
        refresh();
        trimMarkerFrames();
        record({type:"transcript",turn:activeTurn,source:msg.source,text});
        record(traceContext());
        calledThisTurn = false;
        answer = null;
        resetTimings();
        metrics(incoming?.metrics);
        sampleEcho = pendingSample?.text === text ? text : null;
        if (sampleEcho) {
          entry("sample", "Voice sample · " + pendingSample.voice, text);
          turnPhotoHost = null;
        } else turnPhotoHost = entry("user","You",text).parentElement;
        pendingSample = null;
        break;
      }
      case "delta": {
        if (sampleEcho === text) { sampleEcho = null; break; }
        if (!answer) answer = entry("assistant", "Realtime", "");
        appendDelta(text);
        break;
      }
      case "answer_done":
        if (msg.turn != null && msg.turn !== activeTurn) break;
        cancelClick();
        cancelAction();
        turnBusy = false;
        finishTrace();
        answer = sampleEcho = null;
        refresh();
        break;
      case "metrics": metrics(msg.values,msg.turn); break;
      case "timing": timing(msg); break;
      case "error": case "note":
        if (msg.type === "error") {
          if (msg.turn == null || msg.turn === activeTurn) cancelAction();
          if (activeTurn == null) turnBusy = false;
          refresh();
          const safe = text.replace(/(?:Bearer\s+|sk-)[^\s"']+|[a-f0-9]{64}/gi,"[redacted]");
          record({type:"error",turn:msg.turn ?? activeTurn,text:safe});
          if (queued === "sending") discard();
        }
        entry(msg.type, msg.type === "error" ? "Error" : "Session", text);
        break;
      case "clear":
        finishActions();
        cancelClick();
        cancelAction();
        resetInbox();
        turnBusy = false;
        if (activeTurn != null) {
          record({type:"interrupted",turn:activeTurn,text:answer?.textContent ?? ""});
          for (const [id,still] of markerFrames) if (still.turn === activeTurn) markerFrames.delete(id);
          activeTurn = null;
        }
        clearPoint(); silence(true); answer = null; refresh(); break;
      case "view_window": browserStart(msg); requestedFrame(msg.id,msg.tool); break;
      case "action_frame": actionFrame(msg); break;
      case "show_click": browserStart(msg); showClick(msg); break;
      case "click": browserStart(msg); click(msg); break;
      case "action": browserStart(msg); action(msg); break;
      case "image":
        if (msg.active === false && queued === true) {
          clearPoint();
          if (activeTurn != null) rememberFrame({id:activeTurn,jpeg:image});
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
      $("connection").textContent = "Open Voice Lab";
      notice(localSpeech ? "Choose Reopen Voice Lab MLX from the chip menu on your Mac." :
        "Choose Reopen Voice Lab from the waveform menu on your Mac, or open ~/Applications/Open Voice Lab.app. This tab has no private connection.", true);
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
      switching = false;
      $("connection").textContent = "Disconnected";
      $("connection").classList.remove("ready");
      $("reconnect").hidden = false;
      stop();
      notice(localSpeech ? "Open Voice Lab MLX again from the chip menu on your Mac." :
        "Check your private server and SSH tunnel, then reconnect.");
    };
  }
  document.addEventListener("DOMContentLoaded", () => {
    voices(defaults);
    $("mic").onclick = () => stream ? mute() : startMic();
    $("chatModel").onchange = selectModel;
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
      try { saveForReload(); }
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
    $("rememberInput").onchange = event => {
      if (event.isTrusted) saveInput(sharing);
    };
    $("forgetInput").onclick = () => {
      try { localStorage.setItem(storageKey("input"), "never"); } catch {}
      refresh();
    };
    window.addEventListener("storage", event => {
      if (event.key === storageKey("input")) refresh();
    });
    $("allowClicks").onchange = toggleClicks;
    $("allowControls").onchange = toggleControls;
    $("allowWindows").onchange = async event => {
      const session = sharing;
      if (!event.isTrusted || !session?.controls || controlsBlock(session)) return refreshControls();
      const layout = event.target.checked;
      cancelAction();
      cancelClick();
      session.controls = null;
      await setControls(session,true,layout);
      saveInput(session);
    };
    $("clearDrawing").onclick = clearDrawing;
    window.screen?.addEventListener?.("change",refreshClicks);
    $("stopShare").onclick = () => stopShare();
    $("clearTrace").onclick = () => clearTrace();
    $("traceMode").onclick = () => {
      const chat = $("chat");
      const bottom = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 65;
      const expanded = chat.classList.toggle("expanded");
      $("traceMode").setAttribute("aria-pressed",String(expanded));
      if (bottom) chat.scrollTop = chat.scrollHeight;
    };
    $("rawTrace").onclick = () => {
      if (!historyRows.length) $("traceJSON").textContent = "[]";
      updateTraceStatus();
      $("traceDialog").showModal();
      latestTrace();
    };
    $("traceCalls").onchange = () => {
      const menu = $("traceCalls");
      const target = menu.selectedOptions[0]?.traceNode;
      if (target) {
        const area = $("traceJSON");
        area.scrollTop += target.getBoundingClientRect().top - area.getBoundingClientRect().top - 12;
      }
      menu.selectedIndex = 0;
    };
    $("traceLatest").onclick = latestTrace;
    $("closeTrace").onclick = () => $("traceDialog").close();
    $("closePreview").onclick = closeInspect;
    $("inspectView").oncancel = closeInspect;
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
    document.addEventListener("keydown", e => {
      if (e.key !== "Escape") return;
      // Keep the emergency stop available over the inspector during real control.
      if (sharing?.armed || sharing?.controls || (!$("inspectView").open && !$("traceDialog").open)) stop();
    });
    document.ondragover = e => { e.preventDefault(); if (!image && !sharing && !capturing) $("surface").classList.add("drop"); };
    document.ondragleave = () => $("surface").classList.remove("drop");
    document.ondrop = e => {
      e.preventDefault();
      $("surface").classList.remove("drop");
      upload(e.dataTransfer.files[0]);
    };
    window.addEventListener("pagehide", () => {
      try { if (initial) saveForReload(); } catch { /* Storage disabled. */ }
      stop();
      socket?.close();
      audio?.close();
    });
    launch.then(key => { token = key; connect(); });
  });
})();
