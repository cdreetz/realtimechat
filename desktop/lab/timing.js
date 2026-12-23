"use strict";
(() => {
  // The gateway emits monotonic offsets. A browser duration is nested inside
  // the corresponding server interval, never added to it or used as a timestamp.
  const turns = new Map();
  const $ = id => document.getElementById(id);
  const fmt = ms => String(Math.round(ms * 10) / 10);
  const time = ms => fmt(ms) + " ms";
  const sources = {speech:"Speech", typed:"Typed", sample:"Sample"};
  const labels = {
    speech_end:"Last voiced frame (est.)", endpoint:"End detected", asr_commit:"Audio committed",
    asr_final:"Final transcript",
    queued:"Waiting for previous turn", submitted:"Turn submitted", model_request:"Model request",
    screen_request:"Screenshot requested", screen_attached:"Screenshot attached", action_screen:"Screen after action",
    first_event:"First stream event", first_delta:"First token", first_visible:"First text or tool token", tool_ready:"Full call",
    model_complete:"Model response complete", tool_dispatch:"Tool dispatch", tool_result:"Result",
    sentence_ready:"Sentence ready for speech", voice_interrupted:"Voice reply muted",
    first_audio:"First audio", audio_complete:"Audio complete", interrupted:"Interrupted",
    done:"Turn complete", error:"Error"
  };
  const clock = "The Mac measures speech to click from the estimated last voiced mic sample to the helper’s reply. For typing, it starts at Send. The server timeline below starts at its estimated last voiced frame or when it receives the typed request, excluding upstream transport.";
  const steps = "Elapsed and gap use the server clock. Gap starts at the previous step on the main path. Audio runs in parallel. The highlighted gap is the longest through the first click acknowledgement, or through the latest step if there is no click.";
  const bridge = "Browser time is part of the tool round trip. The rest includes transport and queueing. A click acknowledgement means the Mac reported posting input. The exact instant and any visible change are unknown.";
  let panel, picker, log, current, dirty, scheduled, redraw, menuDirty, copyTimer;
  const selected = () => turns.get(Number(picker?.value) || current);

  function label(e) {
    let name = labels[e.event] || e.event.replaceAll("_"," ");
    if (e.event === "interrupted" && e.by_turn) name += " by turn " + e.by_turn;
    if (e.event === "action_screen" && e.stale) name = "New screen after blocked input";
    if (e.event === "action_screen") {
      const reason = {window_frame:"new frame after verified move",stable_change:"screen changed",
        budget:"wait limit",immediate:"immediate"}[e.settle_reason];
      if (Number.isFinite(e.settle_ms)) name += " · wait " + time(e.settle_ms) + (reason ? " (" + reason + ")" : "");
      if (Number.isFinite(e.capture_ms)) name += " · capture " + time(e.capture_ms);
    }
    if (e.event === "screen_attached") {
      if (e.status !== "ok") return "Screenshot unavailable";
      if (Number.isFinite(e.capture_ms)) name += " · capture " + time(e.capture_ms);
      if (e.source === "speech") name += " · wait " + time(e.wait_ms);
    }
    if (e.event === "endpoint") name += e.reason === "limit" ? " · duration limit" :
      Number.isFinite(e.quiet_ms) ? " · " + time(e.quiet_ms) + " quiet" : "";
    if (e.event === "sentence_ready" && Number.isSafeInteger(e.sentence)) {
      const kind = e.reason === "length" ? "Length limit" : e.reason === "tail" ? "End of reply" : "Sentence end";
      name = "Voice chunk " + e.sentence + " ready · " + kind;
    }
    if (e.event === "submitted" && e.queue_ms > 0) name += " · waited " + time(e.queue_ms);
    if (["first_delta","first_visible"].includes(e.event) && e.kind) name += " · " + e.kind;
    if (e.event === "model_complete" && Number.isInteger(e.calls)) name += e.calls === 0 ? (e.round > 1 ? " · No further calls" : " · No tool calls") : " · " + e.calls + (e.calls === 1 ? " call" : " calls");
    if (e.event === "tool_result" && e.tool === "action" && Array.isArray(e.steps)) {
      name = "Action · " + e.completed + " completed";
      if (e.failed_step) name += " · failed at step " + e.failed_step;
    } else if (e.event === "tool_result" && e.input_posted) name = e.tool === "click" ? "Click acknowledged" : e.tool + " acknowledged";
    else if (e.tool) name += " · " + e.tool;
    if (e.surface) name += " · " + e.surface;
    if (e.event === "tool_result" && e.reason) name += " · " + e.reason.replaceAll("_"," ");
    if (e.status && e.status !== "ok") name += " · " + e.status.replaceAll("_"," ");
    return name;
  }

  function breakdown(turn, row) {
    const e = row.event;
    if (e.event === "model_complete" && e.engine) {
      const m = e.engine, parts = [];
      if (Number.isFinite(m.ttft_ms)) parts.push("Engine first token " + time(m.ttft_ms));
      if (Number.isFinite(m.vision_ms) && m.new_images_encoded > 0) parts.push("vision " + time(m.vision_ms));
      if (Number.isFinite(m.decode_tps)) parts.push(Math.round(m.decode_tps) + " tok/s");
      if (Number.isFinite(m.cached_tokens) && Number.isFinite(m.prompt_tokens))
        parts.push(m.cached_tokens + "/" + m.prompt_tokens + " input tokens cached");
      return parts.join(" · ");
    }
    if (e.event !== "tool_result") return "";
    const local = turn.local.get(e.id) || (Number.isFinite(e.local_ms) ? e : null);
    if (!local || !Number.isFinite(row.trip)) return "";
    const name = (e.input_posted || ["click","move","drag","scroll","press","hold","hotkey","list_windows","set_window_frame","text","release","draw"].includes(e.tool)) ? "Mac round trip" : "Browser";
    const parts = [(e.tool === "action" ? "Local sequence" : name) + " " + time(local.local_ms)];
    if (e.tool === "action" && Array.isArray(e.steps)) {
      parts.push(...e.steps.map((step,i) => (i+1) + ". " + step.op + " " + time(step.ms) +
        (step.status === "failed" ? " (failed)" : "")));
    }
    if (Number.isFinite(local.capture_ms)) parts.push("capture within it " + time(local.capture_ms));
    if (row.trip >= local.local_ms) parts.push("transport + queue ≈ " + time(row.trip - local.local_ms));
    parts.push("total " + time(row.trip));
    if (Number.isFinite(local.end_to_ack_ms)) parts.push("Mac ack at " + time(local.end_to_ack_ms));
    return parts.join(" · ");
  }

  function totals(turn) {
    // Account for non-overlapping stages up to the first click receipt.
    // These numbers use the server clock only, never the separate Mac total.
    const stages = {};
    let submitted, model;
    for (const row of turn.rows) {
      const {event,ms} = row.event;
      if (event === "endpoint") stages["End detection"] = ms;
      if (event === "asr_commit") submitted = ms;
      if (event === "asr_final" && submitted != null) stages["Final ASR"] = ms - submitted;
      if (event === "submitted" && row.event.queue_ms > 0) stages["Queue"] = row.event.queue_ms;
      if (event === "screen_attached" && row.event.wait_ms > 0) stages["Screen wait"] = row.event.wait_ms;
      if (event === "model_request") model = ms;
      if (event === "model_complete" && model != null) {
        stages.Model = (stages.Model || 0) + ms - model;
        model = null;
      }
      if (event === "tool_result" && Number.isFinite(row.trip)) stages.Tools = (stages.Tools || 0) + row.trip;
      if (turn.click === row) break;
    }
    return stages;
  }

  function receive(e) {
    if (e?.type !== "timing" || !Number.isSafeInteger(e.turn) || typeof e.event !== "string") return;
    const local = e.event === "browser";
    const ms = local ? e.local_ms : e.ms;
    if (!Number.isFinite(ms) || ms < 0) return;
    let turn = turns.get(e.turn);
    if (!turn) {
      if (local) return;
      turn = {id:e.turn,source:sources[e.source] || "",rows:[],local:new Map(),dispatch:new Map()};
      turns.set(e.turn,turn);
      current = e.turn;
      if (turns.size > 24) turns.delete(turns.keys().next().value);
      if (picker?.value && !turns.has(Number(picker.value))) picker.value = "";
      menuDirty = true;
    }
    if (local) {
      if (e.id == null || turn.local.size >= 64) return;
      turn.local.set(e.id,e);
      if (Number.isFinite(e.end_to_ack_ms) && e.end_to_ack_ms >= 0) {
        turn.macAck ??= e.end_to_ack_ms;
      }
    } else {
      if (turn.rows.length >= 256) return;
      const parallel = ["screen_request","sentence_ready","voice_interrupted",
        "first_audio","audio_complete"].includes(e.event);
      // A final "done" may be waiting on the voice queue after all tools
      // have completed. Don't blame that wait on the last model response.
      const terminal = ["done","interrupted","error"].includes(e.event);
      const prior = terminal ? turn.rows.at(-1)?.event.ms : turn.last;
      const gap = parallel || prior == null ? null : ms - prior;
      const row = {event:e, name:label(e), gap, parallel};
      if (e.event === "tool_dispatch") turn.dispatch.set(e.id,ms);
      if (e.event === "tool_result") row.trip = ms - turn.dispatch.get(e.id);
      if (!parallel) turn.last = ms;
      if (!turn.click && gap > (turn.longest?.gap || 0)) turn.longest = row;
      if (e.event === "tool_result" && e.input_posted && (e.tool === "click" ||
          e.steps?.some(s => s.op === "click" && s.status === "posted"))) turn.click ??= row;
      turn.rows.push(row);
    }
    dirty = true;
    schedule();
  }

  function schedule(full = false) {
    redraw ||= full;
    if (!panel || scheduled) return;
    scheduled = requestAnimationFrame(render);
  }

  function makeRow(row) {
    const e = row.event;
    const line = document.createElement("div");
    line.className = "timing-row";
    line.dataset.event = e.event;
    line.innerHTML = '<span class="tm-name"></span><span class="tm-at"></span><span class="tm-gap"></span><span class="tm-bar"><i></i></span>';
    const title = line.firstElementChild;
    if (e.round) {
      const tag = document.createElement("span");
      tag.textContent = "R" + e.round;
      tag.className = "tm-round";
      title.append(tag);
    }
    title.append(row.name);
    line.title = row.name + (e.call_id ? " · " + e.call_id : "");
    line.children[1].textContent = fmt(e.ms);
    line.children[2].textContent = row.parallel ? "parallel" : row.gap == null || row.gap < 0 ? "—" : "+" + fmt(row.gap);
    if (e.event === "error" || e.event === "interrupted" || (e.event === "tool_result" && e.status !== "ok" && e.status)) line.classList.add("tm-error");
    if (e.input_posted) line.classList.add("tm-posted");
    return line;
  }

  function render() {
    scheduled = 0;
    const turn = selected();
    if (menuDirty) {
      const keep = picker.value;
      picker.replaceChildren(new Option(current ? "Latest · " + current : "Latest", ""));
      for (const item of [...turns.values()].reverse()) {
        picker.add(new Option("Turn " + item.id + (item.source ? " · " + item.source : ""), String(item.id)));
      }
      picker.value = keep;
      picker.disabled = !turn;
      menuDirty = false;
    }
    $("timingCopy").disabled = !turn;
    const latest = turn?.rows.at(-1);
    const click = turn?.click;
    const longest = turn?.longest;
    const summary = $("timingSummary");
    const mac = turn?.macAck;
    summary.textContent = mac != null ? (turn.source === "Speech" ? "Speech → click ack ≈ " : "Send → click ack ") + time(mac) :
      click ? "Server ack " + time(click.event.ms) :
      latest ? time(latest.event.ms) + " · " + latest.name : "Waiting for a turn";
    summary.title = summary.textContent + (longest ? " · Longest gap " + time(longest.gap) + " · " + longest.name : "");
    const bars = $("timingTotals");
    const stages = turn ? Object.entries(totals(turn)) : [];
    const max = Math.max(0,...stages.map(([,ms]) => ms));
    bars.hidden = !stages.length;
    bars.replaceChildren(...stages.map(([name,ms]) => {
      const part = document.createElement("span");
      const value = document.createElement("b");
      value.textContent = time(ms);
      if (ms === max) part.className = "slowest";
      part.append(name," ",value);
      return part;
    }));
    bars.title = "Server durations" + (click ? " through first click acknowledgement" : " so far") + ". Model and tools sum all completed rounds.";
    if ($("timingBody").hidden || !log || (!dirty && !redraw)) return;
    const reset = redraw || log.dataset.turn !== String(turn?.id);
    const follow = reset || log.scrollHeight - log.clientHeight - log.scrollTop < 28;
    if (reset) {
      log.replaceChildren();
      log.dataset.turn = String(turn?.id);
    }
    if (!turn) {
      log.textContent = "Speak or send a message to measure each step.";
    } else {
      // Keep existing rows and text selections while events arrive in bursts.
      for (let i = 0; i < turn.rows.length; i++) {
        const row = turn.rows[i];
        if (!log.children[i]) log.append(makeRow(row));
        const line = log.children[i];
        line.classList.toggle("tm-longest", row === longest);
        const ratio = Math.min(1, Math.max(0, row.gap / (longest?.gap || 1)));
        line.children[3].firstElementChild.style.transform = "scaleX(" + ratio + ")";
        const local = breakdown(turn, row);
        if (local && line.children.length === 4) {
          const detail = document.createElement("small");
          detail.textContent = local;
          line.append(detail);
        }
      }
    }
    if (follow) {
      const posted = log.querySelector(".tm-posted");
      if (posted && latest.event.event === "done") {
        log.scrollTop += posted.getBoundingClientRect().bottom - log.getBoundingClientRect().bottom + 6;
      } else log.scrollTop = log.scrollHeight;
    }
    dirty = redraw = false;
  }

  async function copy() {
    const turn = selected();
    if (!turn) return;
    const lines = ["Turn " + turn.id + " · " + turn.source, $("timingSummary").textContent,
      "Elapsed ms\tGap ms\tRound\tEvent\tCall ID\tBreakdown"];
    for (const row of turn.rows) {
      const e = row.event;
      lines.push([fmt(e.ms), row.gap == null ? "" : fmt(row.gap), e.round || "", row.name,
        e.call_id || "", breakdown(turn,row)].join("\t"));
    }
    const button = $("timingCopy");
    try {
      await navigator.clipboard.writeText(lines.concat("",clock,steps,bridge).join("\n"));
      button.textContent = "Copied";
    } catch {
      button.textContent = "Copy failed";
    }
    clearTimeout(copyTimer);
    copyTimer = setTimeout(() => { button.textContent = "Copy log"; },1800);
  }

  function clear() {
    turns.clear();
    current = null;
    if (picker) picker.value = "";
    if (log) log.replaceChildren();
    menuDirty = true;
    schedule(true);
  }

  function mount() {
    panel = $("timingPanel");
    if (!panel) return;
    panel.innerHTML = `
      <div class="tm-toolbar">
        <button type="button" id="timingToggle" aria-controls="timingBody">Timing</button>
        <span id="timingSummary"></span>
        <select id="timingTurn" aria-label="Timing by turn"></select>
        <button type="button" id="timingZoom" aria-pressed="false">Expand</button>
        <button type="button" id="timingInfo" aria-label="How timing is measured" title="How timing is measured" aria-controls="timingGuide" aria-expanded="false">?</button>
        <button type="button" id="timingCopy">Copy log</button>
      </div>
      <div id="timingBody">
        <div id="timingGuide" tabindex="0" hidden></div>
        <div id="timingTotals" hidden></div>
        <div class="tm-head">
          <span>Step</span><span>Elapsed ms</span><span>Gap ms</span><span></span>
        </div>
        <div id="timingLog" tabindex="0" role="log" aria-label="Turn timing in milliseconds" aria-live="off"></div>
      </div>`;
    picker = $("timingTurn");
    log = $("timingLog");
    const toggle = $("timingToggle"), body = $("timingBody"), info = $("timingInfo");
    $("timingGuide").textContent = [clock,steps,bridge].join("\n\n");
    const expand = show => {
      body.hidden = !show;
      toggle.setAttribute("aria-expanded",String(show));
      if (show) schedule(true);
    };
    picker.onchange = () => { $("timingGuide").hidden = true; info.setAttribute("aria-expanded","false"); expand(true); };
    const zoom = $("timingZoom");
    const setZoom = large => {
      panel.parentElement.classList.toggle("timing-focus",large);
      zoom.textContent = large ? "Restore" : "Expand";
      zoom.setAttribute("aria-pressed",String(large));
      expand(true);
    };
    zoom.onclick = () => setZoom(zoom.getAttribute("aria-pressed") !== "true");
    toggle.onclick = () => {
      if (zoom.getAttribute("aria-pressed") === "true") setZoom(false);
      expand(body.hidden);
    };
    info.onclick = () => {
      const guide = $("timingGuide");
      guide.hidden = !guide.hidden && !body.hidden;
      info.setAttribute("aria-expanded",String(!guide.hidden));
      if (body.hidden) expand(true);
      if (guide.hidden) schedule(true);
    };
    $("timingCopy").onclick = copy;
    expand(window.innerHeight >= 760);
    menuDirty = dirty = true;
    render();
  }

  window.labTiming = {receive, clear};
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded",mount);
  else mount();
})();
