import CoreFoundation
import CryptoKit
import Foundation
import WebKit

/// The packaged launcher can run only the preview fixture. The separate
/// Calculator test executable is compiled from source outside the bundle.
@MainActor
enum VoicePreview {
    private static let stages: Set<String> = [
        "input", "guard", "webkit", "panel", "mic", "capture", "cadence", "transcript",
        "open", "place", "final", "planner", "answer", "pcm", "release", "followup",
        "proposal", "stop", "clean", "report"
    ]

    private static var permitted: Bool {
        #if RT_CALCULATOR_PANEL
        CommandLine.arguments.count == 1
        #else
        Array(CommandLine.arguments.dropFirst()) == ["--voice-preview"]
        #endif
    }

    static func pinned(_ pcm: Data) -> Bool {
        pcm.count == 208022 && SHA256.hash(data: pcm).map({ String(format: "%02x", $0) }).joined()
            == "22f30b8f87d52806564f32e750bd9666d0e2ce523322a2a34832cde7c61c6e12"
    }

    static func install(in configuration: WKWebViewConfiguration) {
        guard permitted else { return }
        // Install before any page code. No graph can reach a device, including
        // during setup or after a failure. AppKit separately denies capture.
        let isolation = #"""
        (() => {
          const connect = AudioNode.prototype.connect;
          Object.defineProperty(AudioNode.prototype, "connect", {
            configurable: false, writable: false,
            value: function disconnectedOutput(target, ...ports) {
              if (target === this.context.destination ||
                  (window.AudioDestinationNode && target instanceof AudioDestinationNode)) {
                return target;
              }
              return connect.call(this, target, ...ports);
            }
          });
          Object.defineProperty(navigator, "mediaDevices", { value: Object.create(null) });
          for (const type of ["click", "keydown", "beforeinput", "paste", "drop"]) {
            window.addEventListener(type, event => {
              if (event.isTrusted) {
                event.preventDefault();
                event.stopImmediatePropagation();
              }
            }, true);
          }
        })();
        """#
        configuration.userContentController.addUserScript(WKUserScript(
            source: isolation, injectionTime: .atDocumentStart, forMainFrameOnly: true, in: .page))
    }

    static func run(in view: WKWebView, pcm: Data, completion: @escaping @MainActor ([String: Any]?) -> Void) {
        func fail(_ stage: String) {
            let code = stages.contains(stage) ? stage : "webkit"
            #if RT_CALCULATOR_PANEL
            completion(["error": code])
            #else
            FileHandle.standardError.write(Data("VOICE_PREVIEW_FAILURE \(code)\n".utf8))
            completion(nil)
            #endif
        }
        guard permitted, view.url?.host == "127.0.0.1", view.url?.scheme == "http", pinned(pcm)
        else { return fail("input") }
        #if RT_CALCULATOR_PANEL
        // Vary speech onset relative to the 20 ms audio packets, without
        // changing a single speech sample or the shared preview policy.
        let onset = ProcessInfo.processInfo.environment["RT_TEST_SILENCE_MS"] ?? "0"
        guard let ms = Int(onset), [0, 20, 40, 60, 80].contains(ms) else { return fail("input") }
        let pcm = Data(repeating: 0, count: ms * 48) + pcm
        #endif
        view.callAsyncJavaScript(exercise, arguments: ["clip": pcm.base64EncodedString()],
                                 in: nil, in: .page) { result in
            guard case .success(let value) = result else { return fail("webkit") }
            if let code = value as? String { return fail(code) }
            guard let data = value as? [String: Any], let report = validated(data) else { return fail("report") }
            completion(report)
        }
    }

    // Reconstruct the report using fixed field names and scalar values only.
    private static func validated(_ data: [String: Any]) -> [String: Any]? {
        let times = ["transcript_ms", "open_ms", "place_ms", "final_ms", "answer_ms", "pcm_ms",
                     "followup_ms", "stop_ms"]
        #if RT_CALCULATOR_PANEL
        // Preserve measurements on a late native operation for diagnosis.
        // The external test must still fail, even if the follow-up succeeded.
        let clock = ["transcript_ms", "final_ms", "answer_ms", "pcm_ms"]
        #else
        let clock = Array(times.prefix(6))
        #endif
        let flags = ["recognized", "on_topic", "interrupted", "clean"]
        guard data.count == times.count + flags.count else { return nil }
        var result: [String: Any] = [:]
        var previous = 0.0
        for key in times {
            guard let value = data[key] as? NSNumber, CFGetTypeID(value) != CFBooleanGetTypeID(),
                  (0.0...30000.0).contains(value.doubleValue) else { return nil }
            let ms = value.doubleValue
            if clock.contains(key) {
                guard ms >= previous, key != "final_ms" || ms > previous else { return nil }
                previous = ms
            }
            result[key] = ms
        }
        for key in flags {
            guard let flag = data[key] as? NSNumber, CFGetTypeID(flag) == CFBooleanGetTypeID(),
                  flag.boolValue else { return nil }
            result[key] = true
        }
        #if RT_CALCULATOR_PANEL
        guard let first = result["transcript_ms"] as? Double, let opened = result["open_ms"] as? Double,
              let placed = result["place_ms"] as? Double, first <= opened, opened <= placed else { return nil }
        #endif
        return result
    }

    #if RT_CALCULATOR_PANEL
    private static let policy = #"""
    const mode = "Live control", completed = "Done", proposal = "Open";
    const startFixture = () => el("mic").click();
    const receipts = [
      ["Focused Calculator", "Calculator is already in front"],
      ["Placed Calculator on the left without resizing."],
      ["Placed Calculator in the top right without resizing."]
    ];
    const matchesReceipt = (i, detail) => receipts[i].includes(detail);
    const matchesReply = text => text === receipts[2][0];
    const verified = phase => window.webkit.messageHandlers.calculator.postMessage(phase);
    function checkEarly(inTime) { if (!inTime) verified("late"); }
    const pending = () => el("tentative").hidden;
    // The ordinary panel has already authenticated. Enforce the fixed typed
    // request and the incomplete, non-actionable fragment before sending.
    let sentFollowup = false, sentFragment = false;
    function checkControl(data) {
      const m = JSON.parse(data);
      if (m.type === "heartbeat" || (m.type === "stop" && turn === 4)) return;
      if (turn === 1 && (m.type === "mic_prepare" || m.type === "mic_start" ||
          (m.type === "tts" && m.enabled === false))) return;
      if (turn === 2 && m.type === "mic" && m.enabled === false) return;
      check(m.type === "text", "guard");
      if (turn === 2) {
        check(!sentFollowup && m.final === true && m.text === prompt, "followup");
        sentFollowup = true;
      } else {
        check(turn === 3 && !sentFragment && m.final === false && m.text === proposal, "proposal");
        sentFragment = true;
      }
    }
    """#
    #else
    private static let policy = #"""
    const mode = "Preview only", completed = "Previewed", proposal = "Open Calculator";
    // Only the isolated --voice-preview launcher installs this handler.
    // The ordinary compact control's isolated-world click must reach the
    // same real Web Audio path as the optional debug button.
    const startFixture = () => window.webkit.messageHandlers.startFixture.postMessage("start");
    const matchesReceipt = (_, detail) => detail === "Preview only. No desktop changes.";
    const matchesReply = text => text.startsWith("Preview only.");
    function checkEarly(inTime) { check(inTime, "final"); }
    const pending = () => !el("tentative").hidden;
    function verified() {}
    function checkControl() {}
    """#
    #endif

    private static let exercise = policy + "\n" + #"""
    const el = id => document.getElementById(id);
    const now = () => performance.now();
    const elapsed = start => Math.round((now() - start) * 100) / 100;
    const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
    const deadline = now() + 24000;
    let stage = "guard", failure;
    function check(condition, code = stage) {
      if (!condition) {
        failure ||= code;
        throw new Error("preview");
      }
    }
    function safe() {
      return el("connection").classList.contains("online") &&
        el("connection").dataset.remote === "true" && !location.hash &&
        el("mode").textContent === mode && el("approval").hidden &&
        el("notice").hidden && !el("speech-link").textContent;
    }
    async function until(code, ready) {
      stage = code;
      while (true) {
        check(!failure && safe() && now() < deadline);
        if (ready()) return;
        await pause(20);
      }
    }

    const report = {};
    const labels = ["Open Calculator", "Move Calculator to the left", "Move Calculator to the top right"];
    const phases = ["open", "place", "followup"];
    const prompt = "Move it to the top right.";
    const log = el("messages"), steps = el("steps"), draft = el("text");
    const pressed = id => el(id).getAttribute("aria-pressed") === "true";
    const visible = node => node && node.getClientRects().length && getComputedStyle(node).visibility === "visible";
    const spoken = "open calculator and move it left and explain gravity";
    const ids = new Set();
    let socket, start, source, context, frames = 0, offset, partials = 0;
    let turn = 1, expected = 0, running, early, model = false, answer = false, resting = false;
    let micOn = false, releasing = false, released = false, followup, followupDone = false;
    let stop, barrier = 0;
    const scheduled = new Set();
    let receivedAudio = false, scheduledAudio = false;
    const track = {
      readyState: "live", muted: false,
      stop() {
        this.readyState = "ended";
        try { source?.stop(); } catch { failure ||= "capture"; }
      }
    };
    const stream = { getAudioTracks: () => [track], getTracks: () => [track] };

    // Observe the same controller frames that updated the panel. Never read
    // authentication, synthesize socket events or send a second copy.
    function action(m) {
      const i = expected, code = phases[i] || "clean";
      check(i < 3 && turn === (i < 2 ? 1 : 2), code);
      check(i === 2 ? released : partials > 0, code);
      check(m.action.app === "calculator" && (i === 0 ? m.action.kind === "open_app" :
        m.action.kind === "snap_window" && m.action.layout === (i === 1 ? "left" : "top_right")), code);
      const row = steps.children[i];
      check(steps.childElementCount === i + 1 && visible(row) &&
        row.querySelector("strong").textContent === labels[i], code);
      if (m.status === "running") {
        check(!running && Number.isSafeInteger(m.id) && m.id > 0 && !ids.has(m.id) &&
          row.classList.contains("running"), code);
        ids.add(m.id);
        running = m.id;
        early = i < 2 && !report.recognized;
        check(m.early === early, code);
        report[code + "_ms"] = elapsed(i === 2 ? followup : start);
      } else {
        check(m.status === "done" && m.id === running && m.early === early && matchesReceipt(i, m.detail) &&
          row.matches("li.done") && row.querySelector("p").textContent === m.detail &&
          row.querySelector("small").textContent.startsWith(completed) &&
          row.querySelector("small").textContent.includes("Early") === early, code);
        running = null;
        expected++;
        verified(code);
      }
    }

    function receive(event) {
      try {
        if (event.data instanceof ArrayBuffer) {
          // A packet already on the socket can race muting. The mic-off
          // acknowledgement fences it. No such packet may be scheduled.
          const draining = turn === 2 && releasing && !released && !scheduled.size;
          check((turn === 1 || draining) && report.answer_ms !== undefined && event.data.byteLength > 0, "pcm");
          receivedAudio = true;
          return;
        }
        const m = JSON.parse(event.data);
        if (m.type === "heartbeat") return;
        check(!["error", "speech_link", "native_stop", "ready"].includes(m.type));
        if (turn === 4) {
          check((barrier === 0 && m.type === "mic" && m.enabled === false) ||
                (barrier === 1 && m.type === "clear_audio") ||
                (barrier === 2 && m.type === "state" && m.state === "idle"), "stop");
          if (++barrier === 3) report.stop_ms = elapsed(stop);
          return;
        }
        if (m.type === "action") return action(m);
        if (m.type === "metric" && m.label === "Model start") {
          check(turn === 1 && report.recognized && !model, "planner");
          model = true;
        } else if (m.type === "mic") {
          if (releasing) {
            check(!released && m.enabled === false, "release");
            released = true;
          } else {
            check(!micOn && m.enabled === true, "mic");
            micOn = true;
          }
        } else if (m.type === "transcript") {
          const row = log.lastElementChild;
          if (turn === 1) {
            check(micOn && start != null && !report.recognized, "transcript");
            if (!m.final) {
              if (m.text.trim()) {
                check(row?.matches(".user.partial") && row.querySelector("p").textContent === m.text,
                      "transcript");
                report.transcript_ms ??= elapsed(start);
                partials++;
              }
            } else {
              check(partials >= 2, "final");
              checkEarly(expected === 2 && !running);
              report.final_ms = elapsed(start);
              report.recognized = (m.text.toLowerCase().match(/[a-z]+/g) || []).join(" ") === spoken;
              check(report.recognized && row?.matches(".user:not(.partial)") &&
                row.querySelector("p").textContent === m.text, "final");
            }
          } else {
            check(turn === 2 ? m.final && m.text === prompt :
              turn === 3 && !m.final && m.text === proposal, "followup");
          }
        } else if (m.type === "reply") {
          if (turn === 1) {
            check(model && !answer && !m.interrupted, "answer");
            if (m.text) report.answer_ms ??= elapsed(start);
            if (m.final) {
              report.on_topic = !/calculator/i.test(m.text) && /attract|mass|pull|gravity/i.test(m.text);
              check(report.on_topic && log.lastElementChild?.matches(".assistant:not(.partial)") &&
                log.lastElementChild.querySelector("p").textContent === m.text, "answer");
              answer = true;
            }
          } else {
            check(turn === 2 && expected === 3 && !followupDone && !m.interrupted, "followup");
            if (m.final) {
              check(matchesReply(m.text), "followup");
              followupDone = true;
            }
          }
        } else if (m.type === "state") {
          resting = (turn === 1 && answer && m.state === "listening") ||
                    (turn === 2 && followupDone && m.state === "idle");
        }
      } catch { failure ||= stage; }
    }

    try {
      const guard = Object.getOwnPropertyDescriptor(AudioNode.prototype, "connect");
      check(!guard?.writable && guard?.configurable === false && guard.value.name === "disconnectedOutput" &&
        navigator.mediaDevices && Object.getPrototypeOf(navigator.mediaDevices) === null);
      stage = "panel";
      check(safe() && el("status").textContent === "Ready to listen" &&
        !el("mic").disabled && !pressed("mic") && pressed("speaker") && !el("speaker").disabled &&
        !el("stream").checked && !steps.childElementCount && !log.childElementCount && !draft.value);

      // Replace only permission and hardware input. Use a real Web Audio
      // graph at the pinned sample rate so the worklet's quantizer round
      // trips every sample. Its output is checked before the original send.
      const bytes = Uint8Array.from(atob(clip), c => c.charCodeAt(0));
      const firstSignal = bytes.findIndex(n => n !== 0);
      const samples = new DataView(bytes.buffer);
      navigator.mediaDevices.getUserMedia = async options => {
        check(options.audio && !options.video && !source && turn === 1, "mic");
        return stream;
      };
      const rate = 24000;
      window.AudioContext = new Proxy(window.AudioContext, {
        construct(Context, [options]) {
          check(!context, "capture");
          context = new Context({ ...options, sampleRate: rate });
          check(context.sampleRate === rate, "capture");
          context.createMediaStreamSource = input => {
            check(input === stream && !source, "capture");
            source = context.createBufferSource();
            // Keep delivering silence until the app releases capture.
            const buffer = context.createBuffer(1, rate * 30, rate);
            const channel = buffer.getChannelData(0);
            for (let i = 0; i < bytes.length / 2; i++) {
              const value = samples.getInt16(2 * i, true);
              channel[i] = value / (value < 0 ? 32768 : 32767);
            }
            source.buffer = buffer;
            return {
              connect(node) {
                check(node instanceof AudioWorkletNode && node.numberOfOutputs === 0, "capture");
                source.connect(node);
                source.start();
                return node;
              },
              disconnect() { source.disconnect(); }
            };
          };
          return context;
        }
      });
      const send = WebSocket.prototype.send;
      WebSocket.prototype.send = function(data) {
        if (!socket) {
          socket = this;
          socket.addEventListener("message", receive);
        }
        check(socket === this, "panel");
        if (data instanceof ArrayBuffer) {
          check(source && turn === 1 && data.byteLength === 960, "capture");
          start ??= now();
          const frame = new Uint8Array(data);
          for (let i = 0; i < frame.length; i++) {
            const at = frames * 960 + i;
            if (offset == null) {
              if (!frame[i]) continue;
              // A render quantum of silence may precede source.start().
              offset = at - firstSignal;
              check(offset >= 0 && offset <= 4800 && offset % 2 === 0, "capture");
            }
            check(frame[i] === (bytes[at - offset] ?? 0), "capture");
          }
          check(Math.abs(elapsed(start) - frames * 20) < 300, "cadence");
          frames++;
        } else checkControl(data);
        return send.call(this, data);
      };

      // Measure actual PCM delivery into the production playback scheduler,
      // not just an upstream first-audio metric. The hardware sink is blocked.
      const buffers = AudioBufferSourceNode.prototype;
      const startBuffer = buffers.start, stopBuffer = buffers.stop;
      buffers.start = function(...args) {
        if (this === source) return startBuffer.apply(this, args);
        const audio = this.buffer;
        check(turn === 1 && report.answer_ms !== undefined && audio?.sampleRate === rate &&
          audio.numberOfChannels === 1 && audio.length > 0, "pcm");
        const audible = audio.getChannelData(0).some(v => Math.abs(v) > 120 / 32768);
        startBuffer.apply(this, args);
        scheduled.add(this);
        this.addEventListener("ended", () => scheduled.delete(this), { once: true });
        if (audible) {
          scheduledAudio = true;
          report.pcm_ms ??= elapsed(start);
        }
      };
      buffers.stop = function(...args) {
        stopBuffer.apply(this, args);
        scheduled.delete(this);
      };

      stage = "mic";
      startFixture();
      await until("mic", () => micOn && pressed("mic"));
      await until("capture", () => offset != null);
      await until("transcript", () => partials > 0);
      await until("open", () => expected >= 1);
      await until("place", () => expected >= 2);
      await until("final", () => report.recognized);
      await until("planner", () => model);
      await until("answer", () => answer && resting);
      await until("pcm", () => receivedAudio && scheduledAudio && frames * 960 >= bytes.length + offset);

      // Mute replies only. Sending the typed follow-up must release the
      // microphone exactly once without a Stop that loses the prior target.
      stage = "release";
      el("speaker").click();
      check(!pressed("speaker") && !scheduled.size && pressed("mic") && !released &&
        track.readyState === "live" && el("status").textContent === "Listening");
      function type(text) {
        draft.value = text;
        draft.dispatchEvent(new Event("input", { bubbles: true }));
      }
      type(prompt);
      check(!el("send").disabled && !el("stream").checked && pressed("mic"));
      turn = 2;
      releasing = true;
      resting = false;
      followup = now();
      el("send").click();
      await until("release", () => released);
      check(!pressed("mic") && track.readyState === "ended");
      await until("followup", () => expected === 3 && followupDone && resting);
      check(log.childElementCount === 4 && log.children[2].querySelector("p").textContent === prompt &&
        log.lastElementChild.matches(".assistant:not(.partial)") && !draft.value, "followup");

      // Stop while a real partial is visible. The returned barrier must
      // follow the click, and the proposed action must never start.
      turn = 3;
      el("stream").click();
      type(proposal);
      await until("proposal", () => pending() && log.lastElementChild?.matches(".user.partial") &&
        log.lastElementChild.querySelector("p").textContent === proposal && el("status").textContent === "Reading…");
      check(visible(el("stop")) && !el("stop").disabled);
      turn = 4;
      stop = now();
      el("stop").click();
      await until("stop", () => barrier === 3);
      await pause(150);
      stage = "clean";
      report.interrupted = log.lastElementChild.matches(".user.cut:not(.partial)") &&
        getComputedStyle(log.lastElementChild.querySelector(".author"), "::after").content.includes("Interrupted");
      report.clean = safe() && !failure && report.interrupted && log.childElementCount === 5 &&
        steps.childElementCount === 3 && ids.size === 3 && !running &&
        Array.from(steps.children).every(row => row.matches("li.done")) &&
        !log.querySelector(".partial") && el("tentative").hidden &&
        !pressed("mic") && !pressed("speaker") && !scheduled.size &&
        el("status").textContent === "Ready to listen";
      check(report.clean);
      return report;
    } catch {
      return failure || stage;
    } finally {
      socket?.removeEventListener("message", receive);
      if (track.readyState === "live") track.stop();
      if (context) await context.close().catch(() => {});
    }
    """#
}
