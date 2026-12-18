const OUTPUT_RATE = 24000;
const MAX_PLAY_AHEAD = 30;
const INITIAL_LEAD = 0.012;
// Device startup can take longer than a route change on an open stream.
// Check packet delivery, not volume. A quiet room is healthy input.
const FIRST_PACKET_MS = 3000;
const PACKET_GAP_MS = 1500;
const INPUT_PAUSED = "Microphone input paused. Check the device and start it again.";
const INPUT_GAP = "Microphone input interrupted. Check the device and start it again.";
const MISSING_INPUT_MS = 240;

// Share one device-rate context so that the browser can apply echo cancellation.
// Capture, speech and the WebSocket have independent lifetimes.
export class SessionAudio {
  constructor({ frame, micError, playing }) {
    this.frame = frame;
    this.micError = micError;
    this.playing = playing;
    this.context = null;
    this.worklet = null;
    this.capture = null;
    this.request = 0;
    this.sources = new Set();
    this.head = 0;
    this.lead = INITIAL_LEAD;
    this.tail = null;
    this.output = null;
    this.loudFrames = 0;
    this.noise = 0.008;
  }

  async unlock() {
    if (!this.context) {
      const device = this.context = new AudioContext({ latencyHint: "interactive" });
      device.onstatechange = () => {
        if (device !== this.context || device.state === "running") return;
        if (!this.capture && !this.sources.size) return;
        // A suspended AudioContext freezes its clock. Don't resume old audio
        // after a device change, laptop sleep or web view interruption.
        this.stopMic();
        this.clear();
        this.micError("Audio device paused. Start the mic again or send another request.");
      };
    }
    const ctx = this.context;
    if (ctx.state !== "running") await ctx.resume();
    return ctx;
  }

  async startMic() {
    this.stopMic();
    const request = this.request;
    const ctx = await this.unlock();
    if (request !== this.request) return false;
    if (!ctx.audioWorklet || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("Open the app on localhost or HTTPS to use the microphone.");
    }
    const loading = this.worklet ??= ctx.audioWorklet.addModule("/mic.js");
    try {
      await loading;
    } catch (error) {
      if (this.worklet === loading) this.worklet = null;
      throw error;
    }
    if (request !== this.request) return false;
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 }
    });
    if (request !== this.request) {
      stream.getTracks().forEach(track => track.stop());
      return false;
    }

    this.capture = { stream };
    try {
      if (ctx.state !== "running") throw new Error("The audio device paused.");
      const source = this.capture.source = ctx.createMediaStreamSource(stream);
      const node = this.capture.node = new AudioWorkletNode(ctx, "pcm-input", {
        channelCount: 1, channelCountMode: "explicit", numberOfOutputs: 0
      });
      const fail = message => {
        if (this.request !== request) return;
        this.stopMic();
        this.micError(message);
      };
      const track = stream.getAudioTracks()[0];
      if (!track || track.readyState === "ended") throw new Error("Microphone disconnected.");
      track.onended = () => fail("Microphone disconnected.");
      track.onmute = () => fail(INPUT_PAUSED);
      node.onprocessorerror = () => fail("Microphone processing stopped.");
      // A live track can arrive muted, or stop feeding the graph without
      // firing an event. The audio clock itself may freeze. Use one periodic
      // check per granted stream and reject late packets between checks.
      let deadline = performance.now() + FIRST_PACKET_MS, lastPacket;
      const stalled = () => fail(track.muted ? INPUT_PAUSED :
        "No audio packets from the microphone. Check the device and start it again.");
      node.port.onmessage = ({ data }) => {
        if (this.request !== request) return;
        if (data.gap) {
          if (lastPacket !== undefined) fail(INPUT_GAP);
          return;
        }
        const age = Math.max(0, ctx.currentTime - data.time) * 1000;
        if (data.overrun || age >= MISSING_INPUT_MS) {
          fail("Microphone fell behind. Start it again to continue.");
          return;
        }
        const now = performance.now();
        if (now >= deadline) return stalled();
        node.port.postMessage(data.seq);
        if (track.muted) return;
        // The render clock itself can pause across an audio route change.
        // Subtract queued delivery time so a late but contiguous packet
        // does not look like 240 ms of missing input between 20 ms frames.
        const captured = now - age;
        if (lastPacket !== undefined && captured - lastPacket >= MISSING_INPUT_MS + 20) {
          return fail(INPUT_GAP);
        }
        lastPacket = captured;
        deadline = now + PACKET_GAP_MS;
        this.duck(data.rms);
        this.frame(data);
      };
      if (ctx.sampleRate > 24000) {
        const filter = this.capture.filter = ctx.createBiquadFilter();
        filter.type = "lowpass";
        filter.frequency.value = 10500;
        source.connect(filter).connect(node);
      } else source.connect(node);
      this.capture.watchdog = setInterval(() => {
        if (this.request !== request) return;
        if (track.readyState === "ended") return fail("Microphone disconnected.");
        if (performance.now() >= deadline) stalled();
      }, 500);
      return true;
    } catch (error) {
      this.stopMic();
      throw error;
    }
  }

  // Lower speech locally after two loud packets. Only the server's speech
  // detector may cancel a reply. A false alarm recovers without a lost queue.
  duck(rms) {
    if (!this.sources.size) {
      this.noise += 0.04 * (Math.min(0.035, rms) - this.noise);
      return;
    }
    this.loudFrames = rms > Math.max(0.035, this.noise * 3) ? this.loudFrames + 1 : 0;
    if (this.loudFrames < 2) return;
    const now = this.context.currentTime;
    const gain = this.output.gain;
    gain.cancelScheduledValues(now);
    gain.setTargetAtTime(0.15, now, 0.007);
    gain.setTargetAtTime(1, now + 0.16, 0.038);
  }

  stopMic() {
    this.request++;
    this.loudFrames = 0;
    const capture = this.capture;
    if (!capture) return;
    this.capture = null;
    clearInterval(capture.watchdog);
    for (const track of capture.stream.getTracks()) {
      track.onended = track.onmute = null;
      track.stop();
    }
    capture.source?.disconnect();
    capture.filter?.disconnect();
    if (capture.node) {
      capture.node.port.onmessage = null;
      capture.node.port.postMessage("stop");
      capture.node.port.close();
      capture.node.onprocessorerror = null;
      capture.node.disconnect();
    }
  }

  enqueue(bytes) {
    const ctx = this.context;
    if (ctx?.state !== "running") throw new Error("Playback paused. Check the audio device and send another request.");
    if (this.tail !== null) {
      const merged = new Uint8Array(bytes.byteLength + 1);
      merged[0] = this.tail;
      merged.set(new Uint8Array(bytes), 1);
      bytes = merged.buffer;
    }
    const input = new DataView(bytes);
    const length = Math.floor(bytes.byteLength / 2);
    this.tail = bytes.byteLength % 2 ? input.getUint8(length * 2) : null;
    if (!length) return;

    const now = ctx.currentTime;
    // The first packet favors latency. A late packet means the hardware
    // exhausted the queue. Add bounded slack only for the rest of this turn.
    if (this.head > 0 && now > this.head) {
      this.lead = Math.min(0.080, this.lead + Math.max(0.005, now - this.head));
    }
    const start = this.head > now ? this.head : now + this.lead;
    if (start - now + length / OUTPUT_RATE > MAX_PLAY_AHEAD || this.sources.size >= 2048) {
      throw new Error("Speech queue full. Follow the rest in the transcript.");
    }
    const buffer = ctx.createBuffer(1, length, OUTPUT_RATE);
    const samples = buffer.getChannelData(0);
    for (let i = 0; i < length; i++) samples[i] = input.getInt16(2 * i, true) / 32768;

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    if (!this.output) {
      this.output = ctx.createGain();
      this.output.connect(ctx.destination);
    }
    source.connect(this.output);
    source.onended = () => {
      source.disconnect();
      this.sources.delete(source);
      if (!this.sources.size) this.playing(false);
    };
    source.start(start);
    this.head = start + buffer.duration;
    this.sources.add(source);
    if (this.sources.size === 1) this.playing(true);
  }

  clear() {
    this.loudFrames = 0;
    // Sever the hardware path first, including sources scheduled in the future.
    this.output?.disconnect();
    this.output = null;
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
    const wasPlaying = this.sources.size > 0;
    this.sources.clear();
    this.head = 0;
    this.lead = INITIAL_LEAD;
    this.tail = null;
    if (wasPlaying) this.playing(false);
  }

  close() {
    this.stopMic();
    this.clear();
    if (this.context) {
      this.context.onstatechange = null;
      if (this.context.state !== "closed") this.context.close().catch(() => {});
    }
    this.context = this.output = this.worklet = null;
  }
}
