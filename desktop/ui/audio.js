const OUTPUT_RATE = 24000;
const MAX_PLAY_AHEAD = 30;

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
    this.tail = null;
    this.output = null;
    this.loudFrames = 0;
    this.noise = 0.008;
  }

  async unlock() {
    const ctx = this.context ??= new AudioContext({ latencyHint: "interactive" });
    if (ctx.state !== "running") await ctx.resume();
    return ctx;
  }

  async startMic() {
    this.stopMic();
    const request = this.request;
    const ctx = await this.unlock();
    if (!ctx.audioWorklet || !navigator.mediaDevices?.getUserMedia) {
      throw new Error("Open the app on localhost or HTTPS to use the microphone.");
    }
    try {
      await (this.worklet ??= ctx.audioWorklet.addModule("/mic.js"));
    } catch (error) {
      this.worklet = null;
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
      const source = this.capture.source = ctx.createMediaStreamSource(stream);
      const node = this.capture.node = new AudioWorkletNode(ctx, "pcm-input", {
        channelCount: 1, channelCountMode: "explicit", numberOfOutputs: 0
      });
      stream.getAudioTracks()[0].onended = () => this.micError("Microphone disconnected.");
      node.onprocessorerror = () => this.micError("Microphone processing stopped.");
      node.port.onmessage = ({ data }) => {
        if (this.request !== request) return;
        if (ctx.currentTime - data.time > 0.25) {
          this.micError("Microphone fell behind. Start it again to continue.");
          return;
        }
        this.duck(data.rms);
        this.frame(data);
      };
      if (ctx.sampleRate > 24000) {
        const filter = this.capture.filter = ctx.createBiquadFilter();
        filter.type = "lowpass";
        filter.frequency.value = 10500;
        source.connect(filter).connect(node);
      } else source.connect(node);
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
    const capture = this.capture;
    if (!capture) return;
    this.capture = null;
    for (const track of capture.stream.getTracks()) {
      track.onended = null;
      track.stop();
    }
    capture.source?.disconnect();
    capture.filter?.disconnect();
    if (capture.node) {
      capture.node.port.onmessage = null;
      capture.node.port.close();
      capture.node.onprocessorerror = null;
      capture.node.disconnect();
    }
  }

  enqueue(bytes) {
    const ctx = this.context;
    if (ctx?.state !== "running") return;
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
    const start = this.head > now ? this.head : now + 0.012;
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
    if (this.output) {
      const now = this.context.currentTime;
      this.output.gain.cancelScheduledValues(now);
      this.output.gain.setValueAtTime(1, now);
    }
    for (const source of this.sources) {
      source.onended = null;
      source.stop();
      source.disconnect();
    }
    if (this.sources.size) this.playing(false);
    this.sources.clear();
    this.head = 0;
    this.tail = null;
  }

  close() {
    this.stopMic();
    this.clear();
    this.context?.close();
    this.context = this.output = this.worklet = null;
  }
}
