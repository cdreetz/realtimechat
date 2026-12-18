// Use the device's native AudioContext rate for echo cancellation. Integrate
// input samples across each 24 kHz interval, preserving fractional overlap
// between render quanta (notably at 44.1 kHz). One transfer per 20 ms.
class PCMInput extends AudioWorkletProcessor {
  constructor() {
    super();
    this.packet = new DataView(new ArrayBuffer(960));
    this.written = 0;
    this.power = 0;
    this.remaining = sampleRate;
    this.sum = 0;
    this.sent = this.consumed = 0;
    this.stopped = false;
    this.port.onmessage = ({ data }) => {
      if (data === "stop") this.stopped = true;
      else if (Number.isInteger(data) && data > this.consumed && data <= this.sent) this.consumed = data;
    };
  }

  process(inputs) {
    if (this.stopped) return false;
    const samples = inputs[0]?.[0];
    if (!samples) return true;

    for (let i = 0; i < samples.length; i++) {
      // Integer time units avoid drift. One input sample spans 24000
      // units and one output sample spans sampleRate units.
      let left = 24000;
      while (left > 0) {
        const width = Math.min(left, this.remaining);
        this.sum += samples[i] * width;
        this.remaining -= width;
        left -= width;
        if (this.remaining !== 0) continue;

        const value = Math.max(-1, Math.min(1, this.sum / sampleRate));
        this.sum = 0;
        this.remaining = sampleRate;
        this.power += value * value;
        this.packet.setInt16(this.written, Math.round(value * (value < 0 ? 32768 : 32767)), true);
        this.written += 2;

        if (this.written === this.packet.byteLength) {
          // Bound transfers even if the renderer's main thread stalls entirely.
          // Never stitch together speech from opposite sides of a dropped span.
          if (this.sent - this.consumed >= 12) {
            this.stopped = true;
            this.port.postMessage({ overrun: true });
            return false;
          }
          const pcm = this.packet.buffer;
          this.port.postMessage({ seq: ++this.sent, pcm, rms: Math.sqrt(this.power / 480), time: currentTime }, [pcm]);
          this.packet = new DataView(new ArrayBuffer(960));
          this.written = 0;
          this.power = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("pcm-input", PCMInput);
