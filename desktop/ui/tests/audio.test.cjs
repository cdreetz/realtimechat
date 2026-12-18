const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const vm = require("node:vm");
const { resolve } = require("node:path");

const read = name => readFileSync(resolve(__dirname, "..", name), "utf8");

function microphone(sampleRate, acknowledge = true) {
  let Worklet;
  const packets = [];
  const context = {
    sampleRate, currentTime: 0, currentFrame: 0,
    registerProcessor(name, ctor) { Worklet = ctor; },
    AudioWorkletProcessor: class {
      port = { postMessage(event, transfer) {
        packets.push(structuredClone(event, { transfer }));
        if (acknowledge) this.onmessage({ data: event.seq });
      } };
    }
  };
  vm.runInNewContext(read("mic.js"), context);
  const processor = new Worklet();
  function render(samples) {
    assert.ok(processor.process([samples ? [samples] : []]));
    context.currentFrame += samples?.length ?? 128;
    context.currentTime = context.currentFrame / sampleRate;
  }
  return { packets, processor, render, feed(samples) {
    for (let i = 0; i < samples.length; i += 128) {
      render(samples.subarray(i, i + 128));
    }
  } };
}

test("stalled capture has at most 12 transferable packets and one overrun", () => {
  const { packets, processor } = microphone(24000, false);
  const render = () => processor.process([[new Float32Array(480)]]);
  for (let i = 0; i < 12; i++) assert.ok(render());
  assert.equal(render(), false);
  assert.equal(render(), false);
  assert.equal(packets.length, 13);
  assert.equal(packets[12].overrun, true);
  assert.equal(packets[11].seq, 12);
});

test("worklet stops on teardown even if another device still feeds samples", () => {
  const { processor } = microphone(48000);
  processor.port.onmessage({ data: "stop" });
  assert.equal(processor.process([[new Float32Array(128)]]), false);
});

test("a missing channel cannot splice a partial packet into the replacement input", () => {
  const d = microphone(24000);
  for (let i = 0; i < 100; i++) d.render(); // Empty startup, no clocked input yet.
  assert.equal(d.packets.length, 0);
  d.feed(new Float32Array(240).fill(-0.5));
  for (let i = 0; i < 100; i++) d.render();
  assert.deepEqual(d.packets, [{ gap: true }]);
  d.feed(new Float32Array(240).fill(0.5));
  assert.equal(d.packets.length, 1);
  d.feed(new Float32Array(240).fill(0.5));
  assert.equal(d.packets[1].seq, 1);
  assert.equal(d.packets[1].rms, 0.5);
  const pcm = new DataView(d.packets[1].pcm);
  for (let i = 0; i < 960; i += 2) assert.equal(pcm.getInt16(i, true), 16384);
});

test("zero-valued samples are continuous input even on a 44.1 kHz device", () => {
  const d = microphone(44100);
  d.feed(new Float32Array(44100));
  assert.equal(d.packets.length, 50);
  assert.ok(d.packets.every((packet, i) => packet.seq === i + 1 && packet.rms === 0));
});

for (const rate of [24000, 44100, 48000, 96000]) {
  test(`20 ms PCM at ${rate} Hz has no cumulative drift across render quanta`, () => {
    const { feed, packets } = microphone(rate);
    feed(new Float32Array(rate * 2).fill(-0.5));
    assert.equal(packets.length, 100);
    for (const packet of packets) {
      assert.equal(packet.pcm.byteLength, 960);
      assert.equal(packet.rms, 0.5);
      const view = new DataView(packet.pcm);
      for (let i = 0; i < 960; i += 2) assert.equal(view.getInt16(i, true), -16384);
    }
  });
}

test("clipping is saturating, not wrapping", () => {
  const { feed, packets } = microphone(24000);
  const frame = new Float32Array(480);
  frame.set([-2, 2, 0]);
  feed(frame);
  assert.deepEqual([...new Uint8Array(packets[0].pcm, 0, 6)], [0, 128, 255, 127, 0, 0]);
});

async function setup() {
  // Import the browser ES module without requiring package.json or transpiling.
  const { SessionAudio } = await import("data:text/javascript;base64," + Buffer.from(read("audio.js")).toString("base64"));
  const playback = [];
  const events = [];
  const gains = [];
  const audio = new SessionAudio({ playing: active => events.push(active) });
  audio.context = {
    currentTime: 1, state: "running", destination: {},
    createGain() {
      return { connect() {}, disconnect() { this.disconnected = true; }, gain: {
        cancelScheduledValues() {}, setValueAtTime(value) { gains.push(value); },
        setTargetAtTime(value) { gains.push(value); }
      } };
    },
    createBuffer(_, size, rate) {
      const data = new Float32Array(size);
      return { data, duration: size / rate, getChannelData() { return data; } };
    },
    createBufferSource() {
      const source = {
        connect() {}, disconnect() {}, start(t) { this.at = t; },
        stop() { this.stopped = true; }
      };
      playback.push(source);
      return source;
    }
  };
  return { audio, playback, events, gains };
}

test("arbitrary packet boundaries preserve signed samples and schedule without gaps", async () => {
  const { audio, playback, events } = await setup();
  audio.enqueue(Uint8Array.of(0).buffer);
  audio.enqueue(Uint8Array.of(128, 0, 64, 0).buffer);
  audio.enqueue(Uint8Array.of(192).buffer);
  assert.deepEqual([...playback[0].buffer.data], [-1, 0.5]);
  assert.deepEqual([...playback[1].buffer.data], [-0.5]);
  assert.equal(playback[1].at, playback[0].at + 2 / 24000);
  playback[0].onended();
  playback[1].onended();
  assert.deepEqual(events, [true, false]);
});

test("barge-in stops all scheduled sources and clears old sample fragments", async () => {
  const { audio, playback, events } = await setup();
  for (let i = 0; i < 80; i++) audio.enqueue(new ArrayBuffer(480));
  audio.enqueue(Uint8Array.of(255).buffer);
  audio.clear();
  assert.ok(playback.every(source => source.stopped));
  audio.enqueue(Uint8Array.of(0, 0).buffer);
  assert.equal(playback.at(-1).at, playback[0].at);
  assert.deepEqual([...playback.at(-1).buffer.data], [0]);
  assert.deepEqual(events, [true, false, true]);
});

test("brief local ducking preserves the queue until server-confirmed interruption", async () => {
  const { audio, playback, gains } = await setup();
  audio.enqueue(new ArrayBuffer(960));
  audio.duck(0.2);
  assert.deepEqual(gains, []);
  audio.duck(0.2);
  assert.deepEqual(gains, [0.15, 1]);
  assert.ok(!playback[0].stopped);
  const output = audio.output;
  audio.clear();
  assert.ok(playback[0].stopped);
  assert.ok(output.disconnected);
  assert.equal(audio.output, null);
});

test("jitter increases lead only on underrun and never across turns", async () => {
  const { audio, playback } = await setup();
  const frame = new ArrayBuffer(960);
  audio.enqueue(frame);
  audio.context.currentTime += 0.020;
  audio.enqueue(frame);
  assert.equal(playback[1].at, playback[0].at + 0.020);
  audio.context.currentTime = 1.062;
  audio.enqueue(frame);
  assert.ok(playback[2].at - audio.context.currentTime > 0.020);
  audio.context.currentTime = 2;
  audio.enqueue(frame);
  assert.equal(playback[3].at, 2.080);
  audio.clear();
  audio.enqueue(frame);
  assert.equal(playback[4].at, 2.012);
});

test("overrun and paused devices report the missing audio to the caller", async () => {
  const { audio, playback } = await setup();
  audio.enqueue(new ArrayBuffer(960));
  assert.throws(() => audio.enqueue(new ArrayBuffer(30 * 48000)), /queue full/);
  audio.clear();
  assert.ok(playback[0].stopped);
  audio.context.state = "suspended";
  assert.throws(() => audio.enqueue(new ArrayBuffer(960)), /paused/);
  assert.equal(playback.length, 1);
});

function mockMediaDevices(t, getUserMedia) {
  const original = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", { configurable: true, value: {
    mediaDevices: { getUserMedia }
  } });
  t.after(() => {
    if (original) Object.defineProperty(globalThis, "navigator", original);
    else delete globalThis.navigator;
  });
}

test("old worklet module rejection cannot invalidate a new connection", async t => {
  const { audio } = await setup();
  mockMediaDevices(t, () => assert.fail("cancelled module must never request permission"));
  let fail, started;
  const loading = new Promise(resolve => { started = resolve; });
  audio.context.audioWorklet = { addModule: () => new Promise((_, reject) => {
    fail = reject;
    started();
  }) };
  audio.context.close = async () => {};
  const pending = audio.startMic();
  await loading;
  audio.close();
  const fresh = audio.worklet = Promise.resolve();
  fail(new Error("device closed"));
  await assert.rejects(pending, /device closed/);
  assert.equal(audio.worklet, fresh);
});

test("late mic permission after Stop releases immediately", async t => {
  const { audio } = await setup();
  let stopped = false;
  let resolvePermission;
  let ready;
  const requested = new Promise(resolve => { ready = resolve; });
  mockMediaDevices(t, () => {
    ready();
    return new Promise(resolve => { resolvePermission = resolve; });
  });
  audio.context.audioWorklet = { async addModule() {} };
  const pending = audio.startMic();
  await requested;
  audio.stopMic();
  resolvePermission({ getTracks: () => [{ stop() { stopped = true; } }] });
  assert.equal(await pending, false);
  assert.equal(stopped, true);
});

// Run the real capture callbacks against a frozen audio clock. Advance the
// independent watchdog clock explicitly, without sleeping or opening a device.
function captureDevice({ muted = false, permission } = {}) {
  let now = 0;
  const checks = new Set(), errors = [], sent = [], tracks = [];
  const DeviceAudio = vm.runInNewContext(read("audio.js").replace("export class", "class") + "\nSessionAudio", {
    performance: { now: () => now },
    setInterval(callback, delay) {
      assert.equal(delay, 500);
      checks.add(callback);
      return callback;
    },
    clearInterval(callback) { checks.delete(callback); },
    navigator: { mediaDevices: { async getUserMedia() {
      if (permission) await permission();
      const track = { muted, readyState: "live", stop() { this.readyState = "ended"; } };
      tracks.push(track);
      return { getAudioTracks: () => [track], getTracks: () => [track] };
    } } },
    AudioWorkletNode: class {
      port = { postMessage() {}, close() {} };
      disconnect() {}
    }
  });
  const audio = new DeviceAudio({ frame: packet => sent.push(packet), micError: error => errors.push(error) });
  audio.context = {
    state: "running", currentTime: 1, sampleRate: 24000,
    audioWorklet: { async addModule() {} },
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; },
    async close() {}
  };
  return {
    audio, checks, errors, sent, tracks,
    advance(ms, fire = true) {
      now += ms;
      if (fire) for (const check of [...checks]) check();
    },
    packet(time = 1) {
      audio.capture.node.port.onmessage({ data: { rms: 0, pcm: new ArrayBuffer(960), seq: sent.length + 1, time } });
    }
  };
}

test("no permission deadline, but a granted graph must deliver its first packet", async () => {
  let grant, prompt;
  const pending = new Promise(resolve => { prompt = resolve; });
  const d = captureDevice({ permission: () => new Promise(resolve => { grant = resolve; prompt(); }) });
  const starting = d.audio.startMic();
  await pending;
  d.advance(60000);
  assert.equal(d.checks.size, 0);
  grant();
  assert.equal(await starting, true);
  assert.equal(d.checks.size, 1);
  d.advance(2999);
  assert.equal(d.tracks[0].readyState, "live");
  d.advance(1);
  assert.equal(d.tracks[0].readyState, "ended");
  assert.match(d.errors[0], /No audio packets/);
  assert.equal(d.checks.size, 0);
});

test("a track acquired muted cannot keep capture alive with silent packets", async () => {
  const d = captureDevice({ muted: true });
  await d.audio.startMic();
  for (let i = 0; i < 149; i++) {
    d.advance(20);
    d.packet();
  }
  assert.equal(d.sent.length, 0);
  d.advance(20);
  assert.equal(d.tracks[0].readyState, "ended");
  assert.match(d.errors[0], /input paused/);
  assert.equal(d.checks.size, 0);
});

test("normal silence stays live until packets stop without a device event", async () => {
  const d = captureDevice();
  await d.audio.startMic();
  const [watchdog] = d.checks;
  for (let i = 0; i < 250; i++) {
    d.advance(20);
    d.packet();
  }
  assert.equal(d.sent.length, 250);
  assert.deepEqual([...d.checks], [watchdog]);
  d.advance(1500);
  assert.equal(d.tracks[0].readyState, "ended");
  assert.equal(d.errors.length, 1);
  assert.equal(d.checks.size, 0);
});

test("input gap is harmless during startup, fatal once live and scoped to one capture", async () => {
  const d = captureDevice();
  await d.audio.startMic();
  const receive = d.audio.capture.node.port.onmessage;
  d.advance(500);
  receive({ data: { gap: true } });
  d.advance(2499);
  d.packet();
  assert.equal(d.sent.length, 1);
  receive({ data: { gap: true } });
  assert.match(d.errors[0], /input interrupted/);
  assert.equal(d.tracks[0].readyState, "ended");
  assert.equal(d.checks.size, 0);
  await d.audio.startMic();
  d.packet();
  receive({ data: { gap: true } });
  assert.equal(d.errors.length, 1);
  assert.equal(d.tracks[1].readyState, "live");
  d.audio.close();
});

test("a frozen render clock cannot disguise lost input, unlike delivery jitter", async () => {
  const d = captureDevice();
  await d.audio.startMic();
  d.packet();
  // 22 ms to the next render quantum, then 239 ms of delivery lag.
  d.advance(261);
  d.audio.context.currentTime = 1.261;
  for (let i = 0; i < 12; i++) d.packet(1.022 + i * 0.020);
  assert.equal(d.sent.length, 13);
  // The render clock only advanced 20 ms during a half-second interruption.
  d.advance(500);
  d.audio.context.currentTime = 1.262;
  d.packet(1.262);
  assert.equal(d.sent.length, 13);
  assert.equal(d.tracks[0].readyState, "ended");
  assert.match(d.errors[0], /input interrupted/);
});

test("a late packet cannot revive a stalled stream before the next watchdog tick", async () => {
  const d = captureDevice();
  await d.audio.startMic();
  d.packet();
  d.advance(1600, false);
  d.packet();
  assert.equal(d.sent.length, 1);
  assert.equal(d.tracks[0].readyState, "ended");
  assert.equal(d.errors.length, 1);
});

test("callbacks queued before Stop cannot close a new capture", async () => {
  const d = captureDevice();
  await d.audio.startMic();
  const [old] = d.checks;
  d.audio.stopMic();
  assert.equal(d.checks.size, 0);
  d.advance(5000);
  await d.audio.startMic();
  old();
  d.packet();
  assert.equal(d.errors.length, 0);
  assert.equal(d.tracks[1].readyState, "live");
  d.audio.close();
  assert.equal(d.tracks[1].readyState, "ended");
  assert.equal(d.checks.size, 0);
});
