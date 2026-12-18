const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const vm = require("node:vm");
const { resolve } = require("node:path");

const read = name => readFileSync(resolve(__dirname, "..", name), "utf8");

function microphone(sampleRate) {
  let Worklet;
  const packets = [];
  vm.runInNewContext(read("mic.js"), {
    sampleRate, currentTime: 0,
    registerProcessor(name, ctor) { Worklet = ctor; },
    AudioWorkletProcessor: class {
      port = { postMessage(event, transfer) { packets.push(structuredClone(event, { transfer })); } };
    }
  });
  const processor = new Worklet();
  return { packets, feed(samples) {
    for (let i = 0; i < samples.length; i += 128) {
      assert.ok(processor.process([[samples.subarray(i, i + 128)]]));
    }
  } };
}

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
      return { connect() {}, gain: {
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
  audio.clear();
  assert.ok(playback[0].stopped);
  assert.deepEqual(gains, [0.15, 1, 1]);
});

test("late mic permission after Stop releases immediately", async () => {
  const { audio } = await setup();
  let stopped = false;
  let resolvePermission;
  let ready;
  const requested = new Promise(resolve => { ready = resolve; });
  const original = Object.getOwnPropertyDescriptor(globalThis, "navigator");
  Object.defineProperty(globalThis, "navigator", { configurable: true, value: {
    mediaDevices: { getUserMedia() {
      ready();
      return new Promise(resolve => { resolvePermission = resolve; });
    } }
  } });
  try {
    audio.context.audioWorklet = { async addModule() {} };
    const pending = audio.startMic();
    await requested;
    audio.stopMic();
    resolvePermission({ getTracks: () => [{ stop() { stopped = true; } }] });
    assert.equal(await pending, false);
    assert.equal(stopped, true);
  } finally {
    if (original) Object.defineProperty(globalThis, "navigator", original);
    else delete globalThis.navigator;
  }
});
