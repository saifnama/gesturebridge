import { test } from "node:test";
import assert from "node:assert/strict";
import { CtcPrefix, englishDraft, RollingConsensus } from "../src/recognition/stream-decoding.ts";
import { streamFrame, streamTensor, STREAM_FEATURES, STREAM_INTERVAL_MS, STREAM_WINDOW } from "../src/recognition/stream-features.ts";

const hello = { label: "HELLO", score: 0.91 };
test("rolling windows require agreement, ignore held repeats, and rearm after release", () => {
  const rolling = new RollingConsensus();
  assert.equal(rolling.update(hello, 0), false);
  assert.equal(rolling.update(null, 260), false);
  assert.equal(rolling.update(hello, 520), false);
  assert.equal(rolling.update(hello, 1500), false);
  assert.equal(rolling.update(hello, 1760), true);
  assert.equal(rolling.update(hello, 2020), false);
  rolling.release();
  assert.equal(rolling.update(hello, 2280), false);
  assert.equal(rolling.update(hello, 2540), true);
});

test("weaker windows can corroborate a strict match but cannot emit on their own", () => {
  const rolling = new RollingConsensus();
  const weak = { ...hello, score: 0.68, strong: false };
  assert.equal(rolling.update(weak, 0), false);
  assert.equal(rolling.update(weak, 260), false);
  assert.equal(rolling.update(hello, 520), true);
  assert.equal(rolling.confirm(hello.label), false);
});

test("a completed clip requires corroboration from the same motion", () => {
  const rolling = new RollingConsensus();
  assert.equal(rolling.confirmSegment("SCHOOL", 100), false);
  rolling.update(hello, 200);
  rolling.update(null, 420);
  assert.equal(rolling.confirmSegment("SCHOOL", 100), false);
  assert.equal(rolling.confirmSegment(hello.label, 450), false);
  rolling.update({ label: "SCHOOL", score: 0.65, strong: false }, 460);
  assert.equal(rolling.confirmSegment("SCHOOL", 100), false);
  assert.equal(rolling.confirmSegment("SCHOOL", 450), true);
});

test("CTC joins evidence over overlapping frames without replaying tokens", () => {
  const reader = new CtcPrefix();
  const labels = ["<blank>", "HELLO", "HELP"];
  const frames = (...indices: number[]) => indices.map(index => ({ index, score: 0.95 }));
  assert.deepEqual(reader.consume(frames(0, 1, 1), 0, 60, labels), [{ ...hello, score: 0.95 }]);
  assert.deepEqual(reader.consume(frames(1, 1, 1, 0, 1), 60, 60, labels), []);
  assert.deepEqual(reader.consume(frames(1, 1, 2, 2), 300, 60, labels), [
    { label: "HELLO", score: 0.95 }, { label: "HELP", score: 0.95 },
  ]);
});

test("English drafts preserve recognized order and finalize punctuation", () => {
  assert.equal(englishDraft(["HELLO", "i", "NEED", "HELP"]), "Hello I need help");
  assert.equal(englishDraft(["NO"], true), "No.");
  assert.equal(englishDraft(["WHERE?"], true), "Where?");
  assert.equal(englishDraft([], true), "");
});

test("stream input normalizes shoulders and masks absent hands, face and time steps", () => {
  const body: Parameters<typeof streamFrame>[0] = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.4, z: 0 }));
  body[11].x = 0.25;
  body[12].x = 0.75;
  const left = Array.from({ length: 21 }, () => ({ x: 0.75, y: 0.4, z: 0 }));
  const frame = streamFrame(body, left, [], [], 2000);
  assert.ok(frame);
  assert.equal(frame.features.length, 380);
  assert.deepEqual([...frame.features.slice(44, 48)], [-0.5, 0, 0, 1]);
  assert.deepEqual([...frame.features.slice(132, 136)], [0.5, 0, 0, 1]);
  assert.ok(frame.features.slice(216).every(value => value === 0));
  const input = streamTensor([frame], 2000 + STREAM_INTERVAL_MS);
  assert.equal(input.length, STREAM_WINDOW * STREAM_FEATURES);
  assert.ok(input.slice(0, STREAM_FEATURES).every(value => value === 0));
  assert.deepEqual(input.slice(-STREAM_FEATURES), frame.features);
  body[11].visibility = 0.2;
  assert.equal(streamFrame(body, left, [], [], 2000), null);
});
