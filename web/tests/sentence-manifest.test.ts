import { test } from "node:test";
import assert from "node:assert/strict";
import { readSentenceManifest, sentenceText } from "../src/inference/sentence-manifest.ts";
import { SentenceTurn, STREAM_FEATURES } from "../src/recognition/stream-features.ts";

const manifestValue = {
  format: "gesturebridge-sentence-v1",
  name: "Test model",
  frames: 120,
  pieces: ["", "I", " need", " help", "."],
  endToken: 0,
  minimumConfidence: 0.7,
};
const model = readSentenceManifest(manifestValue);

test("sentence tokens preserve spacing and stop at the end token", () => {
  assert.equal(sentenceText([1n, 2n, 3n, 4n, 0n, 9n], model), "I need help.");
  assert.equal(sentenceText([0], model), "");
  assert.throws(() => sentenceText([99], model), /unknown token/);
  assert.throws(() => readSentenceManifest({ ...manifestValue, minimumConfidence: NaN }), /incompatible/);
});

test("sentence turns emit a draft before the pause and a final request once", () => {
  const turn = new SentenceTurn(model.frames);
  const sample = (time: number) => ({ time, features: new Float32Array(STREAM_FEATURES).fill(1) });
  for (let time = 0; time <= 450; time += 50) turn.observe(sample(time), false, time);
  assert.equal(turn.take(450), undefined);
  for (let time = 500; time <= 1000; time += 50) turn.observe(sample(time), true, time);
  const preview = turn.take(1000);
  assert.ok(preview);
  assert.equal(preview.final, false);
  assert.equal(preview.mask[0], 1);
  assert.equal(preview.mask[119], 0);
  assert.equal(preview.input[0], 1);
  assert.equal(turn.take(1010), undefined);
  turn.observe(sample(1300), false, 1300);
  const final = turn.take(2250);
  assert.ok(final);
  assert.equal(final.final, true);
  assert.equal(final.mask[10], 0);
  assert.equal(final.mask[12], 1);
  assert.equal(turn.take(3000), undefined);
});

test("sentence turns stay bounded while signing continues", () => {
  const turn = new SentenceTurn(32);
  const features = new Float32Array(STREAM_FEATURES).fill(2);
  for (let time = 0; time <= 2400; time += 50) turn.observe({ time, features }, true, time);
  const final = turn.take(2400);
  assert.ok(final);
  assert.equal(final.final, true);
  assert.equal(final.input.length, 32 * STREAM_FEATURES);
  assert.equal(final.mask.filter(Boolean).length, 32);
  assert.equal(turn.take(2450), undefined);
});
