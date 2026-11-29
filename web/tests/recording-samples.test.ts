import assert from "node:assert/strict";
import { test } from "node:test";
import { buildKnn, predictKnn } from "../src/inference/knn.ts";
import { loadModel, predict } from "../src/inference/mlp.ts";
import { FRAME_DIM, LETTER_DIM, T } from "../src/recognition/custom-features.ts";
import { readRecordedSamples } from "../src/recognition/recording-samples.ts";

test("recognizes export files with both sample types or one sample type", () => {
  const letters = [{ label: "A", v: Array<number>(LETTER_DIM).fill(0) }];
  const phrases = [{ label: "Thank you", v: Array<number>(T * FRAME_DIM).fill(0) }];
  assert.deepEqual(readRecordedSamples({ letters, phrases }), { letters, phrases });
  assert.deepEqual(readRecordedSamples({ phrases }), { letters: [], phrases });
});

test("rejects malformed samples and feature vectors of the wrong size", () => {
  const letters = [{ label: "A", v: Array<number>(LETTER_DIM).fill(0) }];
  assert.throws(() => readRecordedSamples({ letters, phrases: [null] }));
  assert.throws(() => readRecordedSamples({ phrases: { label: "Hello" } }));
  assert.throws(() => readRecordedSamples({ letters: [{ label: "A", v: [1] }] }));
  assert.throws(() => readRecordedSamples(null));
});

test("rejects invalid labels and numbers that overflow model inputs", () => {
  const finite = Array<number>(LETTER_DIM).fill(0);
  const overflow = Array<number>(LETTER_DIM).fill(1e99);
  assert.throws(() => readRecordedSamples({ letters: [{ label: " ", v: finite }] }));
  assert.throws(() => readRecordedSamples({ letters: [{ label: "A", v: overflow }] }));
});

test("keeps recording labels distinct from object property names", () => {
  const v = Array<number>(LETTER_DIM).fill(0);
  const { letters } = readRecordedSamples({
    letters: [{ label: "toString", v }, { label: "A", v: v.map(() => 1) }],
  });
  const classifier = buildKnn(letters);
  assert.ok(classifier);
  const result = predictKnn(classifier, Float32Array.from(v));
  assert.equal(result.label, "toString");
  assert.ok(result.conf > 0.99);
});

test("keeping only the nearest samples preserves tie order and rejection", () => {
  const classifier = buildKnn([
    { label: "A", v: [-1] },
    { label: "B", v: [1] },
    { label: "C", v: [1] },
    { label: "C", v: [1] },
  ], 1, 2);
  assert.ok(classifier);
  classifier.thr = 2;
  assert.deepEqual(predictKnn(classifier, Float32Array.of(0)), {
    label: "A", conf: 0.5, top: [{ label: "A", p: 0.5 }, { label: "B", p: 0.5 }],
  });
  assert.equal(predictKnn(classifier, Float32Array.of(100)).label, "_idle");
});

test("custom model loading rejects malformed weights and mismatched input sizes", async context => {
  const layer = { nin: 2, nout: 2, W: [1, 0, 0, 1], b: [0, 0] };
  let payload = { labels: ["A", "B"], layers: [layer] };
  context.mock.method(globalThis, "fetch", async () => Response.json(payload));
  const model = await loadModel("/test-model.json", 2);
  assert.ok(model);
  assert.equal(predict(model, [0, 1]).label, "B");
  assert.equal(await loadModel("/test-model.json", 3), null);
  payload = { ...payload, layers: [{ ...layer, W: [1, 0] }] };
  assert.equal(await loadModel("/test-model.json", 2), null);
});
