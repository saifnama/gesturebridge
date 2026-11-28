import { test } from "node:test";
import assert from "node:assert/strict";
import { exposureGain, FrameBudget, trackingSize } from "../src/camera/frame-input.ts";

test("low-light gain is bounded and does not flicker around the entry threshold", () => {
  assert.equal(exposureGain(100, 1), 1);
  assert.equal(exposureGain(60, 1), 1);
  assert.ok(exposureGain(60, 2) > 1);
  assert.equal(exposureGain(74, 2), 1);
  assert.equal(exposureGain(0, 1), 3);
});

test("detector input preserves both portrait and landscape framing", () => {
  assert.deepEqual(trackingSize(1280, 720), [640, 360]);
  assert.deepEqual(trackingSize(1080, 1920), [360, 640]);
  assert.deepEqual(trackingSize(320, 240), [320, 240]);
});

test("the frame budget samples a fast feed and backs off for expensive tracking", () => {
  const budget = new FrameBudget();
  let processed = 0;
  for (let frame = 0; frame < 60; frame++) {
    if (budget.ready(frame * 1000 / 60)) {
      budget.measure(6);
      processed++;
    }
  }
  assert.ok(processed >= 22 && processed <= 25);
  const normal = processed;
  budget.reset();
  processed = 0;
  for (let frame = 0; frame < 60; frame++) {
    if (budget.ready(frame * 1000 / 60)) {
      budget.measure(90);
      processed++;
    }
  }
  assert.ok(processed > 6 && processed <= normal / 2);
});
