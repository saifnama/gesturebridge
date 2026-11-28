import assert from "node:assert/strict";
import { test } from "node:test";
import { HandOverlay, usableHand } from "../src/camera/landmark-tracking.ts";

const keypoints = (x = 0.45) =>
  Array.from({ length: 21 }, (_, index) => ({ x: x + index * 0.004, y: 0.4, z: 0 }));

test("tracking excludes non-finite and mostly cropped hands", () => {
  const good = keypoints();
  assert.equal(usableHand(good), good);
  assert.equal(usableHand(keypoints(0.98)), undefined);
  assert.equal(usableHand(keypoints().map(point => ({ ...point, x: 0.5 }))), undefined);
  assert.equal(usableHand(good.slice(1)), undefined);
  good[2].z = NaN;
  assert.equal(usableHand(good), undefined);
});

test("overlay smooths small shifts and moves promptly when a hand moves quickly", () => {
  const overlay = new HandOverlay();
  const first = keypoints();
  overlay.update([first, undefined], 0);
  const slightMovement = keypoints(0.454);
  const [smoothed] = overlay.update([slightMovement, undefined], 42);
  assert.ok(smoothed);
  assert.ok(smoothed[0].x > first[0].x && smoothed[0].x < slightMovement[0].x);
  const fastMovement = keypoints(0.74);
  const [fast] = overlay.update([fastMovement, undefined], 84);
  assert.ok(fast);
  assert.deepEqual(fast.map(point => point.x), fastMovement.map(point => point.x));
});

test("overlay clears each missing hand immediately and does not reuse stale points", () => {
  const overlay = new HandOverlay();
  const left = keypoints(0.2), right = keypoints(0.65);
  overlay.update([left, right], 20);
  const [missing, visible] = overlay.update([undefined, right], 60);
  assert.equal(missing, undefined);
  assert.ok(visible);
  assert.equal(visible.length, right.length);
  assert.equal(overlay.update([left, right], 100)[0], left);
  const current = keypoints(0.205);
  assert.equal(overlay.update([current, right], 400)[0], current);
});
