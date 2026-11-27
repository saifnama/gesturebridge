import assert from 'node:assert/strict';
import { test } from 'node:test';
import { SignMotion, wordFrame, wordTensor } from '../src/live-words.ts';

const pose = Array.from({ length: 33 }, () => ({ x: 0.5, y: 0.45, visibility: 1 }));
pose[11] = { x: 0.3, y: 0.4 };
pose[12] = { x: 0.7, y: 0.4 };
pose[15] = { x: 0.25, y: 0.55 };
pose[16] = { x: 0.75, y: 0.55 };
const hand = (x, y) => Array.from({ length: 21 }, (_, i) => ({ x: x + i * 0.001, y }));

test('word features preserve anatomical slots and the checkpoint tensor layout', () => {
  const left = hand(0.25, 0.55), right = hand(0.75, 0.7);
  const frames = [wordFrame(pose, [right, left], 50), wordFrame(pose, [left, right], 100)];
  assert.deepEqual(frames[0].points, frames[1].points);
  const tensor = wordTensor(frames, 15);
  assert.equal(tensor.length, 2 * 2 * 27);
  assert.ok(Math.abs(tensor[7] - (-0.625)) < 1e-5);
  assert.ok(Math.abs(tensor[17] - 0.625) < 1e-5);
  assert.ok(Math.abs(tensor[2 * 27 + 17] - 0.75) < 1e-5);
});

test('each motion burst commits once after a pause and idle tracking never commits', () => {
  const motion = new SignMotion();
  const clips = [];
  for (let time = 0; time <= 2300; time += 50) {
    const first = Math.min(1, Math.max(0, (time - 150) / 400));
    const second = Math.min(1, Math.max(0, (time - 1200) / 400));
    const x = 0.25 + 0.13 * (first - second);
    const clip = motion.observe(wordFrame(pose, [hand(x, 0.55)], time), time);
    if (clip) clips.push({ clip, time });
  }
  assert.deepEqual(clips.map(({ time }) => time), [950, 2000]);
  assert.ok(clips.every(({ clip }) => clip.length >= 7));
  assert.ok(clips.every(({ clip }) => wordTensor(clip, 15).length < 2 * 120 * 27));
});

test('tracking loss ends a valid sign, while a brief false detection stays silent', () => {
  const motion = new SignMotion();
  motion.observe(wordFrame(pose, [hand(0.25, 0.55)], 0), 0);
  motion.observe(wordFrame(pose, [hand(0.3, 0.55)], 50), 50);
  assert.equal(motion.observe(null, 350), null);
  for (let time = 500; time <= 900; time += 50) {
    assert.equal(motion.observe(wordFrame(pose, [hand(0.25, 0.55 - (time - 500) * 0.00035)], time), time), null);
  }
  assert.equal(motion.observe(null, 1000), null);
  assert.equal(motion.observe(null, 1100), null);
  assert.ok(motion.observe(null, 1200));
  assert.equal(motion.observe(null, 1250), null);
});
