import assert from 'node:assert/strict';
import { test } from 'node:test';
import { LetterHold } from '../src/recognition/letter-hold.ts';

test('a held letter survives one uncertain frame and confirms on a slower camera', () => {
  const hold = new LetterHold();
  const samples = [[0, 'A'], [100, 'A'], [180, null], [260, 'A']] as const;
  for (const [time, label] of samples) assert.equal(hold.update(label, time), false);
  assert.equal(hold.update('A', 340), true);
});

test('competing letters and long camera gaps cannot complete an old hold', () => {
  const hold = new LetterHold();
  const samples = [[0, 'A'], [100, 'A'], [200, 'A'], [260, 'B'], [310, 'A'], [400, 'A'], [800, 'A']] as const;
  for (const [time, label] of samples) assert.equal(hold.update(label, time), false);
});

test('a higher frame rate does not discard the beginning of a stable hold', () => {
  const hold = new LetterHold();
  for (let time = 0; time < 300; time += 16) assert.equal(hold.update('A', time), false);
  assert.equal(hold.update('A', 304), true);
});
