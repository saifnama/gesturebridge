type Point = { x: number; y: number; z: number; visibility?: number };
export type StreamFrame = { time: number; features: Float32Array };

export const STREAM_INTERVAL_MS = 1000 / 15;
export const STREAM_WINDOW = 32;
export const STREAM_CONTEXT = 4;
export const FACE_POINTS = [33, 133, 159, 145, 362, 263, 386, 374, 70, 105, 300, 334, 1, 61, 291, 13, 14, 152, 234, 454];
export const STREAM_FEATURES = (33 + 21 + 21 + FACE_POINTS.length) * 4;

export function streamFrame(body: Point[], left: Point[], right: Point[], face: Point[], time: number): StreamFrame | null {
  const a = body[11], b = body[12];
  if (!a || !b || (a.visibility ?? 1) < 0.5 || (b.visibility ?? 1) < 0.5) return null;
  const centerX = (a.x + b.x) / 2, centerY = (a.y + b.y) / 2;
  const scale = Math.hypot(a.x - b.x, a.y - b.y);
  if (scale < 0.06 || !Number.isFinite(scale)) return null;
  const features = new Float32Array(STREAM_FEATURES);
  let offset = 0;
  const add = (point: Point | undefined, depthOrigin: number, visibility: number) => {
    if (point && [point.x, point.y, point.z, depthOrigin].every(Number.isFinite)) {
      features.set([(point.x - centerX) / scale, (point.y - centerY) / scale,
        (point.z - depthOrigin) / scale, visibility], offset);
    }
    offset += 4;
  };
  for (let i = 0; i < 33; i++) add(body[i], (a.z + b.z) / 2, body[i]?.visibility ?? 1);
  for (const hand of [left, right]) for (let i = 0; i < 21; i++) add(hand[i], hand[0]?.z ?? 0, 1);
  for (const i of FACE_POINTS) add(face[i], face[1]?.z ?? 0, 1);
  return { features, time };
}

/** Align all overlapping windows to one clock and mask tracking gaps with zeros. */
export function streamTensor(frames: StreamFrame[], end: number) {
  const input = new Float32Array(STREAM_WINDOW * STREAM_FEATURES);
  const start = end - (STREAM_WINDOW - 1) * STREAM_INTERVAL_MS;
  let index = 0;
  for (let step = 0; step < STREAM_WINDOW && index < frames.length; step++) {
    const at = start + step * STREAM_INTERVAL_MS;
    while (index + 1 < frames.length && Math.abs(frames[index + 1].time - at) < Math.abs(frames[index].time - at)) index++;
    if (Math.abs(frames[index].time - at) <= 100) input.set(frames[index].features, step * STREAM_FEATURES);
  }
  return input;
}

const idleMs = 1150;
const previewIntervalMs = 450;
const minimumActivityMs = 400;

export class SentenceTurn {
  private frames: StreamFrame[] = [];
  private start = -Infinity;
  private lastMotion = -Infinity;
  private nextPreview = -Infinity;

  private readonly capacity: number;

  constructor(capacity: number) { this.capacity = capacity; }

  observe(frame: StreamFrame | null, moving: boolean, now: number) {
    if (this.start === -Infinity) {
      if (!frame || !moving) return;
      this.start = frame.time;
    }
    if (frame && now - this.start <= (this.capacity - 1) * STREAM_INTERVAL_MS + 100) {
      const latest = this.frames[this.frames.length - 1];
      if (!latest || frame.time - latest.time >= STREAM_INTERVAL_MS / 2) this.frames.push(frame);
    }
    if (moving && frame) this.lastMotion = now;
  }

  take(now: number) {
    if (!this.frames.length) return;
    const duration = now - this.start;
    const final = now - this.lastMotion >= idleMs || duration >= this.capacity * STREAM_INTERVAL_MS;
    if (!final && (now < this.nextPreview || duration < minimumActivityMs)) return;

    const frames = this.frames;
    const start = this.start;
    const input = new Float32Array(this.capacity * STREAM_FEATURES);
    const mask = new Int32Array(this.capacity);
    let frameIndex = 0;
    for (let i = 0; i < this.capacity; i++) {
      const at = start + i * STREAM_INTERVAL_MS;
      if (at > frames[frames.length - 1].time) break;
      while (frameIndex + 1 < frames.length && Math.abs(frames[frameIndex + 1].time - at) < Math.abs(frames[frameIndex].time - at)) {
        frameIndex++;
      }
      if (Math.abs(frames[frameIndex].time - at) <= STREAM_INTERVAL_MS) {
        input.set(frames[frameIndex].features, i * STREAM_FEATURES);
        mask[i] = 1;
      }
    }
    if (final) {
      this.frames = [];
      this.start = this.lastMotion = this.nextPreview = -Infinity;
    } else this.nextPreview = now + previewIntervalMs;

    if (mask.reduce((total, bit) => total + bit, 0) < 6) return;
    return { input, mask, final };
  }
}
