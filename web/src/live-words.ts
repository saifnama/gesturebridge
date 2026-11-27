export interface Landmark2D { x: number; y: number; visibility?: number }
interface WordFrame { time: number; points: Float32Array; motion: Float32Array; hands: number }

const bodyJoints = [0, 2, 5, 11, 12, 13, 14];
const handJoints = [0, 4, 5, 8, 9, 12, 13, 16, 17, 20];
export const WORD_JOINTS = 27;
const finishPauseMs = 360;
const trackingGapMs = 260;
const leadInMs = 300;
const maxSignMs = 3000;

export function wordFrame(body: Landmark2D[], hands: Landmark2D[][], time: number): WordFrame | null {
  if (body.length !== 33 || !hands.length || [0, 11, 12].some(i => (body[i].visibility ?? 1) < 0.5)) return null;
  const leftShoulder = body[11], rightShoulder = body[12];
  const scale = Math.hypot(leftShoulder.x - rightShoulder.x, leftShoulder.y - rightShoulder.y);
  if (scale < 0.08) return null;
  const centerX = (leftShoulder.x + rightShoulder.x) / 2;
  const centerY = (leftShoulder.y + rightShoulder.y) / 2;

  const distance = (hand: Landmark2D[], wrist: number) => Math.hypot(hand[0].x - body[wrist].x, hand[0].y - body[wrist].y);
  const [first, second] = hands;
  const firstIsLeft = second
    ? distance(first, 15) + distance(second, 16) <= distance(first, 16) + distance(second, 15)
    : distance(first, 15) <= distance(first, 16);
  const slots = firstIsLeft ? [first, second] : [second, first];
  const points = new Float32Array(54);
  const motion = new Float32Array(40);
  bodyJoints.forEach((index, joint) => {
    points[joint * 2] = body[index].x;
    points[joint * 2 + 1] = body[index].y;
  });
  slots.forEach((hand, slot) => hand?.length === 21 && handJoints.forEach((index, joint) => {
    const { x, y } = hand[index];
    const offset = (slot * 10 + joint) * 2;
    points[14 + offset] = x;
    points[15 + offset] = y;
    motion[offset] = (x - centerX) / scale;
    motion[offset + 1] = (y - centerY) / scale;
  }));
  if (!points.every(Number.isFinite) || !motion.every(Number.isFinite)) return null;
  return { time, points, motion, hands: Number(Boolean(slots[0])) + 2 * Number(Boolean(slots[1])) };
}

export function wordTensor(frames: WordFrame[], framesPerSecond: number): Float32Array {
  const duration = frames[frames.length - 1].time - frames[0].time;
  const sampleCount = Math.max(2, Math.round(duration * framesPerSecond / 1000) + 1);
  const joints = WORD_JOINTS;
  let centerX = 0, centerY = 0, scale = 0;
  for (const { points } of frames) {
    centerX += (points[6] + points[8]) / 2;
    centerY += (points[7] + points[9]) / 2;
    scale += Math.hypot(points[6] - points[8], points[7] - points[9]);
  }
  centerX /= frames.length;
  centerY /= frames.length;
  scale /= frames.length;
  const output = new Float32Array(2 * sampleCount * joints);
  let index = 0;
  for (let sample = 0; sample < sampleCount; sample++) {
    const time = frames[0].time + duration * sample / (sampleCount - 1);
    while (index + 1 < frames.length && time - frames[index].time > frames[index + 1].time - time) index++;
    const { points } = frames[index];
    for (let joint = 0; joint < joints; joint++) {
      output[sample * joints + joint] = (points[joint * 2] - centerX) / scale;
      output[(sample + sampleCount) * joints + joint] = (points[joint * 2 + 1] - centerY) / scale;
    }
  }
  return output;
}

function hasMotion(previous: WordFrame, current: WordFrame): boolean {
  const visible = previous.hands & current.hands;
  const threshold = Math.max(0.025, 0.0008 * (current.time - previous.time));
  for (let slot = 0; slot < 2; slot++) {
    if (!(visible & (1 << slot))) continue;
    let distance = 0;
    for (let i = slot * 20; i < (slot + 1) * 20; i += 2) {
      distance += Math.hypot(current.motion[i] - previous.motion[i], current.motion[i + 1] - previous.motion[i + 1]);
    }
    if (distance / 10 >= threshold) return true;
  }
  return false;
}

export class SignMotion {
  private recent: WordFrame[] = [];
  private clip: WordFrame[] = [];
  private onset = 0;
  private lastMotion = 0;
  private motionFrames = 0;
  private waitForPause = false;

  get signing() { return this.clip.length > 0; }

  observe(frame: WordFrame | null, now: number): WordFrame[] | null {
    const previous = this.recent[this.recent.length - 1];
    const lostTracking = previous && now - previous.time >= trackingGapMs;
    if (lostTracking) this.recent = [];
    const moving = Boolean(frame && previous && !lostTracking && hasMotion(previous, frame));
    const finished = this.signing && (lostTracking || (!moving && now - this.lastMotion >= finishPauseMs));
    const completed = finished ? this.finish() : null;
    if (!frame) {
      if (lostTracking || now - this.lastMotion >= finishPauseMs) this.waitForPause = false;
      return completed;
    }

    this.recent.push(frame);
    while (this.recent.length > 1 && now - this.recent[0].time > leadInMs) this.recent.shift();
    if (moving) {
      if (!this.signing && !this.waitForPause) {
        this.clip = this.recent.slice();
        this.onset = now;
        this.motionFrames = 0;
      }
      this.lastMotion = now;
      this.motionFrames++;
    } else if (now - this.lastMotion >= finishPauseMs) {
      this.waitForPause = false;
    }
    if (this.signing && this.clip[this.clip.length - 1] !== frame) this.clip.push(frame);
    if (this.signing && now - this.onset > maxSignMs) {
      this.clip = [];
      this.waitForPause = true;
    }
    return completed;
  }

  private finish(): WordFrame[] | null {
    const clip = this.clip;
    this.clip = [];
    const duration = clip[clip.length - 1]?.time - clip[0]?.time;
    return clip.length >= 6 && duration >= 260 && this.motionFrames >= 3 ? clip : null;
  }
}
