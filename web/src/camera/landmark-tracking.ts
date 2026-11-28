export interface Landmark2D { x: number; y: number; visibility?: number }
export type HandSlots<Point extends Landmark2D = Landmark2D> =
  [left: Point[] | undefined, right: Point[] | undefined];

/** Drop corrupt or mostly cropped hand detections before using them as evidence. */
export function usableHand<Point extends Landmark2D & { z?: number }>(points: Point[] | undefined): Point[] | undefined {
  if (points?.length !== 21) return;
  let inFrame = 0;
  for (const { x, y, z } of points) {
    if (!Number.isFinite(x) || !Number.isFinite(y) || (z !== undefined && !Number.isFinite(z))) return;
    if (x >= 0 && x <= 1 && y >= 0 && y <= 1) inFrame++;
  }
  const wrist = points[0], knuckle = points[9];
  if (inFrame < 15 || Math.hypot(wrist.x - knuckle.x, wrist.y - knuckle.y) < 0.012) return;
  return points;
}

type OverlaySample = { points: Landmark2D[]; time: number };

/** Stabilize the overlay during holds while keeping fast movements responsive. */
export class HandOverlay {
  private previous: [OverlaySample | undefined, OverlaySample | undefined] = [undefined, undefined];

  update(hands: HandSlots, time: number): HandSlots {
    return [this.drawSlot(0, hands[0], time), this.drawSlot(1, hands[1], time)];
  }

  reset() {
    this.previous = [undefined, undefined];
  }

  private drawSlot(slot: 0 | 1, current: Landmark2D[] | undefined, time: number): Landmark2D[] | undefined {
    if (!current) {
      this.previous[slot] = undefined;
      return;
    }
    const last = this.previous[slot];
    let points = current;
    if (last && time > last.time && time - last.time < 145) {
      const palm = Math.hypot(current[0].x - current[9].x, current[0].y - current[9].y);
      const base = 0.45 + (time - last.time) / 250;
      points = current.map((point, index) => {
        const previous = last.points[index];
        const distance = Math.hypot(point.x - previous.x, point.y - previous.y);
        const weight = Math.min(1, base + distance / Math.max(0.02, palm * 0.45));
        return {
          x: previous.x + (point.x - previous.x) * weight,
          y: previous.y + (point.y - previous.y) * weight,
        };
      });
    }
    this.previous[slot] = { points, time };
    return points;
  }
}
