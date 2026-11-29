import { HandLandmarker } from "@mediapipe/tasks-vision";
import type { HandSlots, Landmark2D } from "./landmark-tracking";

const upperBody = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16]];
export const trackingColor = "#22c55e";
const handOutline = "#103820";
export function drawBody(ctx: CanvasRenderingContext2D, body: Landmark2D[] | undefined, width: number, height: number) {
  if (!body) return;
  ctx.strokeStyle = "#8dcbff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (const [a, b] of upperBody) {
    if ((body[a].visibility ?? 1) < 0.5 || (body[b].visibility ?? 1) < 0.5) continue;
    ctx.moveTo(body[a].x * width, body[a].y * height);
    ctx.lineTo(body[b].x * width, body[b].y * height);
  }
  ctx.stroke();
}

export function drawHands(ctx: CanvasRenderingContext2D, hands: HandSlots, width: number, height: number) {
  ctx.strokeStyle = handOutline;
  ctx.lineWidth = 3;
  ctx.beginPath();
  for (const hand of hands) if (hand) {
    for (const { start, end } of HandLandmarker.HAND_CONNECTIONS) {
      ctx.moveTo(hand[start].x * width, hand[start].y * height);
      ctx.lineTo(hand[end].x * width, hand[end].y * height);
    }
  }
  ctx.stroke();
  ctx.strokeStyle = trackingColor;
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = trackingColor;
  ctx.strokeStyle = handOutline;
  ctx.lineWidth = 1.25;
  ctx.beginPath();
  for (const hand of hands) for (const point of hand ?? []) {
    const x = point.x * width, y = point.y * height;
    ctx.moveTo(x + 3, y);
    ctx.arc(x, y, 3, 0, 2 * Math.PI);
  }
  ctx.fill();
  ctx.stroke();
}
