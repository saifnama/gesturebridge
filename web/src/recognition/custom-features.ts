// MUST stay identical to ml/features.py. All points are in pixel units: (x*W, y*H, z*W).
export interface Pt { x: number; y: number; z: number }
export interface Hands { left: Pt[] | null; right: Pt[] | null }
export const T = 16;          // frames per phrase sample
export const FRAME_DIM = 144; // 63 + 63 + 18
export const LETTER_DIM = 128;

/** Letters: 128 values = left 63 + right 63 + 2 presence flags. Pose-free. */
export function letterVec(h: Hands): Float32Array | null {
  const pts = [...(h.left ?? []), ...(h.right ?? [])];
  if (!pts.length) return null;
  let cx = 0, cy = 0, cz = 0;
  for (const p of pts) { cx += p.x; cy += p.y; cz += p.z; }
  cx /= pts.length; cy /= pts.length; cz /= pts.length;
  let s = 0;
  for (const p of pts) s = Math.max(s, Math.hypot(p.x - cx, p.y - cy, p.z - cz));
  if (s < 1e-6) s = 1;
  const v = new Float32Array(LETTER_DIM);
  const put = (hand: Pt[] | null, off: number) => hand?.forEach((p, i) => {
    v[off + i * 3] = (p.x - cx) / s; v[off + i * 3 + 1] = (p.y - cy) / s; v[off + i * 3 + 2] = (p.z - cz) / s;
  });
  put(h.left, 0); put(h.right, 63);
  v[126] = h.left ? 1 : 0; v[127] = h.right ? 1 : 0;
  return v;
}

/** Phrases, one frame: 144 values. p6 = pose landmarks 11..16 (shoulders, elbows, wrists). */
export function frameVec(h: Hands, p6: Pt[]): Float32Array | null {
  const a = p6[0], b = p6[1];
  const s = Math.hypot(a.x - b.x, a.y - b.y);
  if (s < 1e-6) return null;
  const cx = (a.x + b.x) / 2, cy = (a.y + b.y) / 2, cz = (a.z + b.z) / 2;
  const v = new Float32Array(FRAME_DIM);
  const put = (pts: Pt[] | null, off: number) => pts?.forEach((p, i) => {
    v[off + i * 3] = (p.x - cx) / s; v[off + i * 3 + 1] = (p.y - cy) / s; v[off + i * 3 + 2] = (p.z - cz) / s;
  });
  put(h.left, 0); put(h.right, 63); put(p6, 126);
  return v;
}

/** Uniformly pick T frames over the segment (index based) and concatenate: T*144 values. */
export function resample(frames: Float32Array[]): Float32Array {
  const n = frames.length, out = new Float32Array(T * FRAME_DIM);
  for (let i = 0; i < T; i++) out.set(frames[Math.floor((i * (n - 1)) / (T - 1) + 0.5)], i * FRAME_DIM);
  return out;
}
