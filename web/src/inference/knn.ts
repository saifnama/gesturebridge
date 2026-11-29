import type { Pred } from "./mlp.ts";

export interface Knn { X: Float32Array[]; y: string[]; thr: number; k: number }
const d2 = (a: Float32Array, b: Float32Array) => { let s = 0; for (let i = 0; i < a.length; i++) { const t = a[i] - b[i]; s += t * t; } return s; };

/** rejectFactor: a frame whose nearest sample is farther than rejectFactor x (median gap between classes) is treated as "no match". */
export function buildKnn(rows: { label: string; v: number[] }[], rejectFactor = 1, k = 5): Knn | null {
  if (rows.length < 2) return null;
  const X = rows.map((r) => Float32Array.from(r.v)), y = rows.map((r) => r.label);
  let thr = Infinity;
  if (new Set(y).size > 1) {
    const step = Math.max(1, Math.floor(X.length / 400)), gaps: number[] = [];
    for (let i = 0; i < X.length; i += step) {
      let best = Infinity;
      for (let j = 0; j < X.length; j++) if (y[j] !== y[i]) best = Math.min(best, d2(X[i], X[j]));
      gaps.push(Math.sqrt(best));
    }
    gaps.sort((p, q) => p - q);
    thr = gaps[Math.floor(gaps.length / 2)] * rejectFactor;
  }
  return { X, y, thr, k };
}

export function predictKnn(m: Knn, x: Float32Array): Pred {
  const count = Math.min(m.k, m.X.length);
  const distances = new Float64Array(count).fill(Infinity);
  const indices = new Uint32Array(count);
  for (let i = 0; i < m.X.length; i++) {
    const distance = d2(m.X[i], x);
    let position = count - 1;
    if (distance >= distances[position]) continue;
    // Keep the original sample order when distances tie.
    while (position > 0 && distance < distances[position - 1]) {
      distances[position] = distances[position - 1];
      indices[position] = indices[position - 1];
      position--;
    }
    distances[position] = distance;
    indices[position] = i;
  }
  if (Math.sqrt(distances[0]) > m.thr) return { label: "_idle", conf: 1, top: [{ label: "(no match)", p: 1 }] };
  const scores = new Map<string, number>();
  let total = 0;
  for (let i = 0; i < count; i++) {
    const label = m.y[indices[i]];
    const weight = 1 / (Math.sqrt(distances[i]) + 1e-6);
    scores.set(label, (scores.get(label) ?? 0) + weight);
    total += weight;
  }
  const top = Array.from(scores, ([label, score]) => ({ label, p: score / total }))
    .sort((a, b) => b.p - a.p).slice(0, 3);
  return { label: top[0].label, conf: top[0].p, top };
}
