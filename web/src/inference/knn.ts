// "Train now": instant in-browser matcher built from the user's own recordings (nearest neighbours, no Python).
import { Pred } from "./mlp";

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
  const ds = m.X.map((s, i) => ({ d: Math.sqrt(d2(s, x)), l: m.y[i] })).sort((p, q) => p.d - q.d);
  if (ds[0].d > m.thr) return { label: "_idle", conf: 1, top: [{ label: "(no match)", p: 1 }] };
  const score: Record<string, number> = {}; let tot = 0;
  for (const n of ds.slice(0, m.k)) { const w = 1 / (n.d + 1e-6); score[n.l] = (score[n.l] || 0) + w; tot += w; }
  const top = Object.entries(score).map(([label, s]) => ({ label, p: s / tot })).sort((p, q) => q.p - p.p).slice(0, 3);
  return { label: top[0].label, conf: top[0].p, top };
}
