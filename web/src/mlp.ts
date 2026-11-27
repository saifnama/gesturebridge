// Tiny MLP forward pass; weights come from ml/train.py as JSON (no ONNX runtime needed).
export interface Layer { nin: number; nout: number; W: number[]; b: number[] }
export interface Model { labels: string[]; layers: Layer[] }
export interface Pred { label: string; conf: number; top: { label: string; p: number }[] }

export async function loadModel(url: string): Promise<Model | null> {
  try { const r = await fetch(url); return r.ok ? ((await r.json()) as Model) : null; } catch { return null; }
}

export function predict(m: Model, x: ArrayLike<number>): Pred {
  let a: ArrayLike<number> = x;
  m.layers.forEach((L, li) => {
    const y = new Float32Array(L.nout);
    for (let o = 0; o < L.nout; o++) {
      let s = L.b[o]; const off = o * L.nin;
      for (let i = 0; i < L.nin; i++) s += L.W[off + i] * a[i];
      y[o] = li < m.layers.length - 1 ? Math.max(0, s) : s;
    }
    a = y;
  });
  return fromLogits(m.labels, a);
}

export function fromLogits(labels: string[], z: ArrayLike<number>): Pred {
  const logits = Array.from(z), mx = Math.max(...logits);
  const e = logits.map((v) => Math.exp(v - mx)), sum = e.reduce((p, c) => p + c, 0);
  const top = e.map((v, i) => ({ label: labels[i], p: v / sum })).sort((p, q) => q.p - p.p).slice(0, 3);
  return { label: top[0].label, conf: top[0].p, top };
}
