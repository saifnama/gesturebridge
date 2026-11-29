import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import { Pred, fromLogits } from "./mlp";

ort.env.wasm.wasmPaths = { wasm: new URL(wasmUrl, window.location.origin).href };
ort.env.wasm.numThreads = 1;      // avoids needing cross-origin isolation

interface OnnxModel { session: ort.InferenceSession; labels: string[] }

export async function loadOnnx(modelUrl: string, labelsUrl: string): Promise<OnnxModel | null> {
  try {
    const response = await fetch(labelsUrl);
    if (!response.ok) return null;
    const labels: unknown = await response.json();
    if (!Array.isArray(labels) || !labels.length ||
        !labels.every((label: unknown) => typeof label === "string" && label.trim())) return null;
    const session = await ort.InferenceSession.create(modelUrl, { executionProviders: ["wasm"] });
    return { session, labels };
  } catch { return null; }   // missing files (dev server returns index.html) end up here
}

export async function predictOnnx(m: OnnxModel, x: Float32Array): Promise<Pred> {
  const input = new ort.Tensor("float32", x, [1, 16, 144]);
  try {
    const out = await m.session.run({ x: input });
    try { return fromLogits(m.labels, out.logits.data as Float32Array); }
    finally { Object.values(out).forEach(output => output.dispose()); }
  } finally { input.dispose(); }
}
