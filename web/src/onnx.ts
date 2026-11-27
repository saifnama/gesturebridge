// Optional ONNX phrase model (ml/train_phrases_onnx.py). Runs on the WASM backend.
import * as ort from "onnxruntime-web/wasm";
import { Pred, fromLogits } from "./mlp";

ort.env.wasm.wasmPaths = "/ort/"; // files copied by `npm run setup`
ort.env.wasm.numThreads = 1;      // avoids needing cross-origin isolation

export interface OnnxModel { session: ort.InferenceSession; labels: string[] }

export async function loadOnnx(modelUrl: string, labelsUrl: string): Promise<OnnxModel | null> {
  try {
    const labels = (await (await fetch(labelsUrl)).json()) as string[];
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
