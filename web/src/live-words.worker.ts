import * as ort from "onnxruntime-web/wasm";
import { WORD_JOINTS } from "./live-words";

export type WordRequest = { type: "load" } | { type: "predict"; id: number; views: Float32Array[]; review: boolean };
export type WordReply = { type: "ready"; words: string[] }
  | { type: "result"; id: number; label: string | null; alternatives: string[] }
  | { type: "error"; id?: number; message: string };

ort.env.wasm.wasmPaths = new URL("/ort/", self.location.origin).href;
ort.env.wasm.numThreads = 1;
let model: Promise<{ session: ort.InferenceSession; labels: string[] }> | undefined;

function loadModel() {
  model ??= (async () => {
    const response = await fetch("/models/isl-words.json");
    if (!response.ok) throw new Error("Live word model is missing. Run npm run setup.");
    const metadata = await response.json();
    if (!Array.isArray(metadata.classes) || metadata.classes.length !== 263
      || metadata.classes.some((label: unknown) => typeof label !== "string" || !label)) {
      throw new Error("The live word vocabulary is incompatible with this model.");
    }
    const session = await ort.InferenceSession.create(new URL("/models/isl-live-stgcn.onnx", self.location.origin).href, {
      executionProviders: ["wasm"],
    });
    return { session, labels: metadata.classes as string[] };
  })().catch(error => { model = undefined; throw error; });
  return model;
}

async function classify(session: ort.InferenceSession, labels: string[], view: Float32Array) {
  const frameCount = view.length / (2 * WORD_JOINTS);
  const tensor = new ort.Tensor("float32", view, [1, 2, frameCount, WORD_JOINTS]);
  try {
    const outputs = await session.run({ poses: tensor });
    try {
      const logits = Array.from(outputs.logits.data as Float32Array);
      const peak = Math.max(...logits);
      const weights = logits.map(value => Math.exp(value - peak));
      const sum = weights.reduce((total, value) => total + value, 0);
      const scores = new Map<string, number>();
      labels.forEach((label, index) => scores.set(label, (scores.get(label) ?? 0) + weights[index] / sum));
      return scores;
    } finally {
      Object.values(outputs).forEach(output => output.dispose());
    }
  } finally {
    tensor.dispose();
  }
}

function ranking(scores: Map<string, number>) {
  const [first, second] = [...scores].sort((a, b) => b[1] - a[1]);
  return { label: first[0], score: first[1], margin: first[1] - second[1] };
}

async function predict(session: ort.InferenceSession, labels: string[], views: Float32Array[], review: boolean) {
  const full = await classify(session, labels, views[0]);
  const first = ranking(full);
  if (!review && (first.score < 0.6 || first.margin < 0.15)) return { label: null, alternatives: [] };
  const middle = await classify(session, labels, views[1]);
  const second = ranking(middle);
  const combined = new Map([...full].map(([label, score]) => [label, (score + (middle.get(label) ?? 0)) / 2]));
  if (review) {
    const alternatives = [...combined].sort((a, b) => b[1] - a[1]).slice(0, 3).map(([label]) => label);
    return { label: null, alternatives };
  }
  const accepted = ranking(combined);
  const agreed = second.label === first.label && second.score >= 0.6 && second.margin >= 0.15;
  return { label: agreed && accepted.score >= 0.7 && accepted.margin >= 0.25 ? accepted.label : null, alternatives: [] };
}

self.addEventListener("message", async ({ data }: MessageEvent<WordRequest>) => {
  const reply = (message: WordReply) => self.postMessage(message);
  try {
    const { session, labels } = await loadModel();
    if (data.type === "load") reply({ type: "ready", words: [...new Set(labels)].sort() });
    else reply({ type: "result", id: data.id, ...await predict(session, labels, data.views, data.review) });
  } catch (error) {
    reply({ type: "error", id: data.type === "predict" ? data.id : undefined, message: (error as Error).message });
  }
});
