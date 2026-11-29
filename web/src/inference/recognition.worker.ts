import * as ort from "onnxruntime-web/wasm";
import wasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import { WORD_JOINTS } from "../recognition/word-features";
import { STREAM_FEATURES, STREAM_WINDOW } from "../recognition/stream-features";
import { readSentenceManifest, sentenceText } from "./sentence-manifest";
import type { SentenceManifest, SentenceModelInfo } from "./sentence-manifest";

export type RecognitionRequest = { type: "load"; continuous: boolean }
  | { type: "predict"; id: number; views: Float32Array[]; review: boolean }
  | { type: "rolling"; id: number; view: Float32Array }
  | { type: "sentence"; id: number; input: Float32Array; mask: Int32Array }
  | { type: "sequence"; id: number; input: Float32Array };
export type RecognitionReply = {
  type: "ready"; words: string[]; sequenceLabels?: string[]; sequenceIssue?: string;
  sentenceModel?: SentenceModelInfo; sentenceIssue?: string;
}
  | { type: "result"; id: number; label: string | null; score: number; strong?: boolean; alternatives: string[] }
  | { type: "sentence"; id: number; text: string }
  | { type: "sequence"; id: number; classes: { index: number; score: number }[] }
  | { type: "error"; id?: number; message: string };

ort.env.wasm.wasmPaths = { wasm: new URL(wasmUrl, self.location.origin).href };
ort.env.wasm.numThreads = 1;
let wordLabels: Promise<string[]> | undefined;
let wasmWordModel: Promise<ort.InferenceSession> | undefined;
let sequence: { session: ort.InferenceSession; labels: string[] } | undefined;
let sentence: { session: ort.InferenceSession; manifest: SentenceManifest } | undefined;

async function loadSentence() {
  const response = await fetch("/models/gesturebridge-sentence.json");
  if (response.status === 404 || response.headers.get("content-type")?.includes("text/html")) return;
  if (!response.ok) throw new Error(`Sentence model metadata returned HTTP ${response.status}.`);
  const manifest = readSentenceManifest(await response.json());
  const session = await ort.InferenceSession.create(new URL("/models/gesturebridge-sentence.onnx", self.location.origin).href, {
    executionProviders: ["wasm"],
  });
  try {
    const blank = await decodeSentence(session, manifest,
      new Float32Array(manifest.frames * STREAM_FEATURES), new Int32Array(manifest.frames));
    if (blank) throw new Error("The sentence model emitted text on blank input.");
    sentence = { session, manifest };
  } catch (error) {
    await session.release();
    throw error;
  }
}

async function decodeSentence(session: ort.InferenceSession, manifest: SentenceManifest, input: Float32Array, mask: Int32Array) {
  const features = new ort.Tensor("float32", input, [1, manifest.frames, STREAM_FEATURES]);
  const frameMask = new ort.Tensor("int32", mask, [1, manifest.frames]);
  try {
    const outputs = await session.run({ features, frame_mask: frameMask });
    try {
      const { token_ids: tokens, confidence } = outputs;
      if (!tokens || (tokens.type !== "int32" && tokens.type !== "int64")
        || tokens.dims.length !== 2 || tokens.dims[0] !== 1 || tokens.dims[1] < 1 || tokens.dims[1] > 256
        || !confidence || confidence.type !== "float32" || confidence.dims.join() !== "1") {
        throw new Error("The sentence model returned incompatible outputs.");
      }
      const score = (confidence.data as Float32Array)[0];
      if (!Number.isFinite(score) || score < 0 || score > 1) throw new Error("The sentence model returned an invalid score.");
      const text = sentenceText(tokens.data as Int32Array | BigInt64Array, manifest);
      return score >= manifest.minimumConfidence ? text : "";
    } finally { Object.values(outputs).forEach(output => output.dispose()); }
  } finally {
    features.dispose();
    frameMask.dispose();
  }
}

async function loadSequence() {
  const response = await fetch("/models/gesturebridge-stream.json");
  if (response.status === 404 || response.headers.get("content-type")?.includes("text/html")) return;
  if (!response.ok) throw new Error(`Continuous model metadata returned HTTP ${response.status}.`);
  const { format, labels } = await response.json();
  if (format !== "gesturebridge-ctc-v1" || !Array.isArray(labels) || labels.length < 2 || labels[0] !== "<blank>"
    || labels.some((label: unknown) => typeof label !== "string" || !label.trim()) || new Set(labels).size !== labels.length) {
    throw new Error("Continuous model vocabulary or feature format is incompatible.");
  }
  const session = await ort.InferenceSession.create(new URL("/models/gesturebridge-stream.onnx", self.location.origin).href, {
    executionProviders: ["wasm"],
  });
  try {
    await decodeSequence(session, new Float32Array(STREAM_WINDOW * STREAM_FEATURES), labels.length);
    sequence = { session, labels };
  } catch (error) {
    await session.release();
    throw error;
  }
}

async function decodeSequence(session: ort.InferenceSession, input: Float32Array, count: number) {
  const features = new ort.Tensor("float32", input, [1, STREAM_WINDOW, STREAM_FEATURES]);
  try {
    const outputs = await session.run({ features });
    try {
      const logits = outputs.logits;
      if (!logits || logits.type !== "float32" || logits.dims.join() !== `1,${STREAM_WINDOW},${count}`) {
        throw new Error("Continuous ONNX model returned unexpected logits.");
      }
      const values = logits.data as Float32Array;
      if (!values.every(Number.isFinite)) throw new Error("Continuous ONNX model returned invalid scores.");
      return Array.from({ length: STREAM_WINDOW }, (_, step) => {
        const row = values.subarray(step * count, (step + 1) * count);
        let index = 0;
        for (let i = 1; i < row.length; i++) if (row[i] > row[index]) index = i;
        const sum = row.reduce((total, value) => total + Math.exp(value - row[index]), 0);
        return { index, score: 1 / sum };
      });
    } finally { Object.values(outputs).forEach(output => output.dispose()); }
  } finally { features.dispose(); }
}

function loadWordLabels() {
  wordLabels ??= (async () => {
    const response = await fetch("/models/gesturebridge-words.json");
    if (!response.ok) throw new Error("Live word model is missing. Run npm run setup.");
    const metadata = await response.json();
    if (!Array.isArray(metadata.classes) || metadata.classes.length !== 263
      || metadata.classes.some((label: unknown) => typeof label !== "string" || !label)) {
      throw new Error("The live word vocabulary is incompatible with this model.");
    }
    return metadata.classes as string[];
  })().catch(error => { wordLabels = undefined; throw error; });
  return wordLabels;
}

function loadWasmWordModel() {
  wasmWordModel ??= ort.InferenceSession.create(new URL("/models/gesturebridge-words.onnx", self.location.origin).href, {
    executionProviders: ["wasm"],
  }).catch(error => { wasmWordModel = undefined; throw error; });
  return wasmWordModel;
}

async function classify(labels: string[], view: Float32Array) {
  const session = await loadWasmWordModel();
  const frameCount = view.length / (2 * WORD_JOINTS);
  const tensor = new ort.Tensor("float32", view, [1, 2, frameCount, WORD_JOINTS]);
  try {
    const outputs = await session.run({ poses: tensor });
    try {
      const logits = outputs.logits.data as Float32Array;
      const peak = Math.max(...logits);
      const weights = Array.from(logits, value => Math.exp(value - peak));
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
  let label = "", score = -Infinity, runnerUp = -Infinity;
  for (const [candidate, value] of scores) {
    if (value > score) {
      label = candidate;
      runnerUp = score;
      score = value;
    } else if (value > runnerUp) runnerUp = value;
  }
  return { label, score, margin: score - runnerUp };
}

async function predictRolling(labels: string[], view: Float32Array) {
  const { label, score, margin } = ranking(await classify(labels, view));
  const strong = score >= 0.8 && margin >= 0.35;
  return { label: score >= 0.6 && margin >= 0.2 ? label : null, score, strong, alternatives: [] };
}

async function predict(labels: string[], views: Float32Array[], review: boolean) {
  const full = await classify(labels, views[0]);
  const first = ranking(full);
  if (!review && (first.score < 0.6 || first.margin < 0.15)) {
    return { label: null, score: first.score, alternatives: [] };
  }
  const middle = await classify(labels, views[1]);
  const second = ranking(middle);
  const combined = new Map([...full].map(([label, score]) => [label, (score + (middle.get(label) ?? 0)) / 2]));
  if (review) {
    const alternatives = [...combined].sort((a, b) => b[1] - a[1]).slice(0, 3).map(([label]) => label);
    return { label: null, score: 0, alternatives };
  }
  const accepted = ranking(combined);
  const agree = second.label === first.label;
  const strong = agree && first.score >= 0.6 && first.margin >= 0.15 && second.score >= 0.6 && second.margin >= 0.15
    && accepted.score >= 0.7 && accepted.margin >= 0.25;
  return { label: strong ? accepted.label : null, score: accepted.score, strong, alternatives: [] };
}

self.addEventListener("message", async ({ data }: MessageEvent<RecognitionRequest>) => {
  const reply = (message: RecognitionReply) => self.postMessage(message);
  try {
    const labels = await loadWordLabels();
    if (data.type === "load") {
      let sequenceIssue: string | undefined;
      let sentenceIssue: string | undefined;
      if (data.continuous) {
        try { await loadSentence(); }
        catch (error) { sentenceIssue = error instanceof Error ? error.message : String(error); }
        if (!sentence) {
          try { await loadSequence(); }
          catch (error) { sequenceIssue = error instanceof Error ? error.message : String(error); }
        }
      }
      const sentenceModel = sentence && { name: sentence.manifest.name, frames: sentence.manifest.frames };
      if (!sentence && !sequence) await loadWasmWordModel();
      reply({ type: "ready", words: [...new Set(labels)].sort(), sequenceLabels: sequence?.labels, sequenceIssue,
        sentenceModel, sentenceIssue });
    } else if (data.type === "sentence") {
      if (!sentence) throw new Error("The sentence ONNX model is unavailable.");
      reply({ type: "sentence", id: data.id, text: await decodeSentence(sentence.session, sentence.manifest, data.input, data.mask) });
    } else if (data.type === "sequence") {
      if (!sequence) throw new Error("Continuous ONNX model is unavailable.");
      reply({ type: "sequence", id: data.id, classes: await decodeSequence(sequence.session, data.input, sequence.labels.length) });
    } else {
      const result = data.type === "rolling"
        ? await predictRolling(labels, data.view)
        : await predict(labels, data.views, data.review);
      reply({ type: "result", id: data.id, ...result });
    }
  } catch (error) {
    reply({ type: "error", id: data.type === "load" ? undefined : data.id, message: (error as Error).message });
  }
});
