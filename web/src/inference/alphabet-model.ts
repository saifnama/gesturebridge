import { predict } from "./mlp";
import type { Layer, Model } from "./mlp";
import type { Pt } from "../recognition/custom-features";

const alphabet = /^[A-Z]$/;
const dimensions = [[156, 512], [512, 256], [256, 128], [128, 35]] as const;
type Example = { label: string; features: number[] };
export type PretrainedAlphabet = { model: Model; examples: Example[] };

export async function loadPretrainedLetters(): Promise<PretrainedAlphabet> {
  const [metadata, weights, references] = await Promise.all([
    fetch("/models/gesturebridge-alphabet.json"), fetch("/models/gesturebridge-alphabet.bin"),
    fetch("/models/gesturebridge-alphabet-examples.json"),
  ]);
  if (!metadata.ok || !weights.ok || !references.ok) throw new Error("Alphabet model missing. Run npm run setup.");
  const { classes, shapes } = await metadata.json();
  if (!Array.isArray(classes) || classes.length !== 35 || JSON.stringify(shapes) !== JSON.stringify(dimensions)) {
    throw new Error("Invalid pretrained alphabet model.");
  }
  const values = new Float32Array(await weights.arrayBuffer());
  const count = dimensions.reduce((sum, [inputs, outputs]) => sum + (inputs + 1) * outputs, 0);
  if (values.length !== count || !values.every(Number.isFinite)) throw new Error("Invalid alphabet weights.");
  let offset = 0;
  const layers: Layer[] = dimensions.map(([nin, nout]) => {
    // The published weights are input-major. The project's MLP reads output-major matrices.
    const W = new Array<number>(nin * nout);
    for (let o = 0; o < nout; o++) {
      for (let i = 0; i < nin; i++) W[o * nin + i] = values[offset + i * nout + o];
    }
    offset += nin * nout;
    const b = Array.from(values.subarray(offset, offset + nout));
    offset += nout;
    return { nin, nout, W, b };
  });
  const { examples }: { examples: Example[] } = await references.json();
  if (!Array.isArray(examples) || !examples.length || examples.some(example =>
    !alphabet.test(example.label) || example.features.length !== 131 || !example.features.every(Number.isFinite)
  )) throw new Error("Invalid ISL letter references.");
  return { model: { labels: classes, layers }, examples };
}

function handFeatures(hand: Pt[], minPalm: number): number[] | null {
  const wrist = hand[0], middle = hand[9];
  const scale = Math.hypot(middle.x - wrist.x, middle.y - wrist.y);
  if (scale < minPalm) return null;
  const angle = Math.atan2(middle.x - wrist.x, wrist.y - middle.y);
  const cos = Math.cos(angle), sin = Math.sin(angle);
  const features = hand.flatMap(point => {
    const x = (point.x - wrist.x) / scale, y = (point.y - wrist.y) / scale;
    return [x * cos + y * sin, -x * sin + y * cos, (point.z - wrist.z) / scale];
  });
  for (const base of [1, 5, 9, 13, 17]) {
    for (let joint = base; joint < base + 3; joint++) {
      const a = joint === base ? wrist : hand[joint - 1];
      const b = hand[joint], c = hand[joint + 1];
      const ax = a.x - b.x, ay = a.y - b.y, az = a.z - b.z;
      const cx = c.x - b.x, cy = c.y - b.y, cz = c.z - b.z;
      const ratio = (ax * cx + ay * cy + az * cz) / (Math.hypot(ax, ay, az) * Math.hypot(cx, cy, cz) + 1e-6);
      features.push(Math.acos(Math.min(1, Math.max(-1, ratio))) / Math.PI);
    }
  }
  return features;
}

function spatialFeatures(hands: Pt[][], scales: number[]): number[] {
  const scale = scales.reduce((a, b) => a + b, 0) / scales.length;
  const features: number[] = [];
  for (let slot = 0; slot < 2; slot++) {
    const points = hands[slot];
    features.push(points ? 2 : 0);
    for (let i = 0; i < 21; i++) {
      const wrist = points?.[0], joint = points?.[i];
      if (wrist && joint) features.push((joint.x - wrist.x) / scale, (joint.y - wrist.y) / scale, 0.35 * (joint.z - wrist.z) / scale);
      else features.push(0, 0, 0);
    }
  }
  const left = hands[0][0], right = hands[1]?.[0];
  features.push(right ? (right.x - left.x) / scale : 0, right ? (right.y - left.y) / scale : 0, 0);
  return features;
}

export function predictLetter(alphabetModel: PretrainedAlphabet, hands: Pt[][], width: number, height: number): string | null {
  if (!hands.length || hands.some(hand => hand.length !== 21 || hand.some(point =>
    ![point.x, point.y, point.z].every(Number.isFinite) || point.x < 0 || point.x > width || point.y < 0 || point.y > height
  ))) return null;
  const ordered = hands.slice(0, 2).sort((a, b) => a[0].x - b[0].x);
  const scales = ordered.map(hand => Math.hypot(hand[9].x - hand[0].x, hand[9].y - hand[0].y, hand[9].z - hand[0].z));
  const minPalm = Math.max(width, height) * 0.035;
  if (scales.some(scale => scale < minPalm)) return null;
  const features = spatialFeatures(ordered, scales);
  const distances = new Map<string, number[]>();
  for (const example of alphabetModel.examples) {
    if (example.features[64] !== features[64]) continue;
    const distance = Math.sqrt(features.reduce((sum, value, index) => sum + (value - example.features[index]) ** 2, 0) / 131);
    const group = distances.get(example.label) ?? [];
    group.push(distance);
    distances.set(example.label, group);
  }
  const [best, next] = [...distances].map(([label, group]) => {
    group.sort((a, b) => a - b);
    return { label, distance: group.length > 1 ? (group[0] + group[1]) / 2 : group[0], supported: group[1] <= 0.24 };
  }).sort((a, b) => a.distance - b.distance);
  if (!best || best.distance > 0.24 || (next && next.distance - best.distance < 0.035)) return null;
  if (best.supported) return best.label;
  const first = handFeatures(ordered[0], minPalm), second = ordered[1] ? handFeatures(ordered[1], minPalm) : new Array<number>(78).fill(0);
  if (!first || !second) return null;
  const result = predict(alphabetModel.model, [...first, ...second]);
  return result.label === best.label && result.conf >= 0.8 ? best.label : null;
}
