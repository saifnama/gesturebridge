import { FRAME_DIM, LETTER_DIM, T } from "./custom-features.ts";

type RecordedSample = { label: string; v: number[] };
export type RecordedSamples = { letters: RecordedSample[]; phrases: RecordedSample[] };

function readRows(value: unknown, size: number): RecordedSample[] {
  if (value === undefined) return [];
  if (!Array.isArray(value)) throw new Error("Expected a list of samples.");
  return value.map((sample: unknown) => {
    if (!sample || typeof sample !== "object" || !("label" in sample) || !("v" in sample)) {
      throw new Error("Each sample must have a label and a feature vector.");
    }
    const { label, v } = sample;
    if (typeof label !== "string" || !label.trim() || !Array.isArray(v)
        || v.length !== size || !v.every(point => typeof point === "number" && Number.isFinite(Math.fround(point)))) {
      throw new Error("The sample label or feature vector is invalid.");
    }
    return { label, v };
  });
}

export function readRecordedSamples(value: unknown): RecordedSamples {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("Expected a GestureBridge sample export.");
  }
  return {
    letters: readRows("letters" in value ? value.letters : undefined, LETTER_DIM),
    phrases: readRows("phrases" in value ? value.phrases : undefined, T * FRAME_DIM),
  };
}
