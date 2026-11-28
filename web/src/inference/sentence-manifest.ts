export type SentenceModelInfo = { name: string; frames: number };
export type SentenceManifest = SentenceModelInfo & {
  pieces: string[];
  endToken: number;
  minimumConfidence: number;
};

export function readSentenceManifest(value: unknown): SentenceManifest {
  const data = value as Partial<SentenceManifest> & { format?: string } | null;
  if (!data || data.format !== "gesturebridge-sentence-v1" || typeof data.name !== "string" || !data.name.trim()
    || typeof data.frames !== "number" || !Number.isInteger(data.frames) || data.frames < 32 || data.frames > 300
    || !Array.isArray(data.pieces) || data.pieces.length < 2 || data.pieces.some(piece => typeof piece !== "string")
    || typeof data.endToken !== "number" || !Number.isInteger(data.endToken)
    || data.endToken < 0 || data.endToken >= data.pieces.length
    || typeof data.minimumConfidence !== "number" || !(data.minimumConfidence > 0 && data.minimumConfidence <= 1)) {
    throw new Error("The sentence checkpoint manifest is incompatible.");
  }
  return {
    name: data.name.trim(), frames: data.frames, pieces: data.pieces,
    endToken: data.endToken, minimumConfidence: data.minimumConfidence,
  };
}

export function sentenceText(ids: Iterable<number | bigint>, model: SentenceManifest): string {
  let text = "";
  for (const value of ids) {
    const id = Number(value);
    if (!Number.isInteger(id) || id < 0 || id >= model.pieces.length) throw new Error("The sentence model returned an unknown token.");
    if (id === model.endToken) break;
    text += model.pieces[id];
  }
  return text.replace(/\s+/gu, " ").trim();
}
