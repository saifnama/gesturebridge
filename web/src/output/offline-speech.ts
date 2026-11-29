import wasmUrl from "@spelling-creator/spellophone/wasm/espeak-ng.wasm?url";
import type { Espeak } from "@spelling-creator/spellophone/browser";

let audio: AudioContext | undefined;
let engine: Promise<Espeak> | undefined;
let scheduledEnd = 0;
let generation = 0;
let paused = false;
const playing = new Set<AudioBufferSourceNode>();

export async function unlockOfflineSpeech() {
  audio ??= new AudioContext();
  if (!paused && audio.state === "suspended") await audio.resume();
}

export function stopOfflineSpeech() {
  generation++;
  playing.forEach(source => source.stop());
  playing.clear();
  scheduledEnd = 0;
}

export async function pauseOfflineSpeech(value: boolean) {
  paused = value;
  if (audio) await (paused ? audio.suspend() : audio.resume());
}

export async function speakOffline(text: string, language: "en" | "hi" = "en") {
  const run = generation;
  await unlockOfflineSpeech();
  const context = audio!;
  const { createEspeak, toFloat32 } = await import("@spelling-creator/spellophone/browser");
  engine ??= createEspeak({
    wasmUrl,
    dataUrl: "/espeak-ng-data/",
    languages: ["en", "hi"],
  })
    .catch(error => { engine = undefined; throw error; });
  const synth = await engine;
  if (run !== generation) return;
  const { samples, sampleRate } = synth.synthesize(text, { voice: language });
  if (!samples.length) throw new Error("No speech audio was generated.");
  const buffer = context.createBuffer(1, samples.length, sampleRate);
  buffer.getChannelData(0).set(toFloat32(samples));
  const source = context.createBufferSource();
  source.buffer = buffer;
  source.connect(context.destination);
  source.onended = () => { playing.delete(source); source.disconnect(); };
  const startAt = Math.max(context.currentTime, scheduledEnd);
  source.start(startAt);
  playing.add(source);
  scheduledEnd = startAt + buffer.duration;
}
