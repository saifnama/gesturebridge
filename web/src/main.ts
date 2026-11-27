import { FilesetResolver, HandLandmarker, HolisticLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";
import { Hands, Pt, letterVec, frameVec, resample } from "./features";
import { Model, Pred, loadModel, predict } from "./mlp";
import type { OnnxModel } from "./onnx";
import { Knn, buildKnn, predictKnn } from "./knn";
import { SignMotion, wordFrame, wordTensor } from "./live-words";
import type { Landmark2D } from "./live-words";
import type { WordReply, WordRequest } from "./live-words.worker";
import { loadPretrainedLetters, predictLetter } from "./pretrained-letters";
import type { PretrainedAlphabet } from "./pretrained-letters";
import { speakOffline, stopOfflineSpeech, unlockOfflineSpeech } from "./offline-speech";
import { LetterHold } from "./letter-hold";

// Tune these while testing.
const CFG = {
  letterConf: 0.85, releaseMs: 250,
  phraseConf: 0.8, absentMs: 300, stillMs: 450, moveThr: 0.01,     // phrases: end of sign = hands leave or hold still
  minFrames: 8, maxFrames: 90, cooldownMs: 900, recFrames: 40,
  knnK: 5, knnReject: 1.0,                                           // "Train now" matcher (raise knnReject to be less strict)
};

const $ = <E extends HTMLElement>(id: string) => document.getElementById(id) as E;
const video = $<HTMLVideoElement>("v"), canvas = $<HTMLCanvasElement>("c");
const ctx = canvas.getContext("2d")!;
let hand: HandLandmarker | null = null, pose: PoseLandmarker | null = null;
let holistic: HolisticLandmarker | null = null;
let visionFiles: ReturnType<typeof FilesetResolver.forVisionTasks> | null = null;
let trackerQueue: Promise<void> = Promise.resolve();
type Mode = "words" | "letters" | "phrases";
let mode: Mode = "words";
const models: { letters: Model | null; phrases: Model | null } = { letters: null, phrases: null };
let pretrainedLetters: PretrainedAlphabet | null = null;
let onnxP: OnnxModel | null = null; // optional GRU phrase model; preferred over phrases.json when present
let speakOn = false, started = false, cameraRun = 0;
let customRun = 0;
const transcript = $<HTMLTextAreaElement>("out");
type Rec = { label: string; v: number[] };
const store: { letters: Rec[]; phrases: Rec[] } = { letters: [], phrases: [] };
const knn: { letters: Knn | null; phrases: Knn | null } = { letters: null, phrases: null };
const mine = (m: "letters" | "phrases") => (($("mine") as HTMLInputElement).checked ? knn[m] : null);
const r4 = (n: number) => Math.round(n * 1e4) / 1e4;
function saveStore() { try { localStorage.setItem("isl_store_v1", JSON.stringify(store)); } catch { setStatus("Samples not autosaved (too large): use Export JSON"); } }
function loadStore() { try { const d = JSON.parse(localStorage.getItem("isl_store_v1") || "null"); if (d) { store.letters = d.letters ?? []; store.phrases = d.phrases ?? []; } } catch { /* ignore */ } }
let rec: { label: string; kind: "letters" | "phrases"; left: number } | null = null;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
const setStatus = (s: string) => { $("status").textContent = s; };

// ---------- speech ----------
let voice: SpeechSynthesisVoice | null = null;
function pickVoice() {
  const vs = speechSynthesis.getVoices().filter(v => v.localService);
  voice = vs.find((v) => v.lang === "en-IN") ?? vs.find((v) => v.lang.startsWith("en")) ?? null;
}
if ("speechSynthesis" in window) {
  speechSynthesis.addEventListener("voiceschanged", pickVoice);
  pickVoice();
}
function speak(t: string, manual = false) {
  if (!t.trim() || (!speakOn && !manual)) return;
  if (manual) {
    stopOfflineSpeech();
    if ("speechSynthesis" in window) speechSynthesis.cancel();
  }
  $("speech-status").textContent = "";
  if (!voice) {
    void speakOffline(t).catch(error => {
      $("speech-status").textContent = error instanceof Error ? error.message : "Offline speech could not start.";
    });
    return;
  }
  const u = new SpeechSynthesisUtterance(t);
  u.voice = voice; u.lang = voice.lang;
  speechSynthesis.speak(u);
}
function emit(text: string, phrase: boolean) {
  const out = transcript.value;
  transcript.value += phrase ? (out && !/\s$/.test(out) ? " " : "") + text + " " : text;
  $("big").textContent = text;
  if (phrase) speak(text);
}
const showTop = (p: Pred) => { $("top").textContent = p.top.map((t) => `${t.label} ${(t.p * 100).toFixed(0)}%`).join("  ·  "); };
function counts() {
  const c: Record<string, number> = {};
  for (const k of ["letters", "phrases"] as const) for (const r of store[k]) c[r.label] = (c[r.label] || 0) + 1;
  $("cnt").textContent = Object.entries(c).map(([k, v]) => `${k}:${v}`).join("  ");
}

// ---------- letters mode ----------
const letterHold = new LetterHold();
let lastLetter = "", lastHandT = 0;
function letters(h: Hands, now: number, width: number, height: number) {
  const v = letterVec(h);
  if (!v) {
    showTracking("Show your whole handshape in the camera.");
    if (now - lastHandT > CFG.releaseMs) { lastLetter = ""; letterHold.reset(); }
    return;
  }
  lastHandT = now;
  if (rec && rec.kind === "letters") {
    store.letters.push({ label: rec.label, v: Array.from(v, r4) });
    if (--rec.left <= 0) { rec = null; setStatus("Saved"); saveStore(); }
    counts(); return;
  }
  const km = mine("letters");
  const p = km ? predictKnn(km, v) : models.letters ? predict(models.letters, v) : null;
  if (p) showTop(p);
  if (p?.label === "_idle") lastLetter = "";
  const hands = [h.left, h.right].filter(points => points !== null);
  const label = p ? (p.label !== "_idle" && p.conf >= CFG.letterConf ? p.label : null)
    : pretrainedLetters ? predictLetter(pretrainedLetters, hands, width, height) : null;
  const confirmed = letterHold.update(label, now);
  if (!p && pretrainedLetters) {
    const tracked = hands.length === 2 ? "Both hands tracked" : "One hand tracked";
    showTracking(label && label !== lastLetter ? `${tracked}. Hold ${label} steady.`
      : label ? `${label} added. Lower your hands before repeating it.`
      : `${tracked}. No clear letter match. Keep the whole handshape in frame.`);
  }
  if (label && confirmed && label !== lastLetter) { lastLetter = label; emit(label, false); }
}

// ---------- phrases mode ----------
let seg: Float32Array[] = [], prev: Float32Array | null = null, moved = 0, stillSince = 0, lastSeen = 0, coolUntil = 0;
function resetPhrase() { seg = []; prev = null; moved = 0; stillSince = 0; }
function finish(now: number) {
  const frames = seg; resetPhrase(); coolUntil = now + CFG.cooldownMs;
  if (frames.length < CFG.minFrames) return;
  const x = resample(frames);
  if (rec && rec.kind === "phrases") { store.phrases.push({ label: rec.label, v: Array.from(x, r4) }); rec = null; setStatus("Saved"); counts(); saveStore(); return; }
  const run = customRun;
  const done = (p: Pred) => {
    if (run !== customRun) return;
    showTop(p);
    if (p.label !== "_idle" && p.conf >= CFG.phraseConf) emit(p.label, true);
  };
  const km = mine("phrases");
  const onnxModel = onnxP;
  if (km) done(predictKnn(km, x));
  else if (onnxModel) void import("./onnx").then(({ predictOnnx }) => predictOnnx(onnxModel, x)).then(done).catch(error => {
    if (run === customRun) setStatus((error as Error).message);
  });
  else if (models.phrases) done(predict(models.phrases, x));
}
function phrases(h: Hands, p6: Pt[] | null, now: number) {
  if (now < coolUntil) return;
  const f = p6 && (h.left || h.right) ? frameVec(h, p6) : null;
  if (f) {
    seg.push(f); lastSeen = now;
    if (prev) {
      let s = 0; for (let i = 0; i < 126; i++) s += Math.abs(f[i] - prev[i]);
      if (s / 126 >= CFG.moveThr) { moved++; stillSince = 0; } else if (!stillSince) stillSince = now;
    }
    prev = f;
  }
  if (!seg.length) return;
  const absent = now - lastSeen > CFG.absentMs;
  const still = moved >= 4 && stillSince > 0 && now - stillSince > CFG.stillMs;
  if (absent || still || seg.length >= CFG.maxFrames) finish(now);
}

// ---------- pretrained live words ----------
let motion = new SignMotion();
let worker: Worker | null = null;
let wordReady = false;
let activeWord: number | null = null;
let nextWord = 0;
let pendingWord: { views: Float32Array[]; review: boolean } | null = null;
type TrackedWordFrame = NonNullable<ReturnType<typeof wordFrame>>;
let reviewCapture: { start: number; frames: TrackedWordFrame[] } | null = null;
const captureButton = $<HTMLButtonElement>("capture-word");
let trackingHint = "";

function showTracking(hint: string) {
  if (hint !== trackingHint) $("tracking").textContent = trackingHint = hint;
}

function resetWords() {
  worker?.terminate();
  worker = null;
  wordReady = false;
  activeWord = null;
  pendingWord = null;
  reviewCapture = null;
  captureButton.disabled = true;
  captureButton.textContent = "Try one word";
  $("word-options").replaceChildren();
  motion = new SignMotion();
  showTracking("");
}

function startWords() {
  resetWords();
  setStatus("Loading live word model…");
  const instance = new Worker(new URL("./live-words.worker.ts", import.meta.url), { type: "module" });
  worker = instance;
  instance.onmessage = ({ data }: MessageEvent<WordReply>) => {
    if (worker !== instance) return;
    if (data.type === "ready") {
      wordReady = true;
      captureButton.disabled = false;
      $("vocabulary").textContent = data.words.join(" · ");
      setStatus("Sign one word, then pause briefly.");
    } else if (data.type === "error" && data.id === undefined) {
      setStatus(data.message);
    } else if (data.id === activeWord) {
      activeWord = null;
      if (data.type === "result" && data.label) {
        emit(data.label.toLowerCase(), true);
        $("top").textContent = "";
      } else if (data.type === "result" && data.alternatives.length) {
        $("top").textContent = "Possible matches. Choose one only if it’s the sign you made.";
        const closeReview = () => { $("word-options").replaceChildren(); $("top").textContent = ""; };
        const buttons = data.alternatives.map(label => {
          const button = document.createElement("button");
          button.textContent = label;
          button.onclick = () => {
            emit(label.toLowerCase(), true);
            closeReview();
          };
          return button;
        });
        const dismiss = document.createElement("button");
        dismiss.textContent = "None of these";
        dismiss.onclick = closeReview;
        $("word-options").replaceChildren(...buttons, dismiss);
      } else {
        $("top").textContent = data.type === "error" ? data.message : "Sign unclear. Try again.";
      }
      setStatus("Ready for the next sign.");
      const queued = pendingWord;
      pendingWord = null;
      if (queued) sendWord(queued.views, queued.review);
    }
  };
  instance.onerror = () => {
    if (worker !== instance) return;
    resetWords();
    setStatus("Could not start the live word model. Restart the camera to retry.");
  };
  instance.postMessage({ type: "load" } satisfies WordRequest);
}

function sendWord(views: Float32Array[], review: boolean) {
  if (!worker) return;
  if (activeWord !== null) {
    if (!pendingWord || review) pendingWord = { views, review };
    else $("top").textContent = "Recognition is catching up. Pause before the next sign.";
    return;
  }
  activeWord = ++nextWord;
  setStatus("Recognizing…");
  worker.postMessage({ type: "predict", id: activeWord, views, review } satisfies WordRequest, views.map(view => view.buffer));
}

function classifyWord(clip: TrackedWordFrame[], review: boolean) {
  const trim = Math.floor(clip.length * 0.08);
  sendWord([wordTensor(clip, 15), wordTensor(trim ? clip.slice(trim, -trim) : clip, 18)], review);
}

function finishReview() {
  if (!reviewCapture) return;
  const { frames } = reviewCapture;
  reviewCapture = null;
  captureButton.textContent = "Try one word";
  if (frames.length < 6 || frames[frames.length - 1].time - frames[0].time < 250) {
    setStatus("Too few tracked frames. Keep your shoulders and hands visible and try again.");
    return;
  }
  classifyWord(frames, true);
}

function liveWords(body: Landmark2D[] | undefined, hands: Landmark2D[][], now: number) {
  if (!wordReady) return;
  const frame = body ? wordFrame(body, hands, now) : null;
  const hint = !body ? "Move back to show your face and shoulders."
    : !hands.length ? "Bring your signing hands into view."
    : !frame ? "Face the camera so both shoulders are visible."
    : hands.length === 2 ? "Tracking both hands" : "Tracking one hand";
  showTracking(hint);
  if (reviewCapture) {
    if (frame) reviewCapture.frames.push(frame);
    if (now - reviewCapture.start >= 4000) finishReview();
    return;
  }
  if ($("word-options").childElementCount) return;
  const wasSigning = motion.signing;
  const clip = motion.observe(frame, now);
  if (clip) {
    classifyWord(clip, false);
  } else if (wasSigning !== motion.signing && activeWord === null) {
    setStatus(motion.signing ? "Tracking your sign…" : "Sign one word, then pause briefly.");
  }
}

// ---------- per-frame processing ----------
function step(now: number) {
  const W = video.videoWidth, H = video.videoHeight;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W; canvas.height = H;
    video.parentElement!.style.aspectRatio = `${W} / ${H}`;
  }
  ctx.clearRect(0, 0, W, H);
  if (mode === "words") {
    if (!holistic || !wordReady) return;
    // Like the training pipeline, derive hands and upper-body points from the same view.
    const result = holistic.detectForVideo(video, now);
    const hands = [...result.leftHandLandmarks, ...result.rightHandLandmarks];
    drawHands(hands, W, H);
    liveWords(result.poseLandmarks[0], hands, now);
    return;
  }
  if (!hand || (mode === "phrases" && !pose)) return;
  const hr = hand.detectForVideo(video, now); // Mirroring only applies to the preview.
  const lms = hr.landmarks, hd = hr.handedness;
  const body = mode === "phrases" ? pose?.detectForVideo(video, now).landmarks[0] : undefined;
  drawHands(lms, W, H);
  const hands: Hands = { left: null, right: null };
  lms.forEach((l, i) => {
    const pts: Pt[] = l.map((p) => ({ x: p.x * W, y: p.y * H, z: p.z * W }));
    let slot: "left" | "right" = hd[i]?.[0]?.categoryName === "Left" ? "left" : "right";
    if (hands[slot]) slot = slot === "left" ? "right" : "left";
    if (!hands[slot]) hands[slot] = pts;
  });
  let p6: Pt[] | null = null;
  if (body) p6 = [11, 12, 13, 14, 15, 16].map(k => ({ x: body[k].x * W, y: body[k].y * H, z: body[k].z * W }));
  ctx.fillStyle = "#3b82f6"; p6?.forEach((p) => { ctx.beginPath(); ctx.arc(p.x, p.y, 5, 0, 7); ctx.fill(); });
  if (mode === "letters") letters(hands, now, W, H); else phrases(hands, p6, now);
}

function drawHands(hands: Landmark2D[][], width: number, height: number) {
  ctx.fillStyle = "#22c55e";
  ctx.beginPath();
  for (const hand of hands) for (const point of hand) {
    const x = point.x * width, y = point.y * height;
    ctx.moveTo(x + 3, y);
    ctx.arc(x, y, 3, 0, 2 * Math.PI);
  }
  ctx.fill();
}

let lastT = -1, frames = 0, fpsT = performance.now(), animationFrame = 0;
function loop() {
  animationFrame = requestAnimationFrame(loop);
  if (video.readyState < 2 || !video.videoWidth || !video.videoHeight || video.currentTime === lastT) return;
  lastT = video.currentTime;
  const now = performance.now();
  try { step(now); } catch (error) { stop(); setStatus((error as Error).message); return; }
  frames++;
  if (now - fpsT > 1000) { $("fps").textContent = `${frames} FPS`; frames = 0; fpsT = now; }
}

async function start() {
  if (started) return; started = true;
  const run = ++cameraRun;
  $("start").textContent = "Stop camera";
  setStatus("Opening camera…");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
    if (run !== cameraRun) { stream.getTracks().forEach(track => track.stop()); return; }
    stream.getVideoTracks()[0]?.addEventListener("ended", () => { if (run === cameraRun) stop(); });
    video.srcObject = stream; await video.play();
    if (run !== cameraRun) return;
    lastT = -1; frames = 0; fpsT = performance.now();
    activateMode();
    loop();
  } catch (e) {
    if (run !== cameraRun) return;
    stop();
    setStatus("Camera: " + (e as Error).message);
  }
}

function stop() {
  cameraRun++;
  customRun++;
  started = false;
  cancelAnimationFrame(animationFrame);
  resetWords(); resetPhrase(); rec = null;
  letterHold.reset(); lastLetter = ""; coolUntil = 0;
  (video.srcObject as MediaStream | null)?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  hand?.close(); pose?.close(); holistic?.close();
  hand = pose = null;
  holistic = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  stopOfflineSpeech();
  if ("speechSynthesis" in window) speechSynthesis.cancel();
  $("start").textContent = "Start camera";
  $("fps").textContent = "";
  setStatus("Camera off");
}

// ---------- UI ----------
let customModels: Promise<unknown> | null = null;
function activateMode() {
  const run = cameraRun, requestedMode = mode, revision = customRun;
  const current = () => run === cameraRun && revision === customRun;
  setStatus("Loading tracking model…");
  trackerQueue = trackerQueue.then(async () => {
    if (!current()) return;
    visionFiles ??= FilesetResolver.forVisionTasks("/wasm").catch(error => { visionFiles = null; throw error; });
    const fs = await visionFiles;
    if (!current()) return;
    if (requestedMode === "words") {
      if (!holistic) {
        const tracker = await HolisticLandmarker.createFromOptions(fs, {
          baseOptions: { modelAssetPath: "/models/holistic_landmarker.task", delegate: "CPU" },
          runningMode: "VIDEO",
        });
        if (!current()) { tracker.close(); return; }
        holistic = tracker;
      }
      startWords();
      return;
    }
    if (!hand) {
      const tracker = await HandLandmarker.createFromOptions(fs, {
        baseOptions: { modelAssetPath: "/models/hand_landmarker.task", delegate: "CPU" },
        runningMode: "VIDEO", numHands: 2,
      });
      if (!current()) { tracker.close(); return; }
      hand = tracker;
    }
    if (requestedMode === "phrases" && !pose) {
      const tracker = await PoseLandmarker.createFromOptions(fs, {
        baseOptions: { modelAssetPath: "/models/pose_landmarker_lite.task", delegate: "CPU" },
        runningMode: "VIDEO", numPoses: 1,
      });
      if (!current()) { tracker.close(); return; }
      pose = tracker;
    }
    loadCustomModels(current);
  }).catch(error => {
    if (current()) setStatus(`Tracking could not start. ${error instanceof Error ? error.message : String(error)}`);
  });
}

function loadCustomModels(current: () => boolean) {
  setStatus(mode === "letters" ? "Loading the alphabet model…" : "Loading custom phrase models…");
  if (mode === "letters" && !pretrainedLetters) {
    void loadPretrainedLetters().then(model => {
      pretrainedLetters = model;
      if (current()) setStatus("Hold an ISL letter. Lower your hands to repeat it.");
    }).catch(error => {
      if (current() && !models.letters && !knn.letters) setStatus(error.message);
    });
  }
  customModels ??= Promise.all([
    loadModel("/models/letters.json").then(model => models.letters = model),
    loadModel("/models/phrases.json").then(model => models.phrases = model),
    import("./onnx").then(({ loadOnnx }) => loadOnnx("/models/phrases.onnx", "/models/phrases.labels.json")).then(model => onnxP = model),
  ]);
  void customModels.then(() => {
    if (!current() || mode === "words") return;
    if (mode === "letters") {
      if (pretrainedLetters || knn.letters || models.letters) setStatus("Hold an ISL letter. Lower your hands to repeat it.");
    } else {
      setStatus(knn.phrases || models.phrases || onnxP ? "Camera ready" : "No custom phrase model loaded.");
    }
  }).catch(error => {
    customModels = null;
    if (current() && mode === "phrases") setStatus(`Phrase model could not start. ${error instanceof Error ? error.message : String(error)}`);
  });
}
function setMode(m: Mode) {
  if (mode === m) return;
  customRun++;
  mode = m; rec = null; resetPhrase(); letterHold.reset(); lastLetter = "";
  resetWords();
  $("top").textContent = "";
  $("mW").classList.toggle("on", m === "words");
  $("mL").classList.toggle("on", m === "letters"); $("mP").classList.toggle("on", m === "phrases");
  $("word-guide").hidden = m !== "words";
  $("letter-guide").hidden = m !== "letters";
  $("samples").hidden = m === "words";
  if (video.srcObject) activateMode();
}
$("start").onclick = () => started ? stop() : void start();
$("mW").onclick = () => setMode("words");
$("mL").onclick = () => setMode("letters"); $("mP").onclick = () => setMode("phrases");
captureButton.onclick = () => {
  if (!wordReady) return;
  if (reviewCapture) { finishReview(); return; }
  if (activeWord !== null) return;
  reviewCapture = { start: performance.now(), frames: [] };
  motion = new SignMotion();
  $("top").textContent = "";
  $("word-options").replaceChildren();
  captureButton.textContent = "Check sign";
  setStatus("Perform one word sign, then press Check sign.");
};
$("sp").onchange = (e) => {
  speakOn = (e.target as HTMLInputElement).checked;
  if (speakOn && !voice) void unlockOfflineSpeech().catch(() => {
    $("speech-status").textContent = "Press Speak text to enable audio playback.";
  });
  if (!speakOn) {
    stopOfflineSpeech();
    if ("speechSynthesis" in window) speechSynthesis.cancel();
  }
};
$("space").onclick = () => {
  if (mode === "letters") speak(transcript.value.match(/\S+$/)?.[0] ?? "");
  transcript.value += " ";
};
$("bs").onclick = () => { transcript.value = transcript.value.slice(0, -1); };
$("clr").onclick = () => {
  transcript.value = ""; $("big").textContent = "";
  $("word-options").replaceChildren(); $("top").textContent = "";
};
$("say").onclick = () => speak(transcript.value, true);
$("rec").onclick = async () => {
  const label = ($("lab") as HTMLInputElement).value.trim();
  if (!video.srcObject) return setStatus("Start the camera first");
  if (mode === "words") return;
  if (!label) return setStatus("Enter a label first");
  const kind = mode, run = cameraRun;
  setStatus(mode === "letters" ? "Hold the sign…" : "Get ready…"); await sleep(1000);
  if (cameraRun !== run || mode !== kind) return;
  if (mode === "phrases") { resetPhrase(); coolUntil = 0; setStatus("Go: sign, then lower your hands"); }
  rec = { label, kind: mode, left: mode === "letters" ? CFG.recFrames : 1 };
};
$("train").onclick = () => {
  knn.letters = buildKnn(store.letters, CFG.knnReject, CFG.knnK); knn.phrases = buildKnn(store.phrases, CFG.knnReject, CFG.knnK);
  const n = (k: Knn | null) => (k ? `${k.X.length} samples` : "none");
  setStatus(`Trained from your samples: letters ${n(knn.letters)}, phrases ${n(knn.phrases)}`);
};
$("clrs").onclick = () => { store.letters = []; store.phrases = []; knn.letters = knn.phrases = null; localStorage.removeItem("isl_store_v1"); counts(); setStatus("Samples cleared"); };
($("imp") as HTMLInputElement).onchange = async (e) => {
  const f = (e.target as HTMLInputElement).files?.[0]; if (!f) return;
  try { const d = JSON.parse(await f.text()); store.letters.push(...(d.letters ?? [])); store.phrases.push(...(d.phrases ?? [])); counts(); saveStore(); setStatus("Imported"); }
  catch { setStatus("Import failed: not a valid export file"); }
};
$("exp").onclick = () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(store)], { type: "application/json" }));
  a.download = "isl_recordings.json"; a.click();
};

loadStore(); counts();
