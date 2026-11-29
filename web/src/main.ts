import { FilesetResolver, HandLandmarker, HolisticLandmarker, PoseLandmarker } from "@mediapipe/tasks-vision";
import type { NormalizedLandmark } from "@mediapipe/tasks-vision";
import { FRAME_DIM, Hands, LETTER_DIM, Pt, T, letterVec, frameVec, resample } from "./recognition/custom-features";
import { Model, Pred, loadModel, predict } from "./inference/mlp";
import { Knn, buildKnn, predictKnn } from "./inference/knn";
import { hasMotion, SignMotion, wordFrame, wordTensor } from "./recognition/word-features";
import type { SignClip } from "./recognition/word-features";
import { HandOverlay, usableHand } from "./camera/landmark-tracking";
import type { HandSlots, Landmark2D } from "./camera/landmark-tracking";
import type { RecognitionReply, RecognitionRequest } from "./inference/recognition.worker";
import { loadPretrainedLetters, predictLetter } from "./inference/alphabet-model";
import type { PretrainedAlphabet } from "./inference/alphabet-model";
import { clearCaption, latestDraft, publishPhrase, speak, stopPlayback, syncReadAloud, updateCaption } from "./output/caption-output";
import { drawBody, drawHands, trackingColor } from "./camera/draw-landmarks";
import { element as $ } from "./dom";
import { LetterHold } from "./recognition/letter-hold";
import { readRecordedSamples } from "./recognition/recording-samples";
import type { RecordedSamples } from "./recognition/recording-samples";
import { CameraInput, FrameBudget } from "./camera/frame-input";
import { CtcPrefix, englishDraft, RollingConsensus } from "./recognition/stream-decoding";
import { SentenceTurn, streamFrame, streamTensor, STREAM_CONTEXT, STREAM_INTERVAL_MS, STREAM_WINDOW } from "./recognition/stream-features";
import type { StreamFrame } from "./recognition/stream-features";
import type { SentenceModelInfo } from "./inference/sentence-manifest";

const CFG = {
  letterConf: 0.85, releaseMs: 250,
  phraseConf: 0.8, absentMs: 300, stillMs: 450, moveThr: 0.01,
  minFrames: 8, maxFrames: 90, cooldownMs: 900, recFrames: 40,
  knnK: 5, knnReject: 1.0,
};

const video = $<HTMLVideoElement>("v"), canvas = $<HTMLCanvasElement>("c");
const ctx = canvas.getContext("2d")!;
const showLandmarks = $<HTMLInputElement>("show-landmarks");
const cameraInput = new CameraInput();
const frameBudget = new FrameBudget();
const handOverlay = new HandOverlay();
let hand: HandLandmarker | null = null, pose: PoseLandmarker | null = null;
let holistic: HolisticLandmarker | null = null;
let visionFiles: ReturnType<typeof FilesetResolver.forVisionTasks> | null = null;
let trackerQueue: Promise<void> = Promise.resolve();
type Mode = "stream" | "words" | "letters" | "phrases";
let mode: Mode = "stream";
const usesHolistic = (m: Mode) => m === "stream" || m === "words";
const models: { letters: Model | null; phrases: Model | null } = { letters: null, phrases: null };
let pretrainedLetters: PretrainedAlphabet | null = null;
let runOnnxPhrase: ((features: Float32Array) => Promise<Pred>) | null = null;
let phraseResultEpoch = 0;
let translationPaused = false, started = false, cameraRun = 0;
let customRun = 0;
const transcript = $<HTMLTextAreaElement>("out");
const signResult = $("big");
const modeSelect = $<HTMLSelectElement>("recognition-mode");
const speakTextButton = $<HTMLButtonElement>("say");
const backspaceButton = $<HTMLButtonElement>("bs");
const clearButton = $<HTMLButtonElement>("clr");
const store: RecordedSamples = { letters: [], phrases: [] };
const knn: { letters: Knn | null; phrases: Knn | null } = { letters: null, phrases: null };
const mine = (m: "letters" | "phrases") => (($("mine") as HTMLInputElement).checked ? knn[m] : null);
const r4 = (n: number) => Math.round(n * 1e4) / 1e4;
const recordingsKey = "gesturebridge-recordings-v1";
const previousRecordingsKey = "isl_store_v1";
function saveStore() { try { localStorage.setItem(recordingsKey, JSON.stringify(store)); } catch { setStatus("Samples not autosaved (too large): use Export samples"); } }
function loadStore() {
  try {
    const saved = localStorage.getItem(recordingsKey) ?? localStorage.getItem(previousRecordingsKey);
    if (!saved) return;
    const data = readRecordedSamples(JSON.parse(saved));
    store.letters = data.letters;
    store.phrases = data.phrases;
  } catch { return; }
}
let rec: { label: string; kind: "letters" | "phrases"; left: number } | null = null;
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
let cameraMessage = "";
let cameraMessagePriority = true;
function showCameraFeedback() {
  const message = (cameraMessagePriority && cameraMessage)
    || (cameraInput.needsMoreLight && "Very dark. Add light in front of your hands.")
    || trackingHint || cameraMessage;
  const status = $("status");
  if (status.textContent !== message) status.textContent = message;
}

function setStatus(message: string, priority = true) {
  cameraMessage = message;
  cameraMessagePriority = priority;
  showCameraFeedback();
}

function syncTranscriptControls() {
  speakTextButton.disabled = !transcript.value.trim();
  backspaceButton.disabled = !transcript.value;
  clearButton.disabled = !transcript.value && !latestDraft && !signResult.textContent;
}
function showCaption(draft: string) {
  updateCaption(draft);
  syncTranscriptControls();
}
function emit(text: string, phrase: boolean, play = true) {
  const out = transcript.value;
  transcript.value += phrase ? (out && !/\s$/.test(out) ? " " : "") + text + " " : text;
  signResult.textContent = text;
  syncTranscriptControls();
  syncReadAloud();
  if (phrase && play) speak(text);
}
const showTop = (p: Pred) => { $("top").textContent = p.top.map((t) => `${t.label} ${(t.p * 100).toFixed(0)}%`).join("  ·  "); };
function counts() {
  const counts = new Map<string, number>();
  for (const samples of [store.letters, store.phrases]) {
    for (const { label } of samples) counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  $("cnt").textContent = Array.from(counts, ([label, count]) => `${label}:${count}`).join("  ");
  const hasSamples = store.letters.length + store.phrases.length > 0;
  $<HTMLButtonElement>("exp").disabled = $<HTMLButtonElement>("clrs").disabled = !hasSamples;
  $<HTMLButtonElement>("train").disabled = store.letters.length < 2 && store.phrases.length < 2;
  $<HTMLInputElement>("mine").disabled = !knn.letters && !knn.phrases;
}

const letterHold = new LetterHold();
let lastLetter = "", lastHandT = 0;
function letters(h: Hands, now: number, width: number, height: number) {
  const hands = [h.left, h.right].filter(points => points !== null);
  if (!hands.length) {
    showTracking("Show your whole handshape in the camera.");
    if (now - lastHandT > CFG.releaseMs) { lastLetter = ""; letterHold.reset(); }
    return;
  }
  lastHandT = now;
  const km = mine("letters");
  const customModel = models.letters;
  const vector = rec?.kind === "letters" || km || customModel ? letterVec(h) : null;
  if (rec?.kind === "letters" && vector) {
    store.letters.push({ label: rec.label, v: Array.from(vector, r4) });
    if (--rec.left <= 0) { rec = null; setStatus("Saved"); saveStore(); }
    counts();
    return;
  }
  const p = !vector ? null : km ? predictKnn(km, vector) : customModel ? predict(customModel, vector) : null;
  if (p) showTop(p);
  if (p?.label === "_idle") lastLetter = "";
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

let seg: Float32Array[] = [], prev: Float32Array | null = null, moved = 0, stillSince = 0, lastSeen = 0, coolUntil = 0;
function resetPhrase() { seg = []; prev = null; moved = 0; stillSince = 0; }
function finish(now: number) {
  const frames = seg; resetPhrase(); coolUntil = now + CFG.cooldownMs;
  if (frames.length < CFG.minFrames) return;
  const x = resample(frames);
  if (rec && rec.kind === "phrases") { store.phrases.push({ label: rec.label, v: Array.from(x, r4) }); rec = null; setStatus("Saved"); counts(); saveStore(); return; }
  const run = customRun, epoch = phraseResultEpoch;
  const current = () => run === customRun && epoch === phraseResultEpoch;
  const done = (p: Pred) => {
    if (!current()) return;
    showTop(p);
    if (p.label !== "_idle" && p.conf >= CFG.phraseConf) emit(p.label, true);
  };
  const km = mine("phrases");
  if (km) done(predictKnn(km, x));
  else if (runOnnxPhrase) void runOnnxPhrase(x).then(done).catch(error => {
    if (current()) setStatus((error as Error).message);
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

let consensus = new RollingConsensus(), prefix = new CtcPrefix();
let rollingFrames: TrackedWordFrame[] = [], sequenceFrames: StreamFrame[] = [];
let sequenceLabels: string[] | undefined;
let sentenceModel: SentenceModelInfo | undefined;
let sentenceTurn: SentenceTurn | undefined;
let lastTranslatedSentence = "";
let bundledWords: string[] = [];
let displayedVocabulary: string[] = [];
const wordSearch = $<HTMLInputElement>("word-search");
let streamMotion = new SignMotion(), completedClip: SignClip | null = null;
let streamRequest: { id: number; at: number; epoch: number; clipStart?: number; finalSentence?: boolean } | null = null;
let streamEpoch = 0, lastSubmit = -Infinity, lastMovement = -Infinity, lastTracked = -Infinity;
let trackingStart = -Infinity, sequenceStart = -Infinity;
let words: string[] = [], lastAccepted = -Infinity;
const phraseIdleMs = 1150;

function resetStreamEvidence() {
  streamEpoch++;
  consensus = new RollingConsensus();
  prefix = new CtcPrefix();
  rollingFrames = [];
  sequenceFrames = [];
  sentenceTurn = sentenceModel ? new SentenceTurn(sentenceModel.frames) : undefined;
  streamMotion = new SignMotion();
  completedClip = null;
  lastSubmit = lastMovement = lastTracked = -Infinity;
  trackingStart = sequenceStart = -Infinity;
  $("candidate").textContent = "";
}

function acceptStreamWord(label: string, at: number) {
  words.push(label);
  lastAccepted = at;
  $("top").textContent = "";
  emit(label.toLowerCase(), true, false);
  showCaption(englishDraft(words));
}

function finishStreamPhrase(automatic: boolean) {
  if (!words.length) return;
  const draft = englishDraft(words, true);
  words = [];
  publishPhrase(draft, automatic);
  syncTranscriptControls();
}

function receiveStream(data: Exclude<RecognitionReply, { type: "ready" }>) {
  const request = streamRequest;
  if (!request || data.id !== request.id) return;
  streamRequest = null;
  if (request.epoch !== streamEpoch || translationPaused) return;
  if (data.type === "error") {
    if (sentenceModel || sequenceLabels) {
      if (sentenceModel) showCaption(lastTranslatedSentence);
      setSentenceModel(undefined);
      sequenceLabels = undefined;
      resetStreamEvidence();
      setVocabulary(bundledWords);
      $("stream-model").textContent = `Using the bundled word model. Continuous checkpoint stopped: ${data.message}`;
    } else $("candidate").textContent = data.message;
    return;
  }
  if (data.type === "sentence") {
    if (request.finalSentence) {
      if (data.text) {
        lastTranslatedSentence = data.text;
        emit(data.text, true, false);
        publishPhrase(data.text, true);
        syncTranscriptControls();
      } else showCaption(lastTranslatedSentence);
    } else if (data.text && data.text !== latestDraft) showCaption(data.text);
    return;
  }
  if (data.type === "sequence" && sequenceLabels) {
    const windowStart = request.at - (STREAM_WINDOW - 1) * STREAM_INTERVAL_MS;
    const firstStep = Math.max(STREAM_CONTEXT, Math.ceil((sequenceStart - windowStart) / STREAM_INTERVAL_MS));
    const stable = data.classes.slice(firstStep, -STREAM_CONTEXT);
    const firstTime = windowStart + firstStep * STREAM_INTERVAL_MS;
    const tokens = prefix.consume(stable, firstTime, STREAM_INTERVAL_MS, sequenceLabels);
    for (const token of tokens) {
      acceptStreamWord(token.label, request.at);
    }
    const latest = tokens[tokens.length - 1];
    if (latest) $("candidate").textContent = `${latest.label} · ${Math.round(latest.score * 100)}% model confidence`;
  }
  if (data.type === "result") {
    if (request.clipStart === undefined && request.at < trackingStart) return;
    const detection = data.label ? { label: data.label, score: data.score, strong: data.strong } : null;
    $("candidate").textContent = detection ? `Candidate: ${detection.label} · ${Math.round(detection.score * 100)}% model confidence` : "";
    if (request.clipStart !== undefined) {
      if (detection && lastAccepted < request.clipStart && consensus.confirmSegment(detection.label, request.clipStart)) {
        acceptStreamWord(detection.label, request.at);
      } else if (!detection || lastAccepted < request.clipStart) {
        $("top").textContent = "That sign was unclear. Check Supported words or sign it again.";
      }
    } else if (detection && consensus.update(detection, request.at)) acceptStreamWord(detection.label, request.at);
    else if (!detection) consensus.update(null, request.at);
  }
}

function liveStream(result: ReturnType<HolisticLandmarker["detectForVideo"]>, hands: HandSlots<NormalizedLandmark>, now: number) {
  const body = result.poseLandmarks[0];
  const frame = body ? wordFrame(body, hands, now) : null;
  const previous = rollingFrames[rollingFrames.length - 1];
  const moving = Boolean(frame && previous && now - previous.time < 260 && hasMotion(previous, frame));
  const segment = sentenceTurn || sequenceLabels ? null : streamMotion.observe(frame, now);
  if (segment) completedClip = segment;
  if (frame) {
    if (moving) {
      if (now - lastMovement >= 500) $("top").textContent = "";
      lastMovement = now;
    }
    if (now - lastTracked >= 950) {
      sequenceStart = now;
      prefix.release();
    }
    if (now - lastTracked >= 350) {
      trackingStart = now;
      consensus.release();
      rollingFrames = [];
      lastMovement = now;
    }
    lastTracked = now;
    rollingFrames.push(frame);
    while (now - rollingFrames[0].time > 1120) rollingFrames.shift();
  } else if (now - lastTracked >= 350) {
    rollingFrames = [];
    $("candidate").textContent = "";
  }
  showTracking(wordTrackingHint(body, hands, frame));

  if (now - Math.max(lastAccepted, lastMovement) >= phraseIdleMs && !streamRequest && !completedClip) finishStreamPhrase(true);

  const inputFrame = (sentenceTurn || sequenceLabels) && body
    ? streamFrame(body, hands[0] ?? [], hands[1] ?? [],
      result.faceLandmarks[0] ?? [], now)
    : null;
  if (sentenceTurn) {
    sentenceTurn.observe(inputFrame, moving, now);
    if (!worker || streamRequest) return;
    const request = sentenceTurn.take(now);
    if (!request) return;
    const { input, mask, final } = request;
    const id = ++nextWord;
    streamRequest = { id, at: now, epoch: streamEpoch, finalSentence: final };
    worker.postMessage({ type: "sentence", id, input, mask } satisfies RecognitionRequest, [input.buffer, mask.buffer]);
    return;
  }
  if (sequenceLabels && body) {
    if (inputFrame) sequenceFrames.push(inputFrame);
    while (sequenceFrames.length && now - sequenceFrames[0].time > STREAM_WINDOW * STREAM_INTERVAL_MS + 120) sequenceFrames.shift();
  }
  const interval = sequenceLabels ? 260 : 220;
  if (!worker || streamRequest || (!completedClip && now - lastSubmit < interval)) return;
  const id = ++nextWord;
  if (sequenceLabels) {
    // Let the model see blanks at the end of a signing turn.
    if (now - lastTracked > 950 || !sequenceFrames.length) return;
    const end = Math.floor(now / STREAM_INTERVAL_MS) * STREAM_INTERVAL_MS;
    const input = streamTensor(sequenceFrames, end);
    streamRequest = { id, at: end, epoch: streamEpoch };
    worker.postMessage({ type: "sequence", id, input } satisfies RecognitionRequest, [input.buffer]);
  } else if (completedClip) {
    const clip = completedClip;
    completedClip = null;
    if (lastAccepted >= clip.onset) return;
    const views = clipViews(clip.frames);
    streamRequest = { id, at: now, epoch: streamEpoch, clipStart: clip.onset };
    worker.postMessage({ type: "predict", id, views, review: false } satisfies RecognitionRequest, views.map(view => view.buffer));
  } else {
    if (!frame || !streamMotion.signing || now - lastMovement > 900 || rollingFrames.length < 4
      || now - rollingFrames[0].time < 320) return;
    const view = wordTensor(rollingFrames, 18);
    streamRequest = { id, at: now, epoch: streamEpoch };
    worker.postMessage({ type: "rolling", id, view } satisfies RecognitionRequest, [view.buffer]);
  }
  lastSubmit = now;
}

function showTracking(hint: string) {
  trackingHint = hint;
  showCameraFeedback();
}

function renderVocabulary() {
  const query = wordSearch.value.trim().toLowerCase();
  const words = displayedVocabulary.filter(word => word.toLowerCase().includes(query));
  $("vocabulary").textContent = words.length ? words.join(" · ") : "The word list has no match for this search.";
}

function setVocabulary(words: string[]) {
  displayedVocabulary = words;
  wordSearch.disabled = false;
  renderVocabulary();
}

wordSearch.oninput = renderVocabulary;

function setSentenceModel(info: SentenceModelInfo | undefined) {
  sentenceModel = info;
  sentenceTurn = info ? new SentenceTurn(info.frames) : undefined;
  $("word-guide").hidden = !usesHolistic(mode) || Boolean(info);
  $("transcript-title").textContent = info ? "Translated transcript" : "Transcript";
}

function resetWords() {
  worker?.terminate();
  worker = null;
  wordReady = false;
  activeWord = null;
  pendingWord = null;
  streamRequest = null;
  sequenceLabels = undefined;
  setSentenceModel(undefined);
  bundledWords = [];
  displayedVocabulary = [];
  wordSearch.disabled = true;
  $("vocabulary").textContent = "Start the camera to open the word list.";
  resetStreamEvidence();
  reviewCapture = null;
  captureButton.disabled = true;
  captureButton.textContent = "Record a sign";
  $("word-options").replaceChildren();
  $("top").textContent = "";
  motion = new SignMotion();
  showTracking("");
}

function startWords() {
  resetWords();
  setStatus("Loading live word model…");
  const instance = new Worker(new URL("./inference/recognition.worker.ts", import.meta.url), { type: "module" });
  worker = instance;
  instance.onmessage = ({ data }: MessageEvent<RecognitionReply>) => {
    if (worker !== instance) return;
    if (data.type === "ready") {
      wordReady = true;
      captureButton.disabled = mode !== "words" || translationPaused;
      bundledWords = data.words;
      sequenceLabels = data.sequenceLabels;
      setSentenceModel(data.sentenceModel);
      setVocabulary(sequenceLabels?.slice(1) ?? bundledWords);
      const modelStatus = sentenceModel ? `Sentence model: ${sentenceModel.name}. Captions may change until the turn ends.` : sequenceLabels
        ? "Continuous ISL checkpoint loaded."
        : data.sequenceIssue ? `Using the bundled word model. Continuous checkpoint could not load: ${data.sequenceIssue}`
          : "Pause briefly between signs for clearer captions.";
      $("stream-model").textContent = data.sentenceIssue ? `${modelStatus} Sentence checkpoint: ${data.sentenceIssue}` : modelStatus;
      if (!translationPaused) setStatus(mode === "stream" ? "Ready to sign." : "Sign one word, then pause briefly.", false);
    } else if (data.type === "error" && data.id === undefined) {
      setStatus(data.message);
    } else if (mode === "stream") {
      receiveStream(data);
    } else if (data.id === activeWord) {
      activeWord = null;
      captureButton.disabled = translationPaused;
      if (data.type === "result" && data.label) {
        emit(data.label.toLowerCase(), true);
        $("top").textContent = "";
      } else if (data.type === "result" && data.alternatives.length) {
        $("top").textContent = "Which sign did you make? Choose a match or select None of these.";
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
        $("top").textContent = data.type === "error" ? data.message : "That sign was unclear. Sign it again with your hands in view.";
      }
      setStatus("Ready for the next sign.", false);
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
  instance.postMessage({ type: "load", continuous: mode === "stream" } satisfies RecognitionRequest);
}

function sendWord(views: Float32Array[], review: boolean) {
  if (!worker) return;
  if (activeWord !== null) {
    if (!pendingWord || review) pendingWord = { views, review };
    else $("top").textContent = "Recognition is catching up. Pause before the next sign.";
    return;
  }
  activeWord = ++nextWord;
  captureButton.disabled = true;
  setStatus("Recognizing…");
  worker.postMessage({ type: "predict", id: activeWord, views, review } satisfies RecognitionRequest, views.map(view => view.buffer));
}

function classifyWord(clip: TrackedWordFrame[], review: boolean) {
  sendWord(clipViews(clip), review);
}

function clipViews(clip: TrackedWordFrame[]) {
  const trim = Math.floor(clip.length * 0.08);
  return [wordTensor(clip, 15), wordTensor(trim ? clip.slice(trim, -trim) : clip, 18)];
}

function finishReview() {
  if (!reviewCapture) return;
  const { frames } = reviewCapture;
  reviewCapture = null;
  captureButton.textContent = "Record a sign";
  if (frames.length < 6 || frames[frames.length - 1].time - frames[0].time < 250) {
    setStatus("Too few tracked frames. Keep your shoulders and hands visible and try again.");
    return;
  }
  classifyWord(frames, true);
}

function handTrackingHint(hands: HandSlots) {
  if (hands[0] && hands[1]) return "Tracking both hands";
  if (hands[0] || hands[1]) return "Tracking one hand";
  return "Bring your signing hands fully into view.";
}

function wordTrackingHint(body: Landmark2D[] | undefined, hands: HandSlots, frame: TrackedWordFrame | null) {
  if (!body) return "Move back to show your face and shoulders.";
  if ((hands[0] || hands[1]) && !frame) return "Face the camera so both shoulders are visible.";
  return handTrackingHint(hands);
}

function liveWords(body: Landmark2D[] | undefined, hands: HandSlots, now: number) {
  if (!wordReady) return;
  const frame = body ? wordFrame(body, hands, now) : null;
  showTracking(wordTrackingHint(body, hands, frame));
  if (reviewCapture) {
    if (frame) reviewCapture.frames.push(frame);
    if (now - reviewCapture.start >= 4000) finishReview();
    return;
  }
  if ($("word-options").childElementCount) return;
  const wasSigning = motion.signing;
  const clip = motion.observe(frame, now);
  if (clip) {
    classifyWord(clip.frames, false);
  } else if (wasSigning !== motion.signing && activeWord === null) {
    setStatus(motion.signing ? "Tracking your sign…" : "Sign one word, then pause briefly.", false);
  }
}

function step(now: number) {
  if (usesHolistic(mode) ? !holistic : !hand || (mode === "phrases" && !pose)) return false;
  const W = video.videoWidth, H = video.videoHeight;
  if (canvas.width !== W || canvas.height !== H) {
    canvas.width = W; canvas.height = H;
    handOverlay.reset();
  }
  const source = cameraInput.source(video, now);
  showCameraFeedback();
  if (!canvas.hidden) ctx.clearRect(0, 0, W, H);
  if (usesHolistic(mode) && holistic) {
    // Like the training pipeline, derive hands and upper-body points from the same view.
    const result = holistic.detectForVideo(source, now);
    const hands: HandSlots<NormalizedLandmark> = [
      usableHand(result.leftHandLandmarks[0]),
      usableHand(result.rightHandLandmarks[0]),
    ];
    if (!canvas.hidden) {
      drawBody(ctx, result.poseLandmarks[0], W, H);
      drawHands(ctx, handOverlay.update(hands, now), W, H);
    }
    if (translationPaused || !wordReady) showTracking(handTrackingHint(hands));
    else if (mode === "stream") liveStream(result, hands, now);
    else liveWords(result.poseLandmarks[0], hands, now);
    return true;
  }
  if (!hand) return false;
  const hr = hand.detectForVideo(source, now); // Mirroring only applies to the preview.
  const lms = hr.landmarks, hd = hr.handedness;
  const body = mode === "phrases" ? pose?.detectForVideo(source, now).landmarks[0] : undefined;
  const slots: HandSlots<NormalizedLandmark> = [undefined, undefined];
  lms.forEach((landmarks, i) => {
    const valid = usableHand(landmarks);
    if (!valid) return;
    let slot = hd[i]?.[0]?.categoryName === "Left" ? 0 : 1;
    if (slots[slot]) slot = 1 - slot;
    slots[slot] ??= valid;
  });
  if (!canvas.hidden) drawHands(ctx, handOverlay.update(slots, now), W, H);
  const pixelPoints = (points: NormalizedLandmark[] | undefined) =>
    points?.map(point => ({ x: point.x * W, y: point.y * H, z: point.z * W })) ?? null;
  const hands: Hands = { left: pixelPoints(slots[0]), right: pixelPoints(slots[1]) };
  showTracking(handTrackingHint(slots));
  let p6: Pt[] | null = null;
  if (body) p6 = [11, 12, 13, 14, 15, 16].map(k => ({ x: body[k].x * W, y: body[k].y * H, z: body[k].z * W }));
  if (!canvas.hidden && p6) {
    ctx.fillStyle = trackingColor;
    for (const point of p6) {
      ctx.beginPath();
      ctx.arc(point.x, point.y, 5, 0, 2 * Math.PI);
      ctx.fill();
    }
  }
  if (!translationPaused) {
    if (mode === "letters") letters(hands, now, W, H);
    else phrases(hands, p6, now);
  }
  return true;
}

const hasVideoFrameCallback = typeof video.requestVideoFrameCallback === "function";
let lastT = -1, trackedFrames = 0, fpsStart: number | null = null, frameCallback = 0;

function scheduleFrame() {
  frameCallback = hasVideoFrameCallback ? video.requestVideoFrameCallback(loop) : requestAnimationFrame(loop);
}

function loop(now: number, metadata?: VideoFrameCallbackMetadata) {
  const time = metadata?.mediaTime ?? video.currentTime;
  if (video.readyState >= 2 && video.videoWidth && video.videoHeight && time !== lastT && frameBudget.ready(now)) {
    lastT = time;
    const begin = performance.now();
    try {
      if (step(now)) {
        frameBudget.measure(performance.now() - begin);
        fpsStart ??= now;
        trackedFrames++;
        const elapsed = now - fpsStart;
        if (elapsed >= 1000) {
          $("fps").textContent = `${Math.round(trackedFrames * 1000 / elapsed)} tracking FPS`;
          trackedFrames = 0;
          fpsStart = now;
        }
      }
    } catch (error) {
      stop();
      setStatus(error instanceof Error ? error.message : "Tracking could not continue.");
      return;
    }
  }
  scheduleFrame();
}

async function start() {
  if (started) return; started = true;
  const run = ++cameraRun;
  translationPaused = false;
  const pauseButton = $<HTMLButtonElement>("pause-translation");
  pauseButton.textContent = "Pause";
  pauseButton.setAttribute("aria-label", "Pause recognition");
  const cameraButton = $("start");
  cameraButton.textContent = "Cancel";
  cameraButton.setAttribute("aria-label", "Cancel camera request");
  setStatus("Opening camera…");
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Open the app on localhost or an HTTPS address to use the camera.");
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 } },
      audio: false,
    });
    if (run !== cameraRun) { stream.getTracks().forEach(track => track.stop()); return; }
    stream.getVideoTracks()[0]?.addEventListener("ended", () => { if (run === cameraRun) stop(); });
    video.srcObject = stream; await video.play();
    if (run !== cameraRun) return;
    $("camera-state").textContent = "Live";
    $("camera-state").classList.add("live");
    $("camera-placeholder").hidden = true;
    lastT = -1;
    trackedFrames = 0;
    fpsStart = null;
    frameBudget.reset();
    cameraInput.reset();
    cameraButton.textContent = "Stop";
    cameraButton.setAttribute("aria-label", "Stop camera");
    pauseButton.hidden = pauseButton.disabled = false;
    activateMode();
    scheduleFrame();
  } catch (e) {
    if (run !== cameraRun) return;
    stop();
    if (e instanceof DOMException && e.name === "NotAllowedError") {
      setStatus("Camera access is blocked. Allow it in your browser, then select Start camera.");
    } else if (e instanceof DOMException && e.name === "NotFoundError") {
      setStatus("No camera found. Connect a camera, then select Start camera.");
    } else if (e instanceof DOMException && e.name === "NotReadableError") {
      setStatus("The camera is unavailable. Close other apps that use it, then try again.");
    } else {
      setStatus(e instanceof Error ? e.message : "Could not open the camera. Try again.");
    }
  }
}

function stop() {
  cameraRun++;
  customRun++;
  started = false;
  handOverlay.reset();
  finishStreamPhrase(false);
  if (sentenceModel) showCaption(lastTranslatedSentence);
  if (hasVideoFrameCallback) video.cancelVideoFrameCallback(frameCallback);
  else cancelAnimationFrame(frameCallback);
  resetWords(); resetPhrase(); rec = null;
  letterHold.reset(); lastLetter = ""; coolUntil = 0;
  (video.srcObject as MediaStream | null)?.getTracks().forEach(track => track.stop());
  video.srcObject = null;
  hand?.close(); pose?.close(); holistic?.close();
  hand = pose = null;
  holistic = null;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  stopPlayback();
  $("start").textContent = "Start camera";
  $("start").removeAttribute("aria-label");
  $("camera-state").textContent = "Off";
  $("camera-state").classList.remove("live");
  $("camera-placeholder").hidden = false;
  const pauseButton = $<HTMLButtonElement>("pause-translation");
  pauseButton.hidden = pauseButton.disabled = true;
  $("fps").textContent = "";
  cameraInput.reset();
  $("stream-model").textContent = "";
  setStatus("");
}

let alphabetLoad: Promise<void> | undefined;
let phraseLoad: Promise<void> | undefined;
function activateMode() {
  const run = cameraRun, requestedMode = mode, revision = customRun;
  const current = () => run === cameraRun && revision === customRun;
  setStatus("Loading tracking model…");
  trackerQueue = trackerQueue.then(async () => {
    if (!current()) return;
    visionFiles ??= FilesetResolver.forVisionTasks("/wasm").catch(error => { visionFiles = null; throw error; });
    const fs = await visionFiles;
    if (!current()) return;
    if (usesHolistic(requestedMode)) {
      if (!holistic) {
        const tracker = await HolisticLandmarker.createFromOptions(fs, {
          baseOptions: { modelAssetPath: "/models/gesturebridge-holistic-tracker.task", delegate: "CPU" },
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
        baseOptions: { modelAssetPath: "/models/gesturebridge-hand-tracker.task", delegate: "CPU" },
        runningMode: "VIDEO", numHands: 2,
      });
      if (!current()) { tracker.close(); return; }
      hand = tracker;
    }
    if (requestedMode === "phrases" && !pose) {
      const tracker = await PoseLandmarker.createFromOptions(fs, {
        baseOptions: { modelAssetPath: "/models/gesturebridge-pose-tracker.task", delegate: "CPU" },
        runningMode: "VIDEO", numPoses: 1,
      });
      if (!current()) { tracker.close(); return; }
      pose = tracker;
    }
    loadCustomModels(requestedMode, current);
  }).catch(error => {
    if (current()) setStatus(`Tracking could not start. ${error instanceof Error ? error.message : String(error)}`);
  });
}

function loadCustomModels(requestedMode: "letters" | "phrases", current: () => boolean) {
  setStatus(requestedMode === "letters" ? "Loading the alphabet model…" : "Loading custom phrase models…");
  if (requestedMode === "letters") {
    alphabetLoad ??= (async () => {
      models.letters = await loadModel("/models/gesturebridge-custom-letters.json", LETTER_DIM);
      if (!models.letters) pretrainedLetters = await loadPretrainedLetters();
    })().catch(error => {
      alphabetLoad = undefined;
      throw error;
    });
    void alphabetLoad.then(() => {
      if (current()) setStatus("Hold an ISL letter. Lower your hands to repeat it.", false);
    }).catch(error => {
      if (current()) setStatus(knn.letters
        ? "Hold an ISL letter. Lower your hands to repeat it."
        : (error as Error).message, !knn.letters);
    });
    return;
  }

  phraseLoad ??= (async () => {
    const { loadOnnx, predictOnnx } = await import("./inference/phrase-onnx");
    const model = await loadOnnx("/models/gesturebridge-custom-phrases.onnx", "/models/gesturebridge-custom-phrases.labels.json");
    if (model) runOnnxPhrase = input => predictOnnx(model, input);
    else models.phrases = await loadModel("/models/gesturebridge-custom-phrases.json", T * FRAME_DIM);
  })().catch(error => {
    phraseLoad = undefined;
    throw error;
  });

  void phraseLoad.then(() => {
    if (current()) setStatus(knn.phrases || models.phrases || runOnnxPhrase
      ? "Camera ready"
      : "Add a phrase model or record samples to use this mode.");
  }).catch(error => {
    if (current()) setStatus(`Phrase model could not start. ${(error as Error).message}`);
  });
}
function setMode(m: Mode) {
  if (mode === m) return;
  handOverlay.reset();
  finishStreamPhrase(false);
  if (sentenceModel) showCaption(lastTranslatedSentence);
  stopPlayback();
  customRun++;
  mode = m; rec = null; resetPhrase(); letterHold.reset(); lastLetter = "";
  resetWords();
  signResult.textContent = "";
  $("workspace-page").dataset.mode = m;
  syncTranscriptControls();
  syncReadAloud();
  $("stream-panel").hidden = m !== "stream";
  $("word-instructions").hidden = m !== "words";
  $("letter-guide").hidden = m !== "letters";
  $("samples").hidden = usesHolistic(m);
  if (video.srcObject) activateMode();
}
$("start").onclick = () => started ? stop() : void start();
$<HTMLInputElement>("low-light").onchange = event => {
  cameraInput.setEnabled((event.currentTarget as HTMLInputElement).checked);
  showCameraFeedback();
};
function syncLandmarkVisibility() {
  canvas.hidden = !showLandmarks.checked;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  handOverlay.reset();
}
showLandmarks.onchange = syncLandmarkVisibility;
syncLandmarkVisibility();
// Keep the selected mode consistent if the browser restores form values on reload.
modeSelect.value = mode;
modeSelect.onchange = () => setMode(modeSelect.value as Mode);
$("pause-translation").onclick = () => {
  if (!video.srcObject) return;
  translationPaused = !translationPaused;
  $("pause-translation").textContent = translationPaused ? "Resume" : "Pause";
  $("pause-translation").setAttribute("aria-label", translationPaused ? "Resume recognition" : "Pause recognition");
  captureButton.disabled = translationPaused || !wordReady;
  if (translationPaused) {
    phraseResultEpoch++;
    finishStreamPhrase(false);
    if (sentenceModel) showCaption(lastTranslatedSentence);
    resetStreamEvidence();
    motion = new SignMotion();
    activeWord = null;
    pendingWord = null;
    reviewCapture = null;
    captureButton.textContent = "Record a sign";
    $("word-options").replaceChildren();
    resetPhrase();
    letterHold.reset();
    rec = null;
    setStatus("Recognition paused.");
  } else setStatus("Recognition resumed.", false);
};
captureButton.onclick = () => {
  if (!wordReady) return;
  if (reviewCapture) { finishReview(); return; }
  if (activeWord !== null) return;
  reviewCapture = { start: performance.now(), frames: [] };
  motion = new SignMotion();
  $("top").textContent = "";
  $("word-options").replaceChildren();
  captureButton.textContent = "Show matches";
  setStatus("Sign one word, then select Show matches.");
};
$("space").onclick = () => {
  const { value, selectionStart, selectionEnd } = transcript;
  if (mode === "letters" && selectionStart === value.length) {
    speak(value.match(/\S+$/)?.[0] ?? "");
  }
  transcript.setRangeText(" ", selectionStart, selectionEnd, "end");
  syncTranscriptControls();
};
transcript.oninput = syncTranscriptControls;
syncTranscriptControls();
backspaceButton.onclick = () => {
  const { value, selectionStart, selectionEnd } = transcript;
  const previous = selectionStart === selectionEnd
    ? (Array.from(value.slice(0, selectionStart)).pop()?.length ?? 0)
    : 0;
  transcript.setRangeText("", selectionStart - previous, selectionEnd, "end");
  syncTranscriptControls();
};
clearButton.onclick = () => {
  phraseResultEpoch++;
  resetPhrase();
  letterHold.reset();
  transcript.value = ""; signResult.textContent = "";
  syncReadAloud();
  $("word-options").replaceChildren(); $("top").textContent = "";
  words = [];
  lastTranslatedSentence = "";
  activeWord = null;
  pendingWord = null;
  reviewCapture = null;
  captureButton.textContent = "Record a sign";
  motion = new SignMotion();
  resetStreamEvidence();
  clearCaption();
  captureButton.disabled = mode !== "words" || translationPaused || !wordReady;
  syncTranscriptControls();
  stopPlayback();
};
speakTextButton.onclick = () => speak(transcript.value, true);

const editTranscriptButton = $<HTMLButtonElement>("edit-transcript");
const transcriptPanel = $("transcript-details");

function showTranscript(open: boolean) {
  transcriptPanel.hidden = !open;
  editTranscriptButton.setAttribute("aria-expanded", String(open));
  editTranscriptButton.textContent = open ? "Close transcript" : "Edit transcript";
  (open ? transcript : editTranscriptButton).focus();
}

editTranscriptButton.onclick = () => showTranscript(transcriptPanel.hidden);
transcriptPanel.addEventListener("keydown", event => {
  if (event.key === "Escape") {
    event.preventDefault();
    showTranscript(false);
  }
});
$("rec").onclick = async () => {
  const label = ($("lab") as HTMLInputElement).value.trim();
  if (!video.srcObject) return setStatus("Start the camera first");
  if (mode === "words" || mode === "stream") return;
  if (translationPaused) return setStatus("Resume recognition before recording.");
  if (rec) return setStatus("A sample is already recording.");
  if (!label) return setStatus("Enter a label first");
  const kind = mode, run = cameraRun, revision = customRun;
  setStatus(mode === "letters" ? "Hold the sign…" : "Get ready…"); await sleep(1000);
  if (cameraRun !== run || customRun !== revision || mode !== kind || translationPaused || rec) return;
  if (mode === "phrases") { resetPhrase(); coolUntil = 0; setStatus("Go: sign, then lower your hands"); }
  rec = { label, kind: mode, left: mode === "letters" ? CFG.recFrames : 1 };
};
$("train").onclick = () => {
  knn.letters = buildKnn(store.letters, CFG.knnReject, CFG.knnK); knn.phrases = buildKnn(store.phrases, CFG.knnReject, CFG.knnK);
  counts();
  const n = (k: Knn | null) => (k ? `${k.X.length} samples` : "none");
  setStatus(`Trained from your samples: letters ${n(knn.letters)}, phrases ${n(knn.phrases)}`);
};
$("clrs").onclick = () => {
  store.letters = [];
  store.phrases = [];
  knn.letters = knn.phrases = null;
  localStorage.removeItem(recordingsKey);
  localStorage.removeItem(previousRecordingsKey);
  counts();
  setStatus("Samples cleared");
};
($("imp") as HTMLInputElement).onchange = async (e) => {
  const f = (e.target as HTMLInputElement).files?.[0]; if (!f) return;
  try {
    const samples = readRecordedSamples(JSON.parse(await f.text()));
    store.letters = store.letters.concat(samples.letters);
    store.phrases = store.phrases.concat(samples.phrases);
    counts();
    saveStore();
    setStatus("Imported");
  } catch {
    setStatus("Import failed: not a valid sample file");
  } finally {
    (e.target as HTMLInputElement).value = "";
  }
};
$("exp").onclick = () => {
  const a = document.createElement("a");
  const url = URL.createObjectURL(new Blob([JSON.stringify(store)], { type: "application/json" }));
  a.href = url;
  a.download = "gesturebridge-recordings.json";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 0);
};

loadStore(); counts();

const help = $("project-help");
const helpButton = $<HTMLButtonElement>("help-button");
const helpPanel = $("help-panel");
let helpPinned = false;

function showHelp(visible: boolean) {
  helpPanel.hidden = !visible;
  helpButton.setAttribute("aria-expanded", String(visible));
}

help.addEventListener("pointerenter", event => {
  if (event.pointerType === "mouse") showHelp(true);
});
help.addEventListener("pointerleave", event => {
  if (event.pointerType === "mouse" && !helpPinned) showHelp(false);
});
helpButton.onclick = () => {
  helpPinned = !helpPinned;
  showHelp(helpPinned);
};
document.addEventListener("click", event => {
  if (!help.contains(event.target as Node)) {
    helpPinned = false;
    showHelp(false);
  }
});
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !helpPanel.hidden) {
    helpPinned = false;
    showHelp(false);
  }
});
