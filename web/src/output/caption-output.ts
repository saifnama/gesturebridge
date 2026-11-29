import { element as $ } from "../dom";
import { pauseOfflineSpeech, speakOffline, stopOfflineSpeech, unlockOfflineSpeech } from "./offline-speech";

const speakCaptionButton = $<HTMLButtonElement>("speak-caption");
const workspacePage = $("workspace-page");
const caption = $("sentence");
const latestSign = $("big");
export let latestDraft = "";
let latestHindi = "";
let captionRevision = 0;
let latestAutomatic: { phrase: string; at: number } | null = null;
let speakOn = false;
let speechPaused = false;

type Language = "en" | "hi";
type TranslationOptions = { sourceLanguage: "en"; targetLanguage: "hi" };
type Translator = { translate(text: string): Promise<string> };
const translatorApi = (window as Window & { Translator?: {
  availability(options: TranslationOptions): Promise<string>;
  create(options: TranslationOptions & { monitor(target: EventTarget): void }): Promise<Translator>;
} }).Translator;
const hindiOptions: TranslationOptions = { sourceLanguage: "en", targetLanguage: "hi" };
const hindiAvailability = translatorApi?.availability(hindiOptions).catch(() => "unknown");
if (hindiAvailability) {
  void hindiAvailability.then(availability => {
    $("caption-language-control").hidden = availability === "unavailable";
  });
}
let hindiTranslator: Translator | null = null;
let language: Language = "en";
let speechRevision = 0;
let lastPlayback: { text: string; lang: Language } | null = null;
function pickVoice(lang: Language) {
  if (!("speechSynthesis" in window)) return null;
  const voices = speechSynthesis.getVoices().filter(v => v.localService);
  return voices.find(v => v.lang === `${lang}-IN`) ?? voices.find(v => v.lang.split("-")[0] === lang) ?? null;
}
export function stopPlayback() {
  speechRevision++;
  stopOfflineSpeech();
  if ("speechSynthesis" in window) speechSynthesis.cancel();
}
function setPlaybackPaused(paused: boolean) {
  speechPaused = paused;
  $("pause-speech").textContent = paused ? "Resume speech" : "Pause speech";
  void pauseOfflineSpeech(paused).catch(() => { $("speech-status").textContent = "Could not change audio playback."; });
  if ("speechSynthesis" in window) {
    if (paused) speechSynthesis.pause();
    else speechSynthesis.resume();
  }
}
export function speak(t: string, manual = false, lang: Language = "en") {
  if (!t.trim() || (!manual && (!speakOn || speechPaused))) return;
  if (manual) {
    stopPlayback();
    if (speechPaused) setPlaybackPaused(false);
  }
  $("speech-status").textContent = "";
  lastPlayback = { text: t, lang };
  ($<HTMLButtonElement>("replay")).disabled = false;
  const voice = pickVoice(lang);
  if (!voice) {
    void speakOffline(t, lang).catch(error => {
      $("speech-status").textContent = error instanceof Error ? error.message : "Offline speech could not start.";
    });
    return;
  }
  const u = new SpeechSynthesisUtterance(t);
  u.voice = voice; u.lang = voice.lang;
  speechSynthesis.speak(u);
}
export function syncReadAloud() {
  const text = workspacePage.dataset.mode === "stream" ? latestDraft : latestSign.textContent;
  speakCaptionButton.disabled = !text?.trim();
}

function showCaptionText(text: string, lang: Language) {
  caption.lang = lang;
  caption.textContent = text;
  caption.parentElement?.scrollTo({ top: caption.parentElement.scrollHeight });
}

export function updateCaption(draft: string) {
  latestDraft = draft;
  latestHindi = "";
  const revision = ++captionRevision;
  showCaptionText(draft, "en");
  syncReadAloud();
  if (language !== "hi" || !hindiTranslator || !draft) return;
  return hindiTranslator.translate(draft).then(result => {
    if (revision === captionRevision) {
      latestHindi = result;
      showCaptionText(result, "hi");
    }
    return result;
  }).catch(() => {
    if (revision === captionRevision) $("translation-status").textContent = "Hindi is temporarily unavailable. Showing the English draft.";
  });
}

export function clearCaption() {
  latestAutomatic = null;
  updateCaption("");
}

export function publishPhrase(draft: string, automatic: boolean) {
  const translation = updateCaption(draft);
  const list = $("history");
  const item = document.createElement("li");
  const play = document.createElement("button");
  play.type = "button";
  play.textContent = draft;
  play.setAttribute("aria-label", `Read saved caption: ${draft}`);
  play.onclick = () => speak(draft, true);
  item.append(play);
  list.prepend(item);
  if (list.childElementCount > 20) list.lastElementChild?.remove();
  $("history-empty").hidden = true;
  if (!automatic || !speakOn || speechPaused
    || latestAutomatic && draft === latestAutomatic.phrase && performance.now() - latestAutomatic.at < 4000) return;
  const revision = speechRevision;
  const activeLanguage = language;
  const playPhrase = (value: string, lang: Language) => {
    if (revision !== speechRevision || language !== activeLanguage || !speakOn || speechPaused) return;
    latestAutomatic = { phrase: draft, at: performance.now() };
    speak(value, false, lang);
  };
  if (translation) {
    void translation.then(value => value ? playPhrase(value, "hi") : playPhrase(draft, "en"));
  } else playPhrase(draft, "en");
}

$("sp").onchange = (e) => {
  speakOn = (e.target as HTMLInputElement).checked;
  if (speakOn) void unlockOfflineSpeech().catch(() => {
    $("speech-status").textContent = "Select a read-aloud button when text appears.";
  });
  if (!speakOn) stopPlayback();
};
$("pause-speech").onclick = () => setPlaybackPaused(!speechPaused);
$("replay").onclick = () => { if (lastPlayback) speak(lastPlayback.text, true, lastPlayback.lang); };
let selectingLanguage = 0;
$<HTMLSelectElement>("output-language").onchange = async event => {
  const select = event.currentTarget as HTMLSelectElement;
  const revision = ++selectingLanguage;
  const status = $("translation-status");
  if (select.value === "en") {
    language = "en";
    status.textContent = "";
    updateCaption(latestDraft);
    return;
  }
  status.textContent = "Getting Hindi captions ready…";
  try {
    if (!translatorApi) throw new Error("Hindi translation requires a browser with on-device English to Hindi support.");
    if (await hindiAvailability === "unavailable") throw new Error("This browser cannot translate English to Hindi on this device.");
    if (revision !== selectingLanguage) return;
    hindiTranslator ??= await translatorApi.create({
      ...hindiOptions,
      monitor(target) {
        target.addEventListener("downloadprogress", event => {
          if (revision !== selectingLanguage) return;
          const loaded = (event as ProgressEvent).loaded;
          status.textContent = `Downloading the Hindi language model… ${Math.round(loaded * 100)}%`;
        });
      },
    });
    if (revision !== selectingLanguage) return;
    language = "hi";
    status.textContent = "";
    updateCaption(latestDraft);
  } catch (error) {
    if (revision !== selectingLanguage) return;
    status.textContent = error instanceof Error ? error.message : "Could not enable Hindi translation.";
    language = "en";
    select.value = "en";
    updateCaption(latestDraft);
  }
};
speakCaptionButton.onclick = () => {
  if (workspacePage.dataset.mode !== "stream") speak(latestSign.textContent ?? "", true);
  else if (language === "hi" && latestHindi) speak(latestHindi, true, "hi");
  else speak(latestDraft, true);
};
