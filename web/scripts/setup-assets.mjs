// Stage local runtimes, verify the bundled checkpoint, and fetch supporting files.
import { cpSync, mkdirSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { createHash } from "node:crypto";
mkdirSync("public/models", { recursive: true });
cpSync("node_modules/@mediapipe/tasks-vision/wasm", "public/wasm", { recursive: true });
mkdirSync("public/ort", { recursive: true });
for (const f of ["ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"])
  cpSync(`node_modules/onnxruntime-web/dist/${f}`, `public/ort/${f}`);   // ONNX Runtime Web WASM backend
const speechPackage = "node_modules/@spelling-creator/spellophone";
mkdirSync("public/espeak-ng-data", { recursive: true });
for (const file of ["core.bin.gz", "en_dict.gz", "hi_dict.gz", "manifest.json"]) {
  cpSync(`${speechPackage}/espeak-ng-data/${file}`, `public/espeak-ng-data/${file}`);
}
cpSync(`${speechPackage}/LICENSE`, "public/espeak-ng-data/LICENSE.txt");
const base = "https://storage.googleapis.com/mediapipe-models";
const wordSource = "https://raw.githubusercontent.com/varshan-17/signbridge-isl/88dc3e5ed0f9609bf103252299b133d8045da780/public/models";
const sha256 = data => createHash("sha256").update(data).digest("hex");
const bundledModel = "public/models/isl-live-stgcn.onnx";
if (!existsSync(bundledModel) || sha256(readFileSync(bundledModel)) !== "8b38d34e7e66802b5e359f5a8eefe1ce3ad4ad5ba79fbfdb0bff1edee9104bc0") {
  throw new Error(`Missing or invalid bundled checkpoint: ${bundledModel}`);
}
const files = {
  "holistic_landmarker.task": `${base}/holistic_landmarker/holistic_landmarker/float16/1/holistic_landmarker.task`,
  "hand_landmarker.task": `${base}/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`,
  "pose_landmarker_lite.task": `${base}/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task`,
  "isl-words.json": `${wordSource}/isl-words.json`,
  "isl-letters.json": `${wordSource}/isl-letters.json`,
  "isl-letters.bin": `${wordSource}/isl-letters.bin`,
  "isl-letter-examples.json": `${wordSource}/isl-letter-examples.json`,
  "OpenHands-LICENSE.txt": `${wordSource}/LICENSE.txt`,
};
const checksums = {
  "holistic_landmarker.task": "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8",
  "hand_landmarker.task": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
  "pose_landmarker_lite.task": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
  "isl-words.json": "09f6c5689616dcc49d1d8d6244faf475fb5e1b2c2c20e94191c86c7ce2256951",
  "isl-letters.json": "969363bfc6ccef24f4f1395156be480fb227fed6a10112e05770dffaff4af9fe",
  "isl-letters.bin": "d8bc8ab764a626f73f3b03a60b571e9bb4f3b79a8d57a15eecdbb7d8deb1e81f",
  "isl-letter-examples.json": "9d7e00c50e52c129c6fed523ec108b5fd90c726a404bd9b5ebf430137abeb3d1",
};
const sharedTrackers = new Set(["hand_landmarker.task", "pose_landmarker_lite.task"]);
for (const [name, url] of Object.entries(files)) {
  const p = `public/models/${name}`;
  const expected = checksums[name];
  const matches = data => !expected || sha256(data) === expected;
  if (existsSync(p) && (!expected || matches(readFileSync(p)))) { console.log("have", name); continue; }
  if (sharedTrackers.has(name)) {
    const siblingAsset = new URL(`../../../GestureBridge/models/${name}`, import.meta.url);
    if (existsSync(siblingAsset)) {
      const data = readFileSync(siblingAsset);
      if (matches(data)) {
        writeFileSync(p, data);
        console.log("reused GestureBridge", name);
        continue;
      }
    }
  }
  const r = await fetch(url, { signal: AbortSignal.timeout(60000) });
  if (!r.ok) throw new Error(`download failed ${name}: ${r.status}`);
  const data = Buffer.from(await r.arrayBuffer());
  if (!matches(data)) throw new Error(`checksum mismatch ${name}`);
  writeFileSync(p, data);
  console.log("downloaded", name);
}
