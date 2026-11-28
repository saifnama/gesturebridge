# Live ISL to text and speech

GestureBridge recognizes Indian Sign Language signs from a webcam and reads an editable transcript aloud. The default **Continuous preview** processes overlapping clips while the camera runs. Setup needs internet access on a fresh install. The bundled recognition and speech models run on the CPU in the browser without an account, API key, or training.

## Run the web app

Use Node.js 22.18 or newer with npm, and a browser with webcam access. Run these commands from the project root, which is `isl-mvp` in the `ISL` workspace.

```bash
cd web
npm ci
npm run setup
npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
```

Open [127.0.0.1:5173](http://127.0.0.1:5173), click **Start camera**, and allow webcam access. The model and camera tracking run in the browser. Stop the local web server with `Ctrl+C`.

For a production preview, stop the dev server and run these commands from `web`.

```bash
npm run build
npm run preview -- --host 127.0.0.1 --port 5173 --strictPort
```

The built `web/dist` directory can also be served by any static web server. Use localhost or HTTPS for camera access.

If `npm` is missing and you already have `pnpm`, install dependencies with `pnpm dlx npm@11 ci`. Then use `node scripts/setup-assets.mjs` to prepare the assets and `node node_modules/vite/bin/vite.js` to launch the app.

## Use the app

- **Continuous preview** starts with the camera. Keep your face, shoulders, and signing hands in view. Confirmed labels appear in the editable transcript and update the sentence draft. A pause finalizes the phrase and adds it to session history. Use **Pause translation** to keep the camera on and suspend recognition.
- **Fingerspelling** recognizes held ISL letters A–Z. Open **Fingerspelling example** to compare with the included reference. Hold a letter steady, lower your hands before repeating the same letter, and press **Space** under **Transcript** between words.
- **Low-light assist** is on by default. It meters the center of the camera image and brightens the input to the tracker when that area is dark. The webcam preview shows the original image. If the app reports very dark conditions, light the front of your face and hands.
- **Live words** uses 262 distinct labels. Keep your face, shoulders, and signing hands in view. Sign one word and pause briefly. Search **Supported words** to check coverage before trying a sign. **Try one word** → **Check sign** shows possible matches for review. The bundled vocabulary excludes some everyday words, including HELP. Unfamiliar signs can resemble supported signs to the model and produce false matches.
- **Speak caption** reads the latest draft. **Speak text** reads the edited transcript. **Speak automatically** reads finished phrases in Continuous preview, individual signs in Live words, and completed fingerspelled words. The **Replay** button repeats the most recent playback. The app prefers installed local voices and falls back to Spellophone/eSpeak NG. [Spellophone](https://github.com/Spelling-Creator/spellophone)
- Choose **Hindi** to translate the English sentence draft using a supported browser's on-device Translator API. The browser may need to download its language model first. English remains available if the browser lacks this capability. [Browser Translator API](https://developer.chrome.com/docs/modern-web-guidance/guides/built-in-ai/translator)

The bundled OpenHands ST-GCN was trained on isolated INCLUDE signs. Overlapping clips help process a turn without button presses, but signs can be missed, misidentified, or repeated when tracking drops. The English draft preserves the order of detected labels with capitalization and punctuation. It does not translate ISL grammar or infer missing words. Recognition accuracy on natural signing and unseen webcam users has yet to be established.

## Camera and recognition checks

The app schedules work on incoming video frames when the browser supports it. Camera analysis is capped at 24 frames per second and reduces its rate when tracking is expensive. Model inference runs in a Web Worker. The **tracking FPS** counter counts analyzed frames, so it can differ from the camera's preview rate.

The green dots and lines show the hands detected in the current frame. The overlay smooths small jumps, clears a hand when tracking is lost, and leaves the model's input unsmoothed. Cropped or unusable hand detections are discarded. In modes that use Holistic, the word model keeps MediaPipe's left and right hand assignments, including when the wrists cross. A visible hand skeleton does not confirm that the sign was recognized.

The bundled word model scores each rolling clip once and checks for agreement across successive clips. A completed motion uses two views and needs a matching earlier estimate from that motion before adding a caption. When evidence is incomplete or disagrees, check the uncertainty message under the camera. In a Firefox worker-only test on 15 pose windows, median rolling inference dropped from 185 ms to 110 ms. These timings exclude camera processing and the time spent signing.

If the video opens and green dots appear but text is missing, check the message under the camera. In Fingerspelling, try the reference A. In Live words, check that the sign is in the vocabulary and try the single-word review. If a model is missing, rerun `npm run setup` and rebuild before serving `web/dist`.

## Development

From `web`, run `npm run check` for TypeScript, `npm test` for the browser logic tests, and `npm run build` to verify the production bundle.

See the [architecture and directory tree](docs/architecture.md) for ownership of the camera, recognition, inference, and output code. See the [model tooling guide](docs/model-tools.md) for optional Python setup with `uv` and `requirements.txt`, dataset extraction, training, and model evaluation.
