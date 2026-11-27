# Live ISL to text and speech

The app recognizes held Indian Sign Language letters and individual word signs from a webcam. It runs the pretrained models in the browser, shows an editable transcript, and can read it aloud. Setup needs an internet connection on a fresh install. Once the assets are staged, webcam inference and speech run locally. The pretrained modes require no training or API key.

## Set up with `uv` and a Python venv

Use Python 3.12, `uv`, Node.js 22.18 or newer with npm, and a browser with webcam access. Firefox was used for the browser replay checks. On Linux and macOS, run these commands from the directory containing this README. In the `ISL` workspace, that directory is `isl-mvp`.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

On Windows PowerShell use `.venv\Scripts\Activate.ps1` in place of `source`. If Python 3.12 is already installed, `python3.12 -m venv .venv` also creates the environment. The requirements file installs the tools for the Python asset check. The browser handles recognition itself.

## Build and run

From the project root with the venv active:

```bash
cd web
npm ci
npm run setup
npm run build
cd ..
python check_runtime.py
python -m http.server 5173 --bind 127.0.0.1 --directory web/dist
```

Open [127.0.0.1:5173](http://127.0.0.1:5173) and allow camera access when you click **Start camera**. Stop the server with `Ctrl+C`. For development, run `npm run dev` in `web` after setup and open the URL printed by Vite. Use one server on port 5173 at a time.

If `npm` is missing and you already have `pnpm`, run `pnpm dlx npm@11 ci` from `web`, then use `node scripts/setup.mjs` for setup and `node node_modules/vite/bin/vite.js build` for the build.

## Use the app

- **Fingerspelling** recognizes held ISL letters A–Z. Open **Check your handshape with ISL A** to compare with the included reference. Hold a letter steady, lower your hands before repeating the same letter, and press **Space** between words.
- **Live words** uses a fixed vocabulary of 262 distinct labels. Keep your face, shoulders, and signing hands in view. Sign one word and pause briefly. Open **Supported words** to check coverage. If a sign is missed, **Try one word** → **Check sign** shows possible matches for you to review.
- **Speak text** reads the edited transcript. **Speak automatically** reads accepted word signs and completed fingerspelled words. The app prefers an installed local English voice and falls back to Spellophone/eSpeak NG. [Spellophone](https://github.com/Spelling-Creator/spellophone)

Recognition can miss or mislabel signs on a live webcam. The word classifier treats each sign as a separate clip. Fluent, continuous sentence translation is outside the current app's scope.

## Verify the installation

From the project root with the venv active:

```bash
python check_runtime.py
python check_runtime.py --image /path/to/a/local-hand-photo.jpg
```

The default check detects hands in the bundled ISL A photo and runs the word model on synthetic input at two clip lengths. It opens no webcam and checks setup and model compatibility. Actual sign accuracy can be checked in the app.

From `web`, run `npm run check` for TypeScript and `npm test` for the recognition tests.

If the video opens and green dots appear but text is missing, check the message under the camera. In Fingerspelling, try the reference A. In Live words, check that the sign is in the vocabulary and try the single-word review. If a model is missing, rerun `npm run setup` and rebuild before serving `web/dist`.

## Model and folder notes

- `web/scripts/setup.mjs` verifies the pretrained assets and reuses the matching hand and pose trackers from a sibling `GestureBridge/models` directory when available. A standalone checkout downloads those trackers from MediaPipe.
- `web/public/models` contains the bundled OpenHands word checkpoint and the alphabet assets staged during setup. See [model provenance](web/public/models/ISL-MODEL.md).
- `ml/` contains optional scripts for collecting data, training, and evaluating custom models. Its [requirements](ml/requirements.txt) add training dependencies to the Python check environment. Trained `letters.json`, `phrases.json`, or `phrases.onnx` plus `phrases.labels.json` are read from `web/public/models`. After adding a custom model, rebuild if you are serving `web/dist`.
