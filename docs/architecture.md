# GestureBridge architecture

GestureBridge is a static Vite app. Webcam frames, recognition, and speech are processed on the user's device. Python tools prepare data, train optional checkpoints, and evaluate model files independently of the running app.

## Repository layout

```text
.
├── README.md
├── docs/
│   ├── architecture.md
│   └── model-tools.md
├── ml/
│   ├── datasets/           # RealSign and INCLUDE landmark extraction
│   ├── evaluation/         # Runtime checks, coverage, and model comparisons
│   ├── training/           # MLP and GRU training and export
│   ├── features.py         # Python implementation of the custom feature format
│   ├── paths.py            # Shared paths to browser assets
│   └── requirements.txt    # Additional training dependencies
├── requirements.txt        # Optional Python checks
└── web/
    ├── index.html          # UI markup and browser entry
    ├── public/
    │   ├── models/         # Bundled checkpoint, model notices, staged weights
    │   └── references/     # Reference handshape and attribution
    ├── scripts/            # Asset staging and checksum verification
    ├── src/
    │   ├── main.ts         # Camera, mode, and recognition lifecycle
    │   ├── dom.ts          # Shared typed element lookup
    │   ├── camera/         # Frame pacing, low light, landmarks, drawing
    │   ├── recognition/    # Feature formats and temporal decoding
    │   ├── inference/      # Model loaders, worker, classifier implementations
    │   ├── output/         # Captions, history, translation, and speech
    │   └── styles/
    └── tests/              # Node tests for browser modules
```

## Runtime flow

1. [The app entry point](../web/src/main.ts) opens the camera, manages the active tracker and recognition mode, and routes frames to the active recognizer.
2. [Camera modules](../web/src/camera/) control frame pacing and exposure, validate the detected hands, and draw the landmark overlay. Recognition consumes the detector's validated landmarks.
3. [Recognition modules](../web/src/recognition/) convert landmarks to the active model's feature format. The word features and streaming features represent different model inputs. Keep the [Python custom features](../ml/features.py) in sync with the [browser custom features](../web/src/recognition/custom-features.ts) when changing the custom classifier format.
4. [Inference modules](../web/src/inference/) classify prepared inputs. The recognition worker runs ONNX inference for continuous preview and live words. Fingerspelling and custom phrases use their existing local classifiers.
5. [Output modules](../web/src/output/) display captions and history, manage on-device Hindi translation, and play speech using local voices or the offline synthesizer. The entry point coordinates transcript editing with recognition state.

## Asset and tool boundaries

From `web`, `npm run setup` verifies the committed word checkpoint and stages the remaining models, WebAssembly runtimes, and speech assets under `public/`. Runtime asset URLs stay under `/models/`, `/references/`, `/wasm/`, `/ort/`, and `/espeak-ng-data/`. Vite copies these assets into the static build. Keep local models in `web/public/models` when adding custom classifiers.

Run Python tools from the repository root with `python -m ml.<group>.<tool>`. Their shared asset paths resolve relative to the repository. See [model tools](model-tools.md) for commands and the model input and output contracts.
