# GestureBridge architecture

GestureBridge is a static web app. The browser controls the camera and runs the models. Python tools prepare datasets, train optional models, and check model output.

The web app, setup script, and web tests use TypeScript. Vite converts the web app to JavaScript for the browser. Node.js runs the setup script and web tests directly.

## Repository structure

```text
gesturebridge/
├── README.md
├── docs/
├── ml/
│   ├── datasets/
│   ├── evaluation/
│   ├── training/
│   └── tests/
├── requirements.txt
└── web/
    ├── public/
    │   ├── models/
    │   └── references/
    ├── scripts/
    ├── src/
    │   ├── main.ts
    │   ├── camera/
    │   ├── recognition/
    │   ├── inference/
    │   ├── output/
    │   └── styles/
    └── tests/
```

## Data flow

1. The app opens the webcam. The selected mode starts the applicable MediaPipe tracker.
2. The camera module limits the tracking frame rate. Low-light assist adjusts brightness for tracking. The app draws the hand points on the preview.
3. The recognition module changes the tracked points into model input.
4. The ONNX worker checks the input for word and continuous modes. The app checks letters and custom phrases locally.
5. The output module shows the text. It uses a local voice or the offline speech model for speech.

The [TypeScript feature code](../web/src/recognition/custom-features.ts) and the [Python feature code](../ml/features.py) use the same format for custom models.

## Assets

Run `npm run setup` from `web`. The setup script checks the word model and prepares the other assets. It checks the downloaded tracker and alphabet files with SHA-256.

The build copies `web/public` into `web/dist`. The browser loads the models from `/models/`. It loads references from `/references/`.

Keep the optional model files in `web/public/models`. See the [model tools guide](model-tools.md).
