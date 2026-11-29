# GestureBridge architecture

GestureBridge is a static web app. The browser controls the camera and runs the models. The optional Python tools prepare datasets, train models, and check model output.

The web app, setup script, and web tests use TypeScript. Vite converts the web app to JavaScript. Node.js runs the setup script and web tests.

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

1. The app opens the camera. The selected mode determines which MediaPipe tracker and model the app uses.
2. The camera module limits the tracking frame rate. **Low-light assist** can increase the brightness of the frames that the tracker uses.
3. The tracker finds points in each frame. These points are landmarks. The app can show the hand points on the preview.
4. The recognition module converts landmarks to model input. The ONNX worker checks input for the word and continuous models. The main browser thread checks letters and custom phrases.
5. The output module shows the result. It uses a local browser voice or the offline speech engine to read the text aloud.

The TypeScript code and the Python code use the same feature format for custom models. [TypeScript feature code](../web/src/recognition/custom-features.ts) · [Python feature code](../ml/features.py)

See the [development guide](development.md) for checks on the web and Python code.

## Model and runtime files

Run `npm run setup` from `web`. The setup script uses SHA-256 to check the included word model and the downloaded tracker and alphabet files.

Vite copies files from `web/public` to `web/dist` during the build. The browser loads the models from `/models/`. It loads the reference images from `/references/`.

Put optional model files in `web/public/models`. [Model tools](model-tools.md)
