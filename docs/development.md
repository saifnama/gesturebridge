# Develop GestureBridge

Complete the [installation steps](../README.md#start-gesturebridge) first. Use Node.js 24 for setup. Node.js 22.18 can also run the project commands. On that version, npm can show a warning about the speech package.

## Check a web change

Run these commands from `web`.

```bash
npm run check
npm test
npm run build
```

The first command checks the TypeScript types in the app, setup script, and web tests. The second command runs the web tests. Vite puts the build in `web/dist`.

## Preview the production build

1. Stop the development server if it uses port 5173.
2. Run `npm run build` from `web` if you did not build the app.
3. Run the preview command below from `web`.
4. Open [127.0.0.1:5173](http://127.0.0.1:5173).
5. Select **Start camera**.

```bash
npm run preview -- --host 127.0.0.1 --port 5173 --strictPort
```

Use localhost or HTTPS when you serve `web/dist` from another server.

## Check a Python change

Follow the [Python setup steps](model-tools.md#set-up-the-python-environment). Run the command below from the repository root.

```bash
python -m unittest discover -s ml/tests
python -m ml.evaluation.check_feature_parity
```

The feature check gives the same landmark data to Python and TypeScript. It compares custom letter and phrase model inputs. It checks both hand slots, missing hands, invalid shoulders, and the 16-frame phrase sample.

## Check recognition with a webcam

1. Record the browser, device, model, and lighting. Use a test signer whose samples are absent from the training data if you can verify this.
2. Open **Fingerspelling**. Try each letter five times. Lower your hands between attempts.
3. Open **One word at a time**. Select words from **Supported words**. Try each word five times. Pause between attempts.
4. For each attempt, record the expected sign, the text that appeared, and the time from the end of the sign to the text. Record misses and wrong signs separately.
5. In each mode, spend 60 seconds without signing. Rest your hands, talk, or reach for the mouse. Count signs that the app adds by error.
6. Repeat the same signs in dim light. Record whether **Low-light assist** is on. If you compare its settings, keep the camera position and the room light the same.
7. Clear **Show tracking dots**. Check that recognition can still add text. Turn the dots back on and check that they return.

Use the results to find signs that the app often confuses. Keep webcam results separate from results on saved landmarks.

## Send a change

Keep model input and output names in agreement with the loaders. Update the docs when you change a command or a control. Include the check results in your pull request.

See the [architecture guide](architecture.md) to find the files for each part of the app.
