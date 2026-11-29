# Develop GestureBridge

Complete the [setup procedure](../README.md#start-gesturebridge) first. Use Node.js 24 for setup. Node.js 22.18 can also run the project commands. On that version, npm can show a warning about the speech package.

## Check a web change

Run these commands from `web`.

```bash
npm run check
npm test
npm run build
```

The first command checks the TypeScript types. The second command runs the web tests. The third command puts the production build in `web/dist`.

## Preview the production build

1. If the development server uses port 5173, stop it.
2. If you did not build the app, run `npm run build` from `web`.
3. Run the command below from `web`.

   ```bash
   npm run preview -- --host 127.0.0.1 --port 5173 --strictPort
   ```

4. Open [127.0.0.1:5173](http://127.0.0.1:5173).
5. Select **Start camera**.

If you serve `web/dist` from another server, use localhost or HTTPS.

## Check a Python change

1. Complete the [Python setup procedure](model-tools.md#set-up-the-python-environment).
2. Run these commands from the repository root.

   ```bash
   uvx ruff check ml
   uvx ruff format --check ml
   uvx ty check --python .venv ml
   python -m unittest discover -s ml/tests
   python -m ml.evaluation.check_feature_parity
   ```

To check one file, replace `ml` in the first three commands with the file path. The project settings use Python 3.12 and a line length of 88 characters.

The feature check gives the same landmarks to Python and TypeScript. It compares the inputs that they give to the custom letter and phrase models. It checks missing hands, invalid shoulders, and the 16-frame phrase input.

## Check recognition with a webcam

1. Record the browser, device, model, and lighting.
2. If possible, use a signer who did not supply training samples.
3. Select **Fingerspelling**.
4. Try each letter five times.
5. Lower your hands between attempts.
6. Select **One word at a time**.
7. Open **Supported words** in **Session tools**.
8. Try each selected word five times.
9. Pause between attempts.

For each attempt, record the expected sign, the result, and the time from the end of the sign to the result. Record missed signs and incorrect results separately.

For each mode, spend 60 seconds without making signs. Count the results that the app shows during that time.

Repeat the test in dim light. Record if **Low-light assist** is on. To compare settings, use the same camera position and light level.

Clear **Show tracking dots**. Check that the app can still recognize signs. Select **Show tracking dots**. Check that the dots appear again.

Keep camera test results separate from results for saved landmarks.

## Send a change

Use the same input and output names in the model and the code that loads it. If you change a command or a control, update the documentation. Include the test results in the pull request. [Architecture](architecture.md)
