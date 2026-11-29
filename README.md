# GestureBridge

**Indian Sign Language to text and speech**

GestureBridge uses your camera to recognize ISL letters and words. It shows the result as text and can read it aloud. The camera images stay on your device.

The included word model has 262 labels. **Signs in sequence** displays the signs in the order that the app recognizes them. The included model does not translate ISL grammar.

![GestureBridge with the camera off. The screen shows Start camera and the result panel.](docs/images/gesturebridge.png)

## Start GestureBridge

Use Node.js 24 with npm. Use a browser that has access to your camera. The first setup needs an internet connection to get the model files.

1. Open a terminal.
2. Run the commands below.

   ```bash
   git clone https://github.com/saifnama/gesturebridge.git
   cd gesturebridge/web
   npm ci
   npm run setup
   npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
   ```

3. Open [127.0.0.1:5173](http://127.0.0.1:5173) in the browser.

### Start with Bun

If Bun is installed, you can use it for setup and to start the app. From `gesturebridge/web`, run these commands before you open the app.

```bash
bun install
bun run --bun setup
bun run --bun dev --host 127.0.0.1 --port 5173 --strictPort
```

## Recognize the letter A

1. Select **Fingerspelling** in **Mode**.
2. Open **Try the letter A** to see the hand position.
3. Select **Start camera**.
4. Give the browser permission to use the camera.
5. Hold the hand position in view.
6. Look for **A** in the result panel.
7. To hear the result, select **Read aloud**.

To try words, select **One word at a time**. Open **Supported words** in **Session tools**. Make a sign from the list. Pause briefly after the sign. See the [user guide](docs/user-guide.md) for camera and speech controls.

## Word recognition test

The word model gave the correct first result on **749 of 816 saved test clips (91.8%)**. It recognized **258 of its 262 labels** at least once. This test used saved landmarks. Webcam accuracy remains unverified. See the [test procedure](docs/model-tools.md#audit-word-recognition).

## Project documentation

| Document | Contents |
| --- | --- |
| [User guide](docs/user-guide.md) | Camera controls, recognition modes, speech, and troubleshooting |
| [Development guide](docs/development.md) | Tests and production build |
| [Architecture](docs/architecture.md) | App modules and data flow |
| [Model tools](docs/model-tools.md) | Dataset preparation, model training, and model checks |

The optional model tools use Python and the packages in [requirements.txt](requirements.txt).

## Credits and licenses

OpenHands supplies the word model. SignLens supplies the alphabet model. RealSign supplies the reference image for the letter A. [Model sources and licenses](web/public/models/gesturebridge-models.md) · [Reference image notice](web/public/references/NOTICE.md)

The repository includes license notices for these files. The app code has no separate license file.

## Report a problem

Open a GitHub issue. Include the browser name, the recognition mode, and the steps that cause the problem. [GitHub issues](https://github.com/saifnama/gesturebridge/issues)
