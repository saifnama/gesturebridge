# GestureBridge

**Indian Sign Language to text and speech**

GestureBridge uses your webcam to recognize selected signs in Indian Sign Language (ISL). It shows the signs as text and can read the text aloud. You can check one word, spell a word letter by letter, or view a draft as you sign.

The bundled word model has 262 labels. The draft shows detected signs in the order you sign them. It does not translate ISL grammar. Your camera images stay on your device.

![GestureBridge before the camera starts. The screen shows Start camera and the live captions panel.](docs/images/gesturebridge.png)

## Start GestureBridge

Use Node.js 24 with npm. Use a browser with webcam access. The first setup needs an internet connection. It downloads the files that the app uses to find hands and recognize signs.

Use Python and [requirements.txt](requirements.txt) for the [optional model tools](docs/model-tools.md).

1. Open a terminal.
2. Run the commands below.

   ```bash
   git clone https://github.com/saifnama/gesturebridge.git
   cd gesturebridge/web
   npm ci
   npm run setup
   npm run dev -- --host 127.0.0.1 --port 5173 --strictPort
   ```

3. Open [127.0.0.1:5173](http://127.0.0.1:5173).

## Try your first sign

1. Select **Fingerspelling**.
2. Open **Try the letter A** to see the handshape.
3. Select **Start camera**.
4. Give the browser permission to use the camera.
5. Hold the handshape in view.
6. Look for **A** under **Last sign detected**.
7. Open **Transcript**.
8. Select **Read transcript aloud** to hear the result.

To try a word, select **One word at a time**. Open **Supported words** to choose a sign. Sign the word and pause.

## Find help

| If you want to… | Open… |
| --- | --- |
| Use each mode or fix a camera problem | [User guide](docs/user-guide.md) |
| Check a change or serve the production build | [Development guide](docs/development.md) |
| See how the camera, models, and speech work together | [Architecture](docs/architecture.md) |
| Check the models or train a custom classifier | [Model tools](docs/model-tools.md) |

## Credits and licenses

The word model comes from OpenHands. The alphabet model comes from SignLens. The letter A reference comes from RealSign. See [model sources and licenses](web/public/models/gesturebridge-models.md) and the [reference image notice](web/public/references/NOTICE.md).

The repository contains license notices for these assets. It has no separate license file for the app code.

## Report a problem

Open a [GitHub issue](https://github.com/saifnama/gesturebridge/issues). Include your browser, the mode you used, and the steps that caused the problem.
