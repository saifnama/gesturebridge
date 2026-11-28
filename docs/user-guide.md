# Use GestureBridge

Start the app with the [setup steps](../README.md#start-gesturebridge). Select **?** in the top-right corner to open help.

## Set up the camera

1. Select **Start camera**.
2. Give the browser permission to use the camera.
3. Move back until the camera can see your face, shoulders, and hands.
4. Select a mode under **What are you signing?**

| Mode | How to use it |
| --- | --- |
| **Signs in sequence** | Sign in view of the camera. Pause to finish the draft. The built-in model can miss signs in a sequence. |
| **One word at a time** | Open **Supported words** after the camera starts. Choose a word. Sign the word, then pause. |
| **Fingerspelling** | Hold a letter sign. Lower your hands before you repeat it. |
| **Custom phrases** | Load a [custom model](model-tools.md#train-optional-models). If you use samples instead, record or import them. Then select **Train from samples**. |

Select **Pause translation** to stop recognition while the camera stays on. Select **Stop camera** to turn off the camera.

Open **Camera settings** to hide the tracking dots. Clear **Show tracking dots**. The app continues to track and recognize signs.

## Read or hear your signs

- Select **Read caption aloud** to hear the draft in **Signs in sequence** mode.
- Open **Transcript** to edit the text. Select **Read transcript aloud** to hear it.
- Open **Speech settings** to turn on **Speak automatically**.
- Open **Session history** to see finished drafts from **Signs in sequence**. Select a draft to hear it again.
- Select **Hindi** to translate the English caption. This option needs the browser's Translator API and a local language model.

## When a sign does not appear

The green dots show the hand points that the camera tracker finds. The model can still miss a sign. The bundled word list does not include HELP.

| Problem | What to do |
| --- | --- |
| The camera does not start | Check the browser permission. Open the app on localhost or HTTPS. |
| The room is dark | Turn on **Low-light assist** in **Camera settings**. |
| A word does not appear | Open **Supported words** to check the word. Select **Check one sign** to see possible matches. |
| A letter does not appear | Open **Try the letter A**. Compare your hand position with the image. |
| A model does not load | Run `npm run setup` from `web`. Rebuild the app if you use the production build. |
