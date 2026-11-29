# Use GestureBridge

Start the app with the [setup procedure](../README.md#start-gesturebridge). To open help, select **?** in the top-right corner.

## Start the camera

1. Select **Start camera**.
2. Give the browser permission to use the camera.
3. Move back until your face, shoulders, and hands are in view.
4. Select an option in **Mode**.

| Mode | Operation |
| --- | --- |
| **Signs in sequence** | The app shows a draft as you sign. To finish the draft, pause. The included word model can miss signs in a sequence. |
| **One word at a time** | The app checks each sign after a short pause. Open **Session tools**. Open **Supported words**. Find a word in the list. |
| **Fingerspelling** | Hold a letter sign in view. To repeat the same letter, lower your hands first. |
| **Custom phrases** | Use a [custom model](model-tools.md#train-optional-models) or use your samples to train a model. |

Select **Pause** to stop recognition while the camera stays on. Select **Resume** to start recognition again. Select **Stop** to turn off the camera.

## Read or hear the result

- To hear the current result, select **Read aloud**.
- To change the transcript, select **Edit transcript**.
- To hear the transcript, select **Read transcript aloud**.
- To hear results automatically, open **Session tools**. Open **Speech settings**. Select **Speak results automatically**.
- In **Fingerspelling**, use **Add space** at the end of a word to hear it when automatic speech is on.
- To hear a saved draft from **Signs in sequence**, open **Session history** in **Session tools**. Select a caption. The app reads the saved English text.

### Show captions in Hindi

In **Signs in sequence**, select **Hindi** in the caption language menu.

The menu appears if your browser can translate English to Hindi on your device. On first use, the browser can download a language model. The transcript keeps the original text.

## Use your samples

1. Select **Custom phrases** or **Fingerspelling**.
2. Open **Session tools**.
3. Open **Record your own samples**.
4. Add at least two letter samples for **Fingerspelling** or two phrase samples for **Custom phrases**.
5. Select **Train from samples**.
6. Make sure **Use my trained samples** is selected.

To add a new sample, enter a **Sign label**. Select **Record**. Follow the instructions on the screen. To add saved samples, use **Import samples**.

## Correct recognition problems

The green dots show the hand points that the camera tracker finds. The model can miss a sign even when the dots are visible. The included word list does not include HELP.

| Problem | Action |
| --- | --- |
| The camera does not start | Check the browser permission. Open the app on localhost or HTTPS. |
| The room is dark | Open **Camera settings**. Select **Low-light assist**. |
| The tracking dots are in the way | Open **Camera settings**. Clear **Show tracking dots**. The app continues to track and recognize signs. |
| A word does not appear | Open **Session tools**. Open **Supported words**. Check that the word is in the list. |
| A letter does not appear | Open **Try the letter A**. Compare your hand position with the image. |
| A model does not load | Run `npm run setup` from `web`. If you use the production build, build the app again. |

### Check one sign

1. Select **One word at a time**.
2. Select **Record a sign**.
3. Make the sign.
4. Select **Show matches**.
5. Select the correct match or select **None of these**.
