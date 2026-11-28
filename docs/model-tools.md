# Model tools for GestureBridge

Use these tools to check models. You can also prepare datasets and train optional classifiers. Run the commands from the repository root.

## Set up the Python environment

1. Install Python 3.12 and `uv`.
2. Create a virtual environment.
3. Activate the environment.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
```

On Windows PowerShell, use `.venv\Scripts\Activate.ps1` to activate the environment.

On Linux, install the CPU build of PyTorch first. This keeps the download smaller.

```bash
uv pip install --index https://download.pytorch.org/whl/cpu torch==2.9.1
```

Install the tools from the repository's [requirements.txt](../requirements.txt). This file includes the dependencies for model checks, dataset extraction, and custom training.

```bash
uv pip install -r requirements.txt
```

## Check the models

Run `npm run setup` from `web` first. Run the model check from the repository root.

```bash
python -m ml.evaluation.check_runtime
python -m ml.evaluation.check_runtime --low-light
python -m unittest discover -s ml/tests
```

The check uses a reference image and synthetic model inputs. It checks that the tracker finds hands and that the word model returns scores. Use `--image` to check a different image.

## List dataset files

Use `--list` to check the file counts before extraction. RealSign keeps the train, validation, and test splits. It skips the `Letters/` preview images.

```bash
python -m ml.datasets.extract_realsign --root /path/to/RealSign --list
python -m ml.datasets.extract_include --root /path/to/INCLUDE --list
python -m ml.datasets.extract_include --root /path/to/INCLUDE --signs "Hello,Thank you" --list
```

## Train optional models

1. Prepare the web assets before extraction.
2. Extract the data files.
3. Run the trainer for the model you need.
4. Rebuild the web app if you use the production build.

```bash
python -m ml.datasets.extract_realsign --root /path/to/RealSign
python -m ml.datasets.extract_include --root /path/to/INCLUDE --all
python -m ml.training.train_classifiers \
  --letters data/letters_realsign.npz --phrases data/phrases_include.npz
python -m ml.training.train_phrase_onnx --phrases data/phrases_include.npz
python -m ml.evaluation.compare_classifiers \
  --task letters --data data/letters_realsign.npz \
  --model web/public/models/gesturebridge-custom-letters.json
```

The trainers put their model files in `web/public/models`. Use `--rec` to add a sample file from the app. Use `--help` to see a tool's options.

The table shows the file names for custom models.

| Model | Files |
| --- | --- |
| Custom letters | `gesturebridge-custom-letters.json` |
| Custom phrases, JSON | `gesturebridge-custom-phrases.json` |
| Custom phrases, ONNX | `gesturebridge-custom-phrases.onnx` and `gesturebridge-custom-phrases.labels.json` |

## Audit word recognition

Use the OpenHands INCLUDE pose files, test split, and label map. The script records the correct labels, errors, and missing files. [OpenHands dataset guide](https://openhands.ai4bharat.org/en/latest/instructions/datasets.html) · [Test split and label map](https://github.com/AI4Bharat/OpenHands/tree/main/openhands/datasets/assets/include_metadata)

```bash
python -m ml.evaluation.audit_word_coverage \
  --poses /path/to/Pose_Signs --split /path/to/test_include.csv \
  --mapping /path/to/normalized_glosses.csv \
  --samples-per-word 1 --pad-frames 16 \
  --output /tmp/gesturebridge-word-coverage.json
```

This test used one saved clip for each available label. The model found the correct label for 246 of the 261 clips. The archive did not have the clip for SECOND NUMBER. The test measures model output on saved landmarks. It gives no measure of live webcam accuracy.

## Add a continuous model

Place `gesturebridge-stream.json` and `gesturebridge-stream.onnx` in `web/public/models`. Rebuild the web app for a production build.

- Set the JSON field `format` to `gesturebridge-ctc-v1`.
- Set `labels` to the ordered list of unique labels. Put `<blank>` first.
- Use float32 input `features` with shape `[1, 32, 380]`.
- Use float32 output `logits` with shape `[1, 32, vocabularySize]`.

Use the landmark order in [stream-features.ts](../web/src/recognition/stream-features.ts). The app samples at 15 frames per second. The model gives one output for each input frame.

## Add a sentence model

Place `gesturebridge-sentence.json` and `gesturebridge-sentence.onnx` in `web/public/models`. The app gives a valid sentence model priority over a continuous model.

| JSON field | Value |
| --- | --- |
| `format` | `gesturebridge-sentence-v1` |
| `name` | Name to show in the app |
| `frames` | A fixed frame count from 32 to 300 |
| `pieces` | A list of text strings in token order. Keep the spaces that the text needs. |
| `endToken` | Index of the end token |
| `minimumConfidence` | A number greater than 0 and no greater than 1 |

Use float32 `features` with shape `[1, frames, 380]`. Use int32 `frame_mask` with shape `[1, frames]`. Set the mask to zero for missing or added frames. Return `token_ids` as int32 or int64 with shape `[1, tokens]`. Use a maximum of 256 tokens. Return float32 `confidence` with shape `[1]`. Blank input must give no accepted text.

## Check an external sentence model

Use a local PoseT5 repository and its matching tokenizer. Prepare a CSV with `pose_file` and `text` columns. Set each `pose_file` path relative to `--poses`.

Use the Python environment from the setup steps. Install the additional packages below for this external model check.

```bash
uv pip install "transformers<5" pose-format sacrebleu sentencepiece
python -m ml.evaluation.evaluate_sentence_model \
  --checkout /path/to/iSign-t5-pose-to-text --model t5-small-motion \
  --tokenizer /path/to/t5-tokenizer --manifest /path/to/manifest.csv \
  --poses /path/to/pose-files --output /path/to/results.json
```

The earlier PoseT5 check used 12 saved pose clips. Both checkpoints gave text for blank input. Each checkpoint also gave text that did not match some signs. The app includes the isolated word model by default. [PoseT5](https://huggingface.co/manavdhamecha77/iSign-t5-pose-to-text) · [GloSL ISL test split](https://huggingface.co/datasets/pedroodb/glosl-isl/tree/7457955)

## Update local files

Run `npm run setup` from `web` after an update. Setup can rename compatible local files to the new `gesturebridge-*` names. If both names exist, setup keeps both files. The app uses the new name.
