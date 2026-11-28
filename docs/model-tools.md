# Model tools

## Optional Python checks

Use Python 3.12 and `uv` to run the model checks from the project root.

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
python -m ml.evaluation.check_runtime
python -m ml.evaluation.check_runtime --image /path/to/a/local-hand-photo.jpg
python -m ml.evaluation.check_runtime --low-light
```

On Windows PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. If Python 3.12 is already installed, `python3.12 -m venv .venv` also creates the environment.

The default check detects hands in the bundled ISL A photo and runs the word model on synthetic input at two clip lengths. The optional low-light check compares hand detection on dimmed versions of the same photo. These checks open no webcam. Actual sign accuracy can be checked in the app.

## Prepare data and train custom classifiers

Run the setup command in `web` first to stage the MediaPipe tracker files. Activate the Python environment from the previous section and install the training requirements. Run these commands from the repository root.

```bash
uv pip install -r ml/requirements.txt
python -m ml.datasets.extract_realsign --root /path/to/RealSign
python -m ml.datasets.extract_include --root /path/to/INCLUDE --all
python -m ml.training.train_classifiers \
  --letters data/letters_realsign.npz --phrases data/phrases_include.npz
python -m ml.evaluation.compare_classifiers \
  --task letters --data data/letters_realsign.npz --model web/public/models/letters.json
```

The extractors write sample files to `data/` by default. Use `--rec` with the training commands to include a JSON export from the app. Use `python -m ml.training.train_phrase_onnx --phrases data/phrases_include.npz` to export the optional GRU phrase classifier. Add `--help` to any of these commands to see its options.

## Audit word recognition

The model audit checked one held-out clip per available label. With 16 zero frames after the normalized clip, the model's top choice matched **246 of 261** available labels. The official archive lacks the **SECOND NUMBER** recording listed in its split. This benchmark starts from the dataset's saved landmarks and measures the model, so webcam performance needs a separate replay test. [OpenHands dataset and split](https://openhands.ai4bharat.org/en/latest/instructions/datasets.html)

The [word coverage script](../ml/evaluation/audit_word_coverage.py) lists correct matches, errors, and missing fixtures per label. It returns a nonzero exit code if any clip is wrong or any label lacks a fixture. Use the extracted `Pose_Signs` folder from the official OpenHands INCLUDE pose release and the authors' test split and label mapping. [OpenHands INCLUDE metadata](https://github.com/AI4Bharat/OpenHands/tree/main/openhands/datasets/assets/include_metadata)

```bash
python -m ml.evaluation.audit_word_coverage \
  --poses /path/to/Pose_Signs --split /path/to/test_include.csv \
  --mapping /path/to/normalized_glosses.csv \
  --samples-per-word 1 --pad-frames 16 --output /tmp/isl-word-coverage.json
```

## Model and folder notes

- `web/scripts/setup-assets.mjs` verifies the pretrained assets and reuses the matching hand and pose trackers from a sibling `GestureBridge/models` directory when available. A standalone checkout downloads those trackers from MediaPipe.
- `web/public/models` contains the bundled OpenHands word checkpoint and the alphabet assets staged during setup. See [model provenance](../web/public/models/ISL-MODEL.md).
- `ml/` contains optional scripts for collecting data, training, and evaluating custom models. Its [requirements](../ml/requirements.txt) add training dependencies to the Python check environment. Trained `letters.json`, `phrases.json`, or `phrases.onnx` plus `phrases.labels.json` are read from `web/public/models`. After adding a custom model, rebuild if you are serving `web/dist`.

### Optional continuous ISL checkpoint

The built-in preview runs without extra weights. To replace the rolling word classifier with a compatible trained CTC recognizer, place these two files in `web/public/models` and rebuild. They are local model assets, ignored by Git. A compatible direct sentence model takes precedence when both are installed.

| File | Contract |
| --- | --- |
| `isl-stream.json` | JSON with `format` set to `gesturebridge-ctc-v1` and an ordered `labels` array of unique glosses. Index 0 must be `<blank>`. |
| `isl-stream.onnx` | CPU-compatible ONNX with float32 input `features` of shape `[1, 32, 380]` and float32 output `logits` of shape `[1, 32, vocabularySize]`. Supply one output timestep per input frame. |

Use the exact MediaPipe Holistic landmark order and normalization in [stream-features.ts](../web/src/recognition/stream-features.ts). The app resamples to 15 FPS and supplies 32-frame overlapping windows. Each frame has 33 pose landmarks, 21 left-hand landmarks, 21 right-hand landmarks, and 20 face landmarks. Features are `x, y, z, visibility` per point. Missing points and frames are zeroed. The decoder excludes four frames at each edge of a window, collapses CTC repeats, and skips time steps already processed. The app validates the checkpoint with an inference pass at startup and shows the fallback status if loading fails.

Compatible continuous weights are not bundled. Training needs consecutive ISL videos with ordered gloss annotations, including signing transitions and idle intervals. [ISL-CSLTR](https://data.mendeley.com/datasets/kcmpdxky7p/1) is one starting corpus. A grammar-aware sentence decoder would also need paired ISL and natural-language text, such as [iSign](https://exploration-lab.github.io/iSign/). Keep signers separate across training and evaluation, and measure gloss word error rate, sentence translation quality, end-to-end delay, and false detections during idle. Existing custom model training in `ml/` targets letters and finite phrases.

### Optional direct sentence model

A compatible ONNX model can generate English directly from signing. GestureBridge sends growing prefixes to the model during a signing turn. A pause or the model's frame limit triggers a final request. Only accepted final captions are added to the transcript and eligible for automatic speech.

Place `isl-sentence.json` and `isl-sentence.onnx` in `web/public/models` and rebuild. The manifest must provide:

| Field | Value |
| --- | --- |
| `format` | `gesturebridge-sentence-v1` |
| `name` | The model name displayed in the app |
| `frames` | Fixed input length from 32 to 300 frames |
| `pieces` | Array indexed by token ID. Each string contains the literal displayed characters, including leading spaces where needed. Special tokens can map to empty strings. |
| `endToken` | Stop token ID in `pieces` |
| `minimumConfidence` | The model's acceptance threshold, greater than zero and at most one |

The ONNX graph takes the same 380 landmark features and 15 FPS sampling used by the CTC path, with `features` as float32 `[1, frames, 380]` and an int32 `frame_mask` of shape `[1, frames]`. Missing and padded time steps have a zero mask. The graph returns `token_ids` as int32 or int64 `[1, tokens]` for up to 256 tokens, plus float32 `confidence` of shape `[1]`. The graph includes decoding. It must emit no accepted text for an all-zero input. An incompatible checkpoint falls back to the word model or the optional CTC recognizer at startup.

GestureBridge does not ship sentence weights. The browser connection has been exercised with synthetic outputs to verify provisional captions, finalization and speech. That check does not measure ISL translation accuracy.

### Evaluating pretrained sentence models

The browser uses TypeScript for the camera and interface and ONNX Runtime Web for inference. Python is used for offline model checks. A language rewrite would not address incorrect recognition of connected signs.

[PoseT5](https://huggingface.co/manavdhamecha77/iSign-t5-pose-to-text) was evaluated separately on 12 complete ISL pose clips from distinct source videos in the [GloSL ISL test split](https://huggingface.co/datasets/pedroodb/glosl-isl/tree/7457955). The test also ran the first half of each clip and a same-length input with all landmarks zeroed. These are spot checks on prerecorded pose input. Timings exclude webcam capture and landmark extraction. No signer-disjoint split against the PoseT5 training corpus was established.

| Checkpoint | Full clip chrF (0–100) | Blank input chrF | Median CPU decode |
| --- | ---: | ---: | ---: |
| `t5-small-motion` | 8.76 | 4.54 | 117 ms |
| `t5-base-motion` | 7.98 | 9.75 | 377 ms |

Both checkpoints generated unrelated sentences on actual signing and emitted text on all 12 blank inputs. Four-beam decoding also produced unrelated sentences. This is why the checkpoints are not integrated into the default browser experience.

The published [WalkingDevFlag LSTM checkpoint](https://github.com/WalkingDevFlag/Sign-Language-Gesture-Translation) correctly classified 8 of 98 complete phrase clips on the repository's published test split and 2 of 98 when given only the first half. Its output vocabulary consists of preset phrases.

Run the same check locally with a downloaded PoseT5 repository and matching T5 tokenizer, plus a CSV with `pose_file` and `text` columns. Paths in `pose_file` are relative to `--poses`. The optional dependencies are separate from the web app setup.

```bash
uv venv --python 3.12 .venv-eval
source .venv-eval/bin/activate
uv pip install --index https://download.pytorch.org/whl/cpu torch
uv pip install "transformers<5" pose-format sacrebleu sentencepiece
python -m ml.evaluation.evaluate_sentence_model \
  --checkout /path/to/iSign-t5-pose-to-text --model t5-small-motion \
  --tokenizer /path/to/t5-tokenizer --manifest /path/to/manifest.csv \
  --poses /path/to/pose-files --output /path/to/results.json
```

Review complete sentences for preserved meaning and partial captions for unsupported additions. Use direct webcam recordings with unseen signers to validate any model that passes the pose-only check. Report camera-to-caption delay separately from model execution time.
