# Model sources for GestureBridge

## Word model

`gesturebridge-words.onnx` uses AI4Bharat's OpenHands INCLUDE ST-GCN weights under Apache 2.0. The source archive is `include_stgcn.zip`. Its checkpoint is `include/st_gcn/epoch=215-step=23543.ckpt`.

The checkpoint SHA-256 is `4431c46087b2f71a824274a4654179e7bcc7d443cbc60bb95d12a9f11361c7ef`. The export keeps the weights and label order. For global average pooling, the export calculates the mean across joints and frames. [OpenHands checkpoint](https://github.com/AI4Bharat/OpenHands/releases/tag/checkpoints_v1) · [SignBridge ISL conversion](https://github.com/varshan-17/signbridge-isl/blob/88dc3e5ed0f9609bf103252299b133d8045da780/scripts/convert-word-stgcn.py)

The ONNX export uses opset 17. The input `poses` has shape `[1, 2, T, 27]`. The output `logits` has shape `[1, 263]`. `T` is the frame count. The label file `gesturebridge-words.json` has 262 distinct labels for 263 scores. [OpenHands publication](https://doi.org/10.18653/v1/2022.acl-long.150) · [INCLUDE project and citation](https://github.com/AI4Bharat/INCLUDE) · [Apache 2.0 license](OpenHands-LICENSE.txt)

## Alphabet model

`gesturebridge-alphabet.json` and `gesturebridge-alphabet.bin` use Venmugil Rajan's SignLens model under Apache 2.0. `gesturebridge-alphabet-examples.json` uses the reference data that RealSign released under CC0. The app keeps the original model label order. [SignLens model](https://huggingface.co/venmugilrajan/SignLens-Landmark-Model) · [SignBridge ISL model notices](https://github.com/varshan-17/signbridge-isl/blob/88dc3e5ed0f9609bf103252299b133d8045da780/MODEL_NOTICES.md) · [RealSign dataset](https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset)
