# OpenHands INCLUDE word model

The bundled `isl-live-stgcn.onnx` adapts AI4Bharat's Apache-2.0 [INCLUDE ST-GCN checkpoint](https://github.com/AI4Bharat/OpenHands/releases/tag/checkpoints_v1). The checkpoint is `include_stgcn.zip` → `include/st_gcn/epoch=215-step=23543.ckpt` with SHA-256 `4431c46087b2f71a824274a4654179e7bcc7d443cbc60bb95d12a9f11361c7ef`.

The export is based on the [SignBridge ISL conversion](https://github.com/varshan-17/signbridge-isl/blob/88dc3e5ed0f9609bf103252299b133d8045da780/scripts/convert-word-stgcn.py). It preserves the released weights, class order and graph, and expresses global average pooling as a mean over joints and time. The input time dimension is dynamic. The ONNX export uses opset 17 and takes `poses` in `[1, 2, T, 27]` shape, producing `logits` in `[1, 263]` shape.

OpenHands citation: Prem Selvaraj, Gokul NC, Pratyush Kumar and Mitesh Khapra. OpenHands: Making Sign Language Recognition Accessible with Pose-based Pretrained Models across Languages. ACL 2022, DOI `10.18653/v1/2022.acl-long.150`.

INCLUDE citation: Advaith Sridhar, Rohith Gandhi Ganesan, Pratyush Kumar and Mitesh Khapra. INCLUDE: A Large Scale Dataset for Indian Sign Language Recognition. ACM Multimedia 2020, DOI `10.1145/3394171.3413528`.

Fingerspelling uses Venmugil Rajan’s [SignLens landmark model](https://huggingface.co/venmugilrajan/SignLens-Landmark-Model) under Apache 2.0. The setup script downloads the version packed by [SignBridge ISL](https://github.com/varshan-17/signbridge-isl/blob/88dc3e5ed0f9609bf103252299b133d8045da780/MODEL_NOTICES.md). The app uses the original class order and displays the alphabet classes.

The letter reference features come from the [CC0 RealSign fingerspelling dataset](https://github.com/RealSign62/RealSign-Indian-Sign-Language-Dataset).
