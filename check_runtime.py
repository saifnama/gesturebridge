"""Check the staged browser assets using a bundled photo and CPU inference."""

import argparse
import json
from pathlib import Path

import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import BaseOptions, vision


PREPARED = Path(__file__).resolve().parent / "web" / "public"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=PREPARED / "references" / "isl-a.jpg",
                        help="Optional local hand photo to check instead of the bundled ISL A reference.")
    args = parser.parse_args()

    models = PREPARED / "models"
    for name in ("hand_landmarker.task", "holistic_landmarker.task", "isl-live-stgcn.onnx",
                 "isl-words.json", "isl-letters.json", "isl-letters.bin", "isl-letter-examples.json"):
        if not (models / name).is_file():
            parser.exit(1, f"Missing {name}. Run npm run setup from isl-mvp/web.\n")
    if not args.image.is_file():
        parser.exit(1, f"Photo not found: {args.image}\n")

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(models / "hand_landmarker.task")),
        num_hands=2,
    )
    with vision.HandLandmarker.create_from_options(options) as tracker:
        hands = tracker.detect(mp.Image.create_from_file(str(args.image))).hand_landmarks
    if not hands:
        parser.exit(1, f"No hands detected in {args.image.name}.\n")
    print(f"Hand tracker detected {len(hands)} hand(s) in {args.image.name}.")

    labels = json.loads((models / "isl-words.json").read_text(encoding="utf-8"))["classes"]
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(models / "isl-live-stgcn.onnx"), session_options,
                                   providers=["CPUExecutionProvider"])
    for frames in (16, 48):
        tensor = np.zeros((1, 2, frames, 27), dtype=np.float32)
        logits, = session.run(["logits"], {"poses": tensor})
        if len(labels) != 263 or logits.shape != (1, len(labels)) or not np.isfinite(logits).all():
            parser.exit(1, "The ONNX word output is incompatible with the staged vocabulary.\n")
    print(f"ONNX word model ran on CPU for 16 and 48 frames ({len(set(labels))} distinct labels).")
    print("Model files and native inference passed. Test webcam recognition in the browser.")


if __name__ == "__main__":
    main()
