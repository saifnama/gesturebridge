"""Check the staged camera assets with a reference photo and CPU inference."""

import argparse
import json
import logging
from pathlib import Path

import mediapipe as mp
import numpy as np
import onnxruntime as ort
from mediapipe.tasks.python import BaseOptions, vision
from numpy.typing import NDArray

from ml.paths import WEB_ASSETS

PREPARED = WEB_ASSETS
ASSETS = (
    "gesturebridge-hand-tracker.task",
    "gesturebridge-holistic-tracker.task",
    "gesturebridge-words.onnx",
    "gesturebridge-words.json",
    "gesturebridge-alphabet.json",
    "gesturebridge-alphabet.bin",
    "gesturebridge-alphabet-examples.json",
)
LOGGER = logging.getLogger(__name__)


def check_dim_photo(
    tracker: vision.HandLandmarker,
    pixels: NDArray[np.uint8],
) -> None:
    """Compare hand detections on a dimmed photo with and without gain.

    Args:
        tracker: Image-mode hand landmarker used for the reference photo.
        pixels: RGB pixels from the reference photo.
    """
    dim = (pixels.astype(np.float32) * 0.26).astype(np.uint8)
    height, width = dim.shape[:2]
    center = dim[
        int(height * 0.1):int(height * 0.82),
        int(width * 0.22):int(width * 0.78),
    ]
    if center.size == 0:
        raise ValueError("The photo is too small for the low-light check.")
    luma = float((center @ (0.2126, 0.7152, 0.0722)).mean())
    gain = min(3.0, max(1.15, 108 / max(luma, 1))) if luma < 57 else 1.0

    enhanced = (dim.astype(np.float32) * gain).clip(0, 255).astype(np.uint8)
    for label, values in (("without gain", dim), ("with gain", enhanced)):
        frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=values)
        result = tracker.detect(frame)
        LOGGER.info("Dim reference photo %s: %d hand(s).",
                    label, len(result.hand_landmarks))


def check_assets(image_path: Path, *, low_light: bool) -> None:
    """Validate the local models and detect hands in a reference photo.

    Args:
        image_path: Local photo passed to the hand landmarker.
        low_light: Whether to also check dimmed versions of the photo.

    Raises:
        FileNotFoundError: A required model asset or the photo is absent.
        ValueError: A model output or image format is incompatible.
    """
    models = PREPARED / "models"
    for name in ASSETS:
        if not (models / name).is_file():
            raise FileNotFoundError(
                f"Missing {name}. Run npm run setup from the web directory."
            )
    if not image_path.is_file():
        raise FileNotFoundError(f"Photo not found: {image_path}")

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(models / "gesturebridge-hand-tracker.task")
        ),
        num_hands=2,
    )
    image = mp.Image.create_from_file(str(image_path))
    with vision.HandLandmarker.create_from_options(options) as tracker:
        hands = tracker.detect(image).hand_landmarks
        if not hands:
            raise ValueError(f"No hands detected in {image_path.name}.")
        LOGGER.info("Hand tracker detected %d hand(s) in %s.",
                    len(hands), image_path.name)
        if low_light:
            pixels = image.numpy_view()
            if pixels.ndim != 3 or pixels.shape[-1] < 3:
                raise ValueError("The low-light probe needs a color photo.")
            check_dim_photo(tracker, pixels[:, :, :3])

    with (models / "gesturebridge-words.json").open(encoding="utf-8") as label_file:
        labels = json.load(label_file)["classes"]
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(models / "gesturebridge-words.onnx"),
        session_options,
        providers=["CPUExecutionProvider"],
    )
    for frames in (16, 48):
        tensor = np.zeros((1, 2, frames, 27), dtype=np.float32)
        logits, = session.run(["logits"], {"poses": tensor})
        if (
            len(labels) != 263
            or logits.shape != (1, len(labels))
            or not np.isfinite(logits).all()
        ):
            raise ValueError("The word model output is incompatible.")
    LOGGER.info(
        "ONNX word model ran on CPU for 16 and 48 frames (%d labels).",
        len(set(labels)),
    )


def main() -> None:
    """Run the requested checks and report any input or model error."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image",
        type=Path,
        default=PREPARED / "references" / "gesturebridge-letter-a.jpg",
        help="Use a local photo in place of the bundled ISL A reference.",
    )
    parser.add_argument(
        "--low-light",
        action="store_true",
        help="Compare hand detection on the same photo after darkening it.",
    )
    args = parser.parse_args()
    try:
        check_assets(args.image, low_light=args.low_light)
    except (OSError, RuntimeError, ValueError, KeyError) as error:
        LOGGER.error("%s", error)
        raise SystemExit(1) from error
    LOGGER.info("Asset checks passed. Use the web app to test live signing.")


if __name__ == "__main__":
    main()
