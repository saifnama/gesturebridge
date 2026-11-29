"""Extract letter features from RealSign or a flat class-folder dataset."""

import argparse
import logging
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ml.features import FloatArray

LOGGER = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def split_name(folder: Path) -> str | None:
    """Return the training, test, or validation key for a split folder."""
    name = folder.name.lower()
    for prefix in ("train", "test", "val"):
        if name.startswith(prefix):
            return prefix
    return None


def discover_images(root: Path) -> list[tuple[str, str, Path]]:
    """Find class images while preserving RealSign's published data splits.

    Args:
        root: Dataset directory containing split folders or class folders.

    Returns:
        Entries containing the split, class name, and image path.
    """
    roots = [
        (group, folder)
        for folder in sorted(root.iterdir())
        if folder.is_dir() and (group := split_name(folder))
    ]
    samples = []
    for split, folder in roots or [("train", root)]:
        for label_dir in sorted(folder.iterdir()):
            label = label_dir.name.strip().upper()
            if not label_dir.is_dir() or label == "LETTERS" or label.startswith("."):
                continue
            samples.extend(
                (split, label, path)
                for path in sorted(label_dir.iterdir())
                if not path.name.startswith(".")
                and path.suffix.lower() in IMAGE_EXTENSIONS
                and path.is_file()
            )
    return samples


def main() -> None:
    """List candidate images or extract the detected hands into an archive."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/letters_realsign.npz"))
    parser.add_argument(
        "--swap-hands", action="store_true", help="Swap hands for mirrored images."
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List image counts by split and class without extraction.",
    )
    args = parser.parse_args()
    try:
        samples = discover_images(args.root)
    except OSError as error:
        parser.error(str(error))
    if not samples:
        parser.error(f"No class images found under {args.root}.")
    if args.list:
        counts = Counter((split, label) for split, label, _ in samples)
        for (split, label), count in sorted(counts.items()):
            LOGGER.info("%s\t%s\t%d", split, label, count)
        return

    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision

    from ml.features import HAND_MODEL, assign, letter_vec

    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
    )
    features: list[FloatArray] = []
    labels: list[str] = []
    splits: list[str] = []
    seen: Counter[str] = Counter()
    detected: Counter[str] = Counter()
    with vision.HandLandmarker.create_from_options(options) as detector:
        for split, label, path in samples:
            image = cv2.imread(str(path))
            if image is None:
                continue
            height, width = image.shape[:2]
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            result = detector.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            )
            seen[label] += 1
            hands = assign(result, width, height, args.swap_hands)
            vector = letter_vec(*hands)
            if vector is not None:
                detected[label] += 1
                features.append(vector)
                labels.append(label)
                splits.append(split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        X=np.array(features),
        y=np.array(labels),
        split=np.array(splits),
    )
    LOGGER.info("Saved %d samples to %s", len(features), args.out)
    for label, count in sorted(seen.items()):
        LOGGER.info("%s: detected %d/%d", label, detected[label], count)


if __name__ == "__main__":
    main()
