"""Extract phrase features from videos in INCLUDE sign folders."""

import argparse
import logging
import re
from collections import Counter
from pathlib import Path

LOGGER = logging.getLogger(__name__)
VIDEO_EXTENSIONS = {".avi", ".mov", ".mp4"}


def discover_videos(
    root: Path, wanted: dict[str, str], include_all: bool
) -> list[tuple[str, Path]]:
    """Find videos and preserve the requested spelling of their labels.

    Args:
        root: Dataset directory to search for sign folders.
        wanted: Lowercase sign names mapped to their output labels.
        include_all: Include sign folders outside the requested set.

    Returns:
        Entries containing the label and video path.
    """
    samples = []
    for folder in sorted(root.rglob("*")):
        if not folder.is_dir():
            continue
        name = re.sub(r"^\d+\.\s*", "", folder.name).strip()
        if name.lower() not in wanted and not include_all:
            continue
        label = wanted.get(name.lower(), name)
        for path in sorted(folder.iterdir()):
            if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS:
                samples.append((label, path))
    return samples


def main() -> None:
    """List candidate videos or extract resampled landmarks to an archive."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--signs", default="", help="Comma-separated signs.")
    parser.add_argument("--all", action="store_true", help="Use all signs.")
    parser.add_argument(
        "--out", type=Path, default=Path("data/phrases_include.npz")
    )
    parser.add_argument("--swap-hands", action="store_true")
    parser.add_argument(
        "--list", action="store_true",
        help="List video counts by class without extraction.",
    )
    args = parser.parse_args()
    wanted = {name.lower(): name for part in args.signs.split(",")
              if (name := part.strip())}
    if not args.root.is_dir():
        parser.error(f"Dataset directory not found: {args.root}")
    if not (wanted or args.all or args.list):
        parser.error("Pass --signs, --all, or --list.")
    try:
        samples = discover_videos(args.root, wanted, args.all or not wanted)
    except OSError as error:
        parser.error(str(error))
    if args.list:
        counts = Counter(label for label, _ in samples)
        for label, count in sorted(counts.items()):
            LOGGER.info("%s\t%d", label, count)
        missing = sorted(set(wanted.values()) - counts.keys())
        if missing:
            LOGGER.warning("No videos found for: %s", ", ".join(missing))
        if not samples:
            parser.error(f"No matching sign videos found under {args.root}.")
        return

    import cv2
    import mediapipe as mp
    import numpy as np
    from mediapipe.tasks.python import BaseOptions, vision

    from ml.features import (
        HAND_MODEL, POSE_MODEL, assign, frame_vec, pose6, resample,
    )

    hand_tracker = vision.HandLandmarker
    pose_tracker = vision.PoseLandmarker
    hand_options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    pose_options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    features, labels = [], []
    detected = Counter()
    for label, path in samples:
        capture = cv2.VideoCapture(str(path))
        frames = []
        try:
            fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            with (
                hand_tracker.create_from_options(hand_options) as hand,
                pose_tracker.create_from_options(pose_options) as pose,
            ):
                index = 0
                while True:
                    ok, image = capture.read()
                    if not ok:
                        break
                    if image.shape[1] > 640:
                        scale = 640 / image.shape[1]
                        image = cv2.resize(image, None, fx=scale, fy=scale)
                    height, width = image.shape[:2]
                    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    frame = mp.Image(
                        image_format=mp.ImageFormat.SRGB, data=rgb
                    )
                    timestamp = int(index * 1000 / fps)
                    index += 1
                    hands = hand.detect_for_video(frame, timestamp)
                    body = pose.detect_for_video(frame, timestamp)
                    left, right = assign(hands, width, height, args.swap_hands)
                    upper_body = pose6(body, width, height)
                    if upper_body is None or (left is None and right is None):
                        continue
                    vector = frame_vec(left, right, upper_body)
                    if vector is not None:
                        frames.append(vector)
        finally:
            capture.release()
        if len(frames) >= 8:
            features.append(resample(frames))
            labels.append(label)
            detected[label] += 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, X=np.array(features), y=np.array(labels))
    LOGGER.info("Saved %d samples to %s", len(features), args.out)
    LOGGER.info("Videos used per sign: %s", dict(detected))
    missing = sorted(set(wanted.values()) - detected.keys())
    if missing:
        LOGGER.warning("No usable videos for: %s", ", ".join(missing))


if __name__ == "__main__":
    main()
