"""Audit the word checkpoint against the official INCLUDE pose test split."""

import argparse
import csv
import json
import logging
import pickle
from collections import Counter
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from ml.evaluation.word_model import load_labels, validate_logits, word_session
from ml.paths import WEB_MODELS

JOINTS = [
    0,
    2,
    5,
    11,
    12,
    13,
    14,
    33,
    37,
    38,
    41,
    42,
    45,
    46,
    49,
    50,
    53,
    54,
    58,
    59,
    62,
    63,
    66,
    67,
    70,
    71,
    74,
]
LOGGER = logging.getLogger(__name__)


@dataclass
class Coverage:
    """Count evaluated clips and top-one matches for a distinct word."""

    evaluated: int = 0
    correct: int = 0
    missing: int = 0


class PoseUnpickler(pickle.Unpickler):
    """Read the NumPy arrays referenced by the INCLUDE archive."""

    def find_class(self, module: str, name: str) -> object:
        """Resolve the NumPy globals used to store pose arrays.

        Args:
            module: Pickled module name.
            name: Pickled global name.

        Returns:
            The corresponding NumPy global.

        Raises:
            pickle.UnpicklingError: The pose file references another global.
        """
        numpy_types = module == "numpy" and name in {"ndarray", "dtype"}
        numpy_array = (
            module
            in {
                "numpy.core.multiarray",
                "numpy._core.multiarray",
            }
            and name == "_reconstruct"
        )
        if numpy_types or numpy_array:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"Unexpected global {module}.{name}")


def pose_input(path: Path, pad_frames: int) -> NDArray[np.float32]:
    """Convert an official pose file to the webcam model's input layout.

    Args:
        path: A pose file from the official INCLUDE archive.
        pad_frames: Number of zero frames after the normalized pose sequence.

    Returns:
        A contiguous float32 array shaped [1, 2, frames, 27].

    Raises:
        ValueError: Pose dimensions or normalization references are invalid.
    """
    with path.open("rb") as source:
        pose: object = PoseUnpickler(source).load()
    if not isinstance(pose, dict):
        raise ValueError(f"Expected pose metadata in {path}")
    keypoints: object = pose.get("keypoints")
    if (
        not isinstance(keypoints, np.ndarray)
        or keypoints.ndim != 3
        or keypoints.shape[1:] != (75, 3)
    ):
        raise ValueError(f"Unexpected keypoints shape in {path}")
    dimensions: object = pose.get("vid_shape")
    if not isinstance(dimensions, (tuple, list, np.ndarray)) or len(dimensions) < 2:
        raise ValueError(f"Invalid clip dimensions in {path}")
    height, width = dimensions[:2]
    if not (
        isinstance(height, (int, float, np.integer, np.floating))
        and isinstance(width, (int, float, np.integer, np.floating))
        and np.isfinite([height, width]).all()
        and height > 0
        and width > 0
        and len(keypoints) >= 2
    ):
        raise ValueError(f"Invalid clip dimensions in {path}")
    points = np.asarray(keypoints[:, JOINTS, :2], dtype=np.float32)
    # ! The pose archive stores x scaled by height and y scaled by width.
    points /= np.array([height, width], dtype=np.float32)
    shoulders = points[:, [3, 4]]
    center = shoulders.mean(axis=(0, 1))
    scale = np.linalg.norm(shoulders[:, 0] - shoulders[:, 1], axis=1).mean()
    if not np.isfinite(points).all() or not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Invalid shoulder reference in {path}")
    normalized = (points - center) / scale
    tensor = normalized.transpose(2, 0, 1)[None]
    if pad_frames:
        tensor = np.pad(tensor, ((0, 0), (0, 0), (0, pad_frames), (0, 0)))
    return np.ascontiguousarray(tensor)


def read_rows(path: Path) -> list[dict[str, str]]:
    """Read UTF-8 CSV rows, including files that begin with a BOM.

    Args:
        path: The path to a CSV file.

    Returns:
        Records keyed by their column names.
    """
    return list(_rows(path))


def _rows(path: Path) -> Iterator[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        for number, row in enumerate(csv.DictReader(source), start=2):
            if None in row or not all(isinstance(value, str) for value in row.values()):
                raise ValueError(f"{path}:{number}: incomplete CSV record.")
            yield row


def main() -> int:
    """Report coverage and fail when clips are wrong or words are absent.

    Returns:
        The command exit code.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--poses", required=True, type=Path)
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--mapping", required=True, type=Path)
    parser.add_argument("--samples-per-word", type=int, default=0)
    parser.add_argument("--pad-frames", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.samples_per_word < 0 or args.pad_frames < 0:
        parser.error("Sample limits and padding must be nonnegative.")

    try:
        labels = load_labels(WEB_MODELS / "gesturebridge-words.json")
        mapping = {
            row["actual_gloss"]: row["normalized_gloss"].replace("_", " ")
            for row in _rows(args.mapping)
        }
        session = word_session(WEB_MODELS / "gesturebridge-words.onnx")
        vocabulary = list(dict.fromkeys(labels))
        label_indices = {label: index for index, label in enumerate(vocabulary)}
        output_indices = np.array([label_indices[label] for label in labels])
        coverage = {label: Coverage() for label in vocabulary}
        confusions: Counter[tuple[str, str]] = Counter()
        durations: list[float] = []
        for row in _rows(args.split):
            expected = mapping[row["Word"]]
            stats = coverage[expected]
            if 0 < args.samples_per_word <= stats.evaluated:
                continue
            path = args.poses / Path(row["FilePath"]).with_suffix(".pkl")
            if not path.is_file():
                stats.missing += 1
                continue
            input_tensor = pose_input(path, args.pad_frames)
            start = perf_counter()
            (raw_logits,) = session.run(["logits"], {"poses": input_tensor})
            durations.append(1000 * (perf_counter() - start))
            logits = validate_logits(raw_logits, len(labels))
            # ! The model has two output indices for one displayed word.
            scores = np.full(len(vocabulary), -np.inf, dtype=np.float32)
            np.logaddexp.at(scores, output_indices, logits[0])
            predicted = vocabulary[int(scores.argmax())]
            stats.evaluated += 1
            stats.correct += int(predicted == expected)
            if predicted != expected:
                confusions[expected, predicted] += 1
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        EOFError,
        pickle.PickleError,
        csv.Error,
    ) as error:
        LOGGER.error("%s", error)
        return 2

    total = sum(stats.evaluated for stats in coverage.values())
    correct = sum(stats.correct for stats in coverage.values())
    checked = sum(stats.evaluated > 0 for stats in coverage.values())
    passed = sum(stats.correct > 0 for stats in coverage.values())
    median = float(np.median(durations)) if durations else None
    LOGGER.info("Clips: %d/%d top-one matches.", correct, total)
    LOGGER.info(
        "Words: %d checked, %d with a match, %d bundled.",
        checked,
        passed,
        len(coverage),
    )
    if median is not None:
        LOGGER.info("Median ONNX time: %.1f ms.", median)
    if args.output:
        report = {
            "evaluated_clips": total,
            "correct_clips": correct,
            "checked_words": checked,
            "words_with_a_correct_clip": passed,
            "median_onnx_ms": median,
            "words": {word: asdict(stats) for word, stats in coverage.items()},
            "confusions": [
                {"expected": a, "predicted": b, "count": count}
                for (a, b), count in confusions.most_common()
            ],
        }
        try:
            args.output.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        except OSError as error:
            LOGGER.error("%s", error)
            return 2
    return int(checked != len(coverage) or correct != total)


if __name__ == "__main__":
    raise SystemExit(main())
