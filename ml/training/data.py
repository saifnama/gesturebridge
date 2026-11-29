"""Read and validate offline model training inputs."""

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from ml.features import FRAME_DIM, LETTER_DIM, FloatArray, T

type Sample = tuple[str, FloatArray]
type Labels = NDArray[np.str_]
type LabelIndices = NDArray[np.int64]
type Mode = Literal["letters", "phrases"]
FEATURE_WIDTH: dict[Mode, int] = {"letters": LETTER_DIM, "phrases": T * FRAME_DIM}


@dataclass(frozen=True, slots=True)
class Archive:
    """Feature rows, labels, and an optional published split."""

    features: FloatArray
    labels: Labels
    splits: Labels | None

    def samples(self) -> Iterator[Sample]:
        """Yield the label and feature vector for each row."""
        for index, label in enumerate(self.labels):
            yield str(label), np.asarray(self.features[index], dtype=np.float32)


def read_archive(path: Path, mode: Mode | None) -> Archive:
    """Load a dataset and check its array dimensions before using it."""
    archive = np.load(path, allow_pickle=False)
    if isinstance(archive, np.ndarray):
        raise ValueError(f"{path}: expected an NPZ dataset archive.")
    with archive:
        features = np.asarray(archive["X"], dtype=np.float32)
        labels = archive["y"].astype(str)
        splits = archive["split"].astype(str) if "split" in archive.files else None
    width = FEATURE_WIDTH[mode] if mode is not None else None
    if features.ndim == 1 and features.size == 0:
        features = features.reshape(0, width or 0)
    if (
        mode == "phrases"
        and features.ndim == 3
        and features.shape[1:] == (T, FRAME_DIM)
    ):
        features = features.reshape(len(features), T * FRAME_DIM)
    if features.ndim != 2:
        raise ValueError(f"{path}: expected a matrix of feature rows.")
    if width is not None and features.shape[1] != width:
        raise ValueError(f"{path}: expected feature rows with {width} values.")
    if labels.shape != (len(features),):
        raise ValueError(f"{path}: X and y must have the same number of rows.")
    if splits is not None and splits.shape != labels.shape:
        raise ValueError(f"{path}: split and y must have the same number of rows.")
    if not np.isfinite(features).all():
        raise ValueError(f"{path}: feature rows contain non-finite values.")
    return Archive(features, labels, splits)


def read_recordings(
    paths: Sequence[Path], modes: Sequence[Mode]
) -> dict[Mode, list[Sample]]:
    """Read and validate the requested sections of browser sample exports."""
    samples: dict[Mode, list[Sample]] = {mode: [] for mode in modes}
    for path in paths:
        data: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a sample export object.")
        for mode in modes:
            rows: object = data.get(mode, [])
            if not isinstance(rows, list):
                raise ValueError(f"{path}: {mode} must be a list.")
            for index, row in enumerate(rows, start=1):
                label: object = row.get("label") if isinstance(row, dict) else None
                values: object = row.get("v") if isinstance(row, dict) else None
                if not isinstance(label, str) or not isinstance(values, list):
                    raise ValueError(f"{path}: invalid {mode} sample {index}.")
                vector = np.asarray(values, dtype=np.float32)
                if (
                    vector.shape != (FEATURE_WIDTH[mode],)
                    or not np.isfinite(vector).all()
                ):
                    raise ValueError(
                        f"{path}: invalid features in {mode} sample {index}."
                    )
                samples[mode].append((label, vector))
    return samples


def encode(
    pairs: Sequence[Sample], labels: Sequence[str]
) -> tuple[FloatArray, LabelIndices]:
    """Materialize rows and encode each label in constant lookup time."""
    indices: dict[str, int] = {}
    for index, label in enumerate(labels):
        indices.setdefault(label, index)
    features = np.array([vector for _, vector in pairs], dtype=np.float32)
    targets = np.fromiter((indices[label] for label, _ in pairs), dtype=np.int64)
    return features, targets


def validation_split(size: int, divisor: int) -> tuple[LabelIndices, LabelIndices]:
    """Use the legacy seeded split and keep at least one training row."""
    if size < 2:
        raise ValueError("At least two samples are required for a validation split.")
    order = np.random.permutation(size).astype(np.int64, copy=False)
    count = max(1, size // divisor)
    return order[count:], order[:count]
