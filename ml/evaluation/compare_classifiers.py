"""Compare the Random Forest baseline and a web MLP on a held-out set."""

import argparse
import json
import logging
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier

from ml.features import FloatArray
from ml.training.data import Labels, read_archive

LOGGER = logging.getLogger(__name__)


def report(name: str, pred: Labels, expected: Labels | None = None) -> None:
    """Report the weakest classes and most common incorrect predictions."""
    if expected is None or expected.shape != pred.shape:
        raise ValueError("Expected one reference label for each prediction.")
    totals: Counter[str] = Counter()
    hits: Counter[str] = Counter()
    confusions: Counter[tuple[str, str]] = Counter()
    for reference, prediction in zip(expected, pred, strict=True):
        truth, predicted = str(reference), str(prediction)
        totals[truth] += 1
        if truth == predicted:
            hits[truth] += 1
        else:
            confusions[truth, predicted] += 1
    weakest = sorted(totals, key=lambda label: (hits[label] / totals[label], label))
    LOGGER.info(
        "[%s] weakest classes: %s",
        name,
        ", ".join(
            f"{label} {hits[label] / totals[label]:.2f}" for label in weakest[:6]
        ),
    )
    LOGGER.info(
        "[%s] top confusions (true->pred): %s",
        name,
        ", ".join(
            f"{truth}->{predicted} x{count}"
            for (truth, predicted), count in confusions.most_common(6)
        )
        or "none",
    )


def _test_mask(splits: Labels) -> tuple[NDArray[np.bool_], str]:
    if len(splits) < 2:
        raise ValueError("At least two samples are required for evaluation.")
    mask = splits == "test"
    if mask.any():
        if mask.all():
            raise ValueError("The provided test split leaves no training samples.")
        return mask, "provided test split"
    rng = np.random.default_rng(0)
    mask = rng.random(len(splits)) < 0.2
    if not mask.any():
        mask[rng.integers(len(mask))] = True
    elif mask.all():
        mask[rng.integers(len(mask))] = False
    return mask, "RANDOM 20% hold-out (optimistic)"


def _compare_web_model(path: Path, features: FloatArray, expected: Labels) -> None:
    model: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(model, dict):
        raise ValueError(f"{path}: expected a model object.")
    labels: object = model.get("labels")
    layers: object = model.get("layers")
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(label, str) for label in labels)
    ):
        raise ValueError(f"{path}: invalid model labels.")
    if not isinstance(layers, list) or not layers:
        raise ValueError(f"{path}: the model has no layers.")
    keep = np.isin(expected, labels)
    skipped = int((~keep).sum())
    if not keep.any():
        LOGGER.info(
            "Exported web model skipped all %d samples: class not in model", skipped
        )
        return
    hidden = features[keep]
    for index, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise ValueError(f"{path}: invalid layer {index + 1}.")
        inputs: object = layer.get("nin")
        outputs: object = layer.get("nout")
        if inputs != hidden.shape[1] or not isinstance(outputs, int) or outputs < 1:
            raise ValueError(f"{path}: incompatible layer {index + 1} dimensions.")
        weights = np.asarray(layer["W"], dtype=np.float32).reshape(
            outputs, hidden.shape[1]
        )
        bias = np.asarray(layer["b"], dtype=np.float32)
        if (
            bias.shape != (outputs,)
            or not np.isfinite(weights).all()
            or not np.isfinite(bias).all()
        ):
            raise ValueError(f"{path}: invalid weights or bias in layer {index + 1}.")
        hidden = hidden @ weights.T + bias
        if index < len(layers) - 1:
            np.maximum(hidden, 0, out=hidden)
    if hidden.shape[1] != len(labels):
        raise ValueError(f"{path}: logit count does not match label count.")
    predicted = np.asarray(labels, dtype=str)[hidden.argmax(1)]
    LOGGER.info(
        "Exported web model accuracy: %.3f on %d samples "
        "(%d skipped: class not in model)",
        (predicted == expected[keep]).mean(),
        keep.sum(),
        skipped,
    )
    report("web model", predicted, expected[keep])


def _compare(paths: list[Path], model: Path | None) -> None:
    archives = [read_archive(path, None) for path in paths]
    feature_sets = [archive.features for archive in archives if len(archive.features)]
    if not feature_sets:
        raise ValueError("At least two samples are required for evaluation.")
    features = np.concatenate(feature_sets)
    labels = np.concatenate([archive.labels for archive in archives])
    splits = np.concatenate(
        [
            archive.splits
            if archive.splits is not None
            else np.full(len(archive.labels), "?")
            for archive in archives
        ]
    )
    mask, source = _test_mask(splits)
    test_x, test_y = features[mask], labels[mask]
    LOGGER.info(
        "%d train / %d test samples, %d classes, test = %s",
        len(labels) - len(test_y),
        len(test_y),
        len(set(labels)),
        source,
    )
    forest = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0)
    forest.fit(features[~mask], labels[~mask])
    predicted = np.asarray(forest.predict(test_x), dtype=str)
    LOGGER.info("Random Forest baseline accuracy: %.3f", (predicted == test_y).mean())
    count = min(200, len(test_x))
    start = perf_counter()
    for index in range(count):
        forest.predict(test_x[index : index + 1])
    LOGGER.info(
        "RF single-sample latency on this machine: %.1f ms",
        (perf_counter() - start) / count * 1000,
    )
    report("RF", predicted, test_y)
    if model is not None:
        _compare_web_model(model, test_x, test_y)


def main() -> None:
    """Evaluate models on the published test split or a seeded holdout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["letters", "phrases"], required=True)
    parser.add_argument("--data", nargs="+", required=True, type=Path)
    parser.add_argument("--model", type=Path, help="Exported web model JSON to score.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    try:
        _compare(args.data, args.model)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
