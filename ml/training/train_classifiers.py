"""Train and export the browser's optional letter and phrase MLPs."""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ml.features import FloatArray
from ml.paths import WEB_MODELS
from ml.training.data import (
    LabelIndices,
    Sample,
    read_archive,
    read_recordings,
    validation_split,
)
from ml.training.data import (
    encode as encode_samples,
)

LOGGER = logging.getLogger(__name__)


def load_rec(paths: Sequence[Path] = ()) -> tuple[list[Sample], list[Sample]]:
    """Load both types of browser samples."""
    recordings = read_recordings(paths, ("letters", "phrases"))
    return recordings["letters"], recordings["phrases"]


def acc(net: nn.Module, X: FloatArray, y: LabelIndices) -> float:
    """Return top-one accuracy for a feature array."""
    if len(X) == 0:
        return 0.0
    net.eval()
    with torch.no_grad():
        predictions = net(torch.from_numpy(X)).argmax(1).numpy()
    return float(np.mean(predictions == y))


def fit(
    Xtr: FloatArray,
    ytr: LabelIndices,
    Xva: FloatArray,
    yva: LabelIndices,
    C: int,
    hidden: Sequence[int],
    drop: float,
    noise: float,
    *,
    epochs: int = 60,
) -> tuple[nn.Sequential, float]:
    """Train the MLP and restore its best validation weights."""
    if epochs < 1 or not len(Xtr):
        raise ValueError("Training requires a positive epoch count and training rows.")
    layers: list[nn.Module] = []
    width = Xtr.shape[1]
    for units in hidden:
        layers.extend((nn.Linear(width, units), nn.ReLU(), nn.Dropout(drop)))
        width = units
    net = nn.Sequential(*layers, nn.Linear(width, C))
    counts = np.bincount(ytr, minlength=C).astype(np.float32)
    loss = nn.CrossEntropyLoss(
        weight=torch.from_numpy(counts.sum() / (C * np.maximum(counts, 1)))
    )
    optimizer = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    train, targets = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    validation, expected = (Xva, yva) if len(Xva) else (Xtr, ytr)
    best: dict[str, torch.Tensor] = {}
    best_accuracy = -1.0
    for _ in range(epochs):
        net.train()
        for batch in torch.randperm(len(train)).split(128):
            features = train[batch]
            optimizer.zero_grad()
            loss(
                net(features + noise * torch.randn_like(features)), targets[batch]
            ).backward()
            optimizer.step()
        accuracy = acc(net, validation, expected)
        if accuracy >= best_accuracy:
            best_accuracy = accuracy
            best = {name: weight.clone() for name, weight in net.state_dict().items()}
    net.load_state_dict(best)
    return net, best_accuracy


def export(
    net: nn.Sequential, labels: Sequence[str], name: str, *, out: Path = WEB_MODELS
) -> None:
    """Write MLP weights in the browser's JSON format."""
    layers = []
    for module in net:
        if isinstance(module, nn.Linear):
            bias = module.bias
            if bias is None:
                raise ValueError("Browser MLP layers must have a bias.")
            layers.append(
                {
                    "nin": module.in_features,
                    "nout": module.out_features,
                    "W": np.round(
                        module.weight.detach().numpy().reshape(-1), 5
                    ).tolist(),
                    "b": np.round(bias.detach().numpy(), 5).tolist(),
                }
            )
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"gesturebridge-custom-{name}.json"
    with path.open("w", encoding="utf-8") as destination:
        json.dump({"labels": labels, "layers": layers}, destination)
    LOGGER.info("wrote %s", path)


def encode(
    pairs: Sequence[Sample], labels: Sequence[str]
) -> tuple[FloatArray, LabelIndices]:
    """Encode labels in the order used by the exported model."""
    return encode_samples(pairs, labels)


def _train_letters(
    paths: Sequence[Path], recordings: list[Sample], out: Path, epochs: int
) -> None:
    splits: dict[str, list[Sample]] = {"train": [], "val": [], "test": []}
    for path in paths:
        archive = read_archive(path, "letters")
        if archive.splits is None:
            raise ValueError(f"{path}: missing split array.")
        for sample, raw_split in zip(archive.samples(), archive.splits, strict=True):
            split = str(raw_split)
            if split not in splits:
                raise ValueError(f"{path}: unknown split {split!r}.")
            splits[split].append(sample)
    train, validation, test = (splits[key] for key in ("train", "val", "test"))
    train.extend(recordings)
    if not train:
        return
    labels = sorted({label for samples in splits.values() for label, _ in samples})
    if not validation:
        train_indices, val_indices = validation_split(len(train), 10)
        validation = [train[index] for index in val_indices]
        train = [train[index] for index in train_indices]
    train_x, train_y = encode(train, labels)
    val_x, val_y = encode(validation, labels)
    net, accuracy = fit(
        train_x,
        train_y,
        val_x,
        val_y,
        len(labels),
        [128, 64],
        0.25,
        0.01,
        epochs=epochs,
    )
    LOGGER.info("letters: %d classes, val acc %.3f", len(labels), accuracy)
    if test:
        LOGGER.info(
            "letters test acc (provided split, only 4 signers!): %.3f",
            acc(net, *encode(test, labels)),
        )
    export(net, labels, "letters", out=out)


def _train_phrases(
    paths: Sequence[Path], recordings: list[Sample], out: Path, epochs: int
) -> None:
    pairs: list[Sample] = []
    for path in paths:
        archive = read_archive(path, "phrases")
        pairs.extend(archive.samples())
    pairs.extend(recordings)
    if not pairs:
        return
    labels = sorted({label for label, _ in pairs})
    train, validation = validation_split(len(pairs), 7)
    train_x, train_y = encode([pairs[index] for index in train], labels)
    val_x, val_y = encode([pairs[index] for index in validation], labels)
    net, accuracy = fit(
        train_x, train_y, val_x, val_y, len(labels), [128, 64], 0.3, 0.02, epochs=epochs
    )
    LOGGER.info(
        "phrases: %d classes %s, val acc %.3f (random split, repeats leak: test live!)",
        len(labels),
        labels,
        accuracy,
    )
    export(net, labels, "phrases", out=out)


def main() -> None:
    """Train and export models for the supplied input sets."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--letters", nargs="*", type=Path, default=[], help="RealSign NPZ archives."
    )
    parser.add_argument(
        "--phrases", nargs="*", type=Path, default=[], help="INCLUDE NPZ archives."
    )
    parser.add_argument(
        "--rec", nargs="*", type=Path, default=[], help="JSON exports from the web app."
    )
    parser.add_argument(
        "--rec-weight",
        type=int,
        default=3,
        help="Repeat your own samples this many times in training.",
    )
    parser.add_argument("--out", type=Path, default=WEB_MODELS)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    if args.epochs < 1 or args.rec_weight < 0:
        parser.error(
            "Epochs must be positive and recording weight must be nonnegative."
        )
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    torch.manual_seed(0)
    np.random.seed(0)
    try:
        letters, phrases = load_rec(args.rec)
        _train_letters(args.letters, letters * args.rec_weight, args.out, args.epochs)
        _train_phrases(args.phrases, phrases * args.rec_weight, args.out, args.epochs)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
