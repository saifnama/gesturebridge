"""Train a GRU phrase classifier and export the browser's optional ONNX model."""

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

from ml.features import FRAME_DIM as D
from ml.features import FloatArray, T
from ml.paths import WEB_MODELS
from ml.training.data import (
    LabelIndices,
    Sample,
    encode,
    read_archive,
    read_recordings,
    validation_split,
)

LOGGER = logging.getLogger(__name__)


class Net(nn.Module):
    """Classify a resampled phrase from its recurrent frame features."""

    def __init__(self, C: int) -> None:
        super().__init__()
        self.gru = nn.GRU(D, 128, num_layers=2, batch_first=True, dropout=0.2)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(128, C)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return one logit per label for each phrase in the batch."""
        outputs, _ = self.gru(x)
        return self.fc(self.drop(outputs.mean(1)))


def _fit(
    features: FloatArray, targets: LabelIndices, classes: int, epochs: int
) -> tuple[Net, float, torch.Tensor]:
    train, val = validation_split(len(features), 7)
    net = Net(classes)
    counts = np.bincount(targets[train], minlength=classes).astype(np.float32)
    loss = nn.CrossEntropyLoss(
        weight=torch.from_numpy(counts.sum() / (classes * np.maximum(counts, 1)))
    )
    optimizer = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    x_train, y_train = (
        torch.from_numpy(features[train]),
        torch.from_numpy(targets[train]),
    )
    x_val, y_val = torch.from_numpy(features[val]), targets[val]
    best: dict[str, torch.Tensor] = {}
    best_accuracy = -1.0
    for _ in range(epochs):
        net.train()
        for batch in torch.randperm(len(x_train)).split(64):
            original = x_train[batch]
            augmented = original * (0.9 + 0.2 * torch.rand(len(batch), 1, 1))
            augmented = augmented + 0.02 * torch.randn_like(original)
            optimizer.zero_grad()
            loss(net(augmented), y_train[batch]).backward()
            optimizer.step()
        net.eval()
        with torch.no_grad():
            accuracy = float(np.mean(net(x_val).argmax(1).numpy() == y_val))
        if accuracy >= best_accuracy:
            best_accuracy = accuracy
            best = {name: weight.clone() for name, weight in net.state_dict().items()}
    net.load_state_dict(best)
    net.eval()
    return net, best_accuracy, x_val


def _export(net: Net, labels: list[str], validation: torch.Tensor, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "gesturebridge-custom-phrases.onnx"
    label_path = out / "gesturebridge-custom-phrases.labels.json"
    with TemporaryDirectory(dir=out) as temporary:
        model = Path(temporary) / path.name
        staged_labels = Path(temporary) / label_path.name
        # * The pinned PyTorch legacy exporter needs no extra packages.
        torch.onnx.export(
            net,
            (torch.zeros(1, T, D),),
            str(model),
            input_names=["x"],
            output_names=["logits"],
            dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        samples = validation[:50]
        with torch.no_grad():
            expected = net(samples).numpy()
        (actual,) = session.run(["logits"], {"x": samples.numpy()})
        if not isinstance(actual, np.ndarray) or actual.shape != expected.shape:
            raise ValueError("ONNX output shape does not match PyTorch.")
        difference = float(np.abs(expected - actual).max())
        if not difference < 1e-3:
            raise ValueError(f"ONNX output does not match PyTorch: {difference:.2e}.")
        staged_labels.write_text(json.dumps(labels), encoding="utf-8")
        model.replace(path)
        staged_labels.replace(label_path)
    LOGGER.info("wrote %s | max |torch - onnx| = %.2e", path, difference)


def _samples(paths: Sequence[Path]) -> list[Sample]:
    samples: list[Sample] = []
    for path in paths:
        archive = read_archive(path, "phrases")
        samples.extend(archive.samples())
    return samples


def main() -> None:
    """Train, check, and export a phrase model from the supplied inputs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--phrases", nargs="*", type=Path, default=[])
    parser.add_argument("--rec", nargs="*", type=Path, default=[])
    parser.add_argument("--rec-weight", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--out", type=Path, default=WEB_MODELS)
    args = parser.parse_args()
    if args.epochs < 1 or args.rec_weight < 0:
        parser.error(
            "Epochs must be positive and recording weight must be nonnegative."
        )
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    torch.manual_seed(0)
    np.random.seed(0)
    try:
        pairs = _samples(args.phrases)
        recordings = read_recordings(args.rec, ("phrases",))
        pairs.extend(recordings["phrases"] * args.rec_weight)
        if len(pairs) < 2:
            parser.error("Pass --phrases or --rec with at least two phrase samples.")
        labels = sorted({label for label, _ in pairs})
        flat, targets = encode(pairs, labels)
        net, accuracy, validation = _fit(
            flat.reshape(-1, T, D), targets, len(labels), args.epochs
        )
        LOGGER.info(
            "phrases GRU: %d classes %s, val acc %.3f (random split: test live!)",
            len(labels),
            labels,
            accuracy,
        )
        _export(net, labels, validation, args.out)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
