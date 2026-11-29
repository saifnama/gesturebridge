"""Validate the bundled word vocabulary and ONNX inference output."""

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from ml.features import FloatArray


def load_labels(path: Path) -> list[str]:
    """Read ordered model labels, including duplicate output labels."""
    metadata: object = json.loads(path.read_text(encoding="utf-8"))
    labels: object = metadata.get("classes") if isinstance(metadata, dict) else None
    if not isinstance(labels, list) or not labels:
        raise ValueError(f"Expected word model labels in {path}.")
    result: list[str] = []
    for label in labels:
        if not isinstance(label, str) or not label.strip():
            raise ValueError(f"Invalid word model label in {path}.")
        result.append(label)
    return result


def word_session(model: Path) -> ort.InferenceSession:
    """Load the word model for single-threaded CPU inference."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(
        str(model), sess_options=options, providers=["CPUExecutionProvider"]
    )


def validate_logits(logits: object, class_count: int) -> FloatArray:
    """Return a finite logit matrix compatible with the label list."""
    if (
        not isinstance(logits, np.ndarray)
        or logits.shape != (1, class_count)
        or logits.dtype != np.float32
        or not np.isfinite(logits).all()
    ):
        raise ValueError("The word model output is incompatible.")
    return logits
