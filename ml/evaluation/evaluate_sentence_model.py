"""Run a local PoseT5 checkpoint on full, partial, and blank ISL inputs."""

import argparse
import csv
import json
import logging
import statistics
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from importlib import import_module
from importlib.util import module_from_spec, spec_from_file_location
from itertools import islice
from pathlib import Path
from time import perf_counter
from types import ModuleType
from typing import Protocol, cast

import numpy as np
import torch

from ml.features import FloatArray

LOGGER = logging.getLogger(__name__)


class _PoseTools(Protocol):
    def load_pose_file(self, path: str) -> FloatArray: ...
    def normalize_pose(self, pose: FloatArray, method: str) -> FloatArray: ...
    def add_motion_features(self, pose: FloatArray) -> FloatArray: ...


class _Model(Protocol):
    pose_encoder: torch.nn.Module

    def eval(self) -> "_Model": ...

    def generate(
        self,
        pose: torch.Tensor,
        length: torch.Tensor,
        *,
        max_length: int,
        num_beams: int,
        early_stopping: bool,
    ) -> torch.Tensor: ...


class _ModelSource(Protocol):
    def PoseT5(self, name: str, features: int, checkpoint: str) -> _Model: ...


class _Tokenizer(Protocol):
    def decode(self, tokens: torch.Tensor, *, skip_special_tokens: bool) -> str: ...


class _TokenizerFactory(Protocol):
    def from_pretrained(self, path: Path, *, local_files_only: bool) -> _Tokenizer: ...


class _Score(Protocol):
    @property
    def score(self) -> float: ...


class _Metric(Protocol):
    def corpus_score(
        self, hypotheses: Sequence[str], references: Sequence[Sequence[str]]
    ) -> _Score: ...


@dataclass(frozen=True, slots=True)
class _Clip:
    path: str
    reference: str
    identifier: str


@dataclass(frozen=True, slots=True)
class _Result:
    clip: str
    reference: str
    greedy: str
    beam: str
    partial: str
    blank: str
    greedy_ms: int
    beam_ms: int
    partial_ms: int


def _load_source(checkout: Path, name: str, *required: str) -> ModuleType:
    path = checkout / "inference" / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(f"Expected the upstream inference source at {path}")
    spec = spec_from_file_location(f"poset5_{name}", path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Expected the upstream inference source at {path}")
    module = module_from_spec(spec)
    # ! This executes code from the user-supplied local PoseT5 checkout.
    spec.loader.exec_module(module)
    for symbol in required:
        if not callable(getattr(module, symbol, None)):
            raise ValueError(f"Expected {symbol} in {path}")
    return module


def _read_manifest(manifest: Path, limit: int) -> list[_Clip]:
    clips: list[_Clip] = []
    with manifest.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"pose_file", "text"} <= set(reader.fieldnames or []):
            raise ValueError("--manifest must contain pose_file and text columns")
        for row in islice(reader, limit):
            path, reference = row["pose_file"], row["text"]
            if not path or not reference or not reference.strip():
                raise ValueError(
                    f"{manifest}:{reader.line_num}: expected pose file and text."
                )
            clips.append(_Clip(path, reference, row.get("id") or path))
    if not clips:
        raise ValueError("--manifest contains no clips")
    return clips


def _features(pose: FloatArray, tools: _PoseTools, count: int) -> FloatArray:
    normalized = tools.normalize_pose(pose, "zscore")[:500]
    return normalized if count == 300 else tools.add_motion_features(normalized)


def _decode(
    model: _Model, tokenizer: _Tokenizer, frames: FloatArray, beams: int = 1
) -> tuple[str, int]:
    tensor = torch.from_numpy(frames).unsqueeze(0).float()
    length = torch.tensor([len(frames)])
    start = perf_counter()
    with torch.inference_mode():
        tokens = model.generate(
            tensor, length, max_length=36, num_beams=beams, early_stopping=beams > 1
        )
        text = tokenizer.decode(tokens[0], skip_special_tokens=True).strip()
    return text, round((perf_counter() - start) * 1000)


def _evaluate(
    checkout: Path,
    model_name: str,
    tokenizer_path: Path,
    poses: Path,
    clips: Sequence[_Clip],
) -> list[_Result]:
    tools = cast(
        _PoseTools,
        _load_source(
            checkout,
            "pose_utils",
            "load_pose_file",
            "normalize_pose",
            "add_motion_features",
        ),
    )
    source = cast(_ModelSource, _load_source(checkout, "model", "PoseT5"))
    checkpoint = checkout / model_name
    state: object = torch.load(
        checkpoint / "pose_encoder.pt", map_location="cpu", weights_only=True
    )
    if not isinstance(state, dict):
        raise ValueError("Expected a pose encoder state dictionary.")
    encoder: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise ValueError("Invalid pose encoder state dictionary.")
        encoder[key] = value
    weights = encoder.get("encoder.0.weight")
    if weights is None or weights.ndim != 2:
        raise ValueError("Expected an encoder.0.weight matrix in the checkpoint.")
    count = weights.shape[1]
    if count not in (300, 600):
        raise ValueError(f"Unsupported pose feature count: {count}")

    torch.set_num_threads(4)
    model = source.PoseT5(model_name, count, str(checkpoint / "t5")).eval()
    model.pose_encoder.load_state_dict(encoder)
    factory = cast(_TokenizerFactory, import_module("transformers").AutoTokenizer)
    tokenizer = factory.from_pretrained(tokenizer_path, local_files_only=True)

    # * Warm the model without evaluating any clips.
    _decode(model, tokenizer, np.zeros((16, count), dtype=np.float32))
    results = []
    for clip in clips:
        path = poses / clip.path
        pose = tools.load_pose_file(str(path))
        if pose.ndim != 2 or len(pose) < 2 or pose.shape[1] != 300:
            raise ValueError(f"Expected at least two 300-feature frames for {path}")
        complete = _features(pose, tools, count)
        greedy, greedy_ms = _decode(model, tokenizer, complete)
        beam, beam_ms = _decode(model, tokenizer, complete, beams=4)
        partial, partial_ms = _decode(
            model, tokenizer, _features(pose[: len(pose) // 2], tools, count)
        )
        blank, _ = _decode(model, tokenizer, np.zeros_like(complete))
        result = _Result(
            clip.identifier,
            clip.reference,
            greedy,
            beam,
            partial,
            blank,
            greedy_ms,
            beam_ms,
            partial_ms,
        )
        results.append(result)
        LOGGER.info("%s", json.dumps(asdict(result), ensure_ascii=False))
    return results


def _report(results: Sequence[_Result], metric: _Metric) -> None:
    references = [[result.reference for result in results]]
    for name, hypotheses in (
        ("greedy", [result.greedy for result in results]),
        ("beam", [result.beam for result in results]),
        ("blank", [result.blank for result in results]),
    ):
        LOGGER.info(
            "%s chrF: %.2f", name, metric.corpus_score(hypotheses, references).score
        )
    LOGGER.info(
        "Blank input generated text on %d/%d clips",
        sum(bool(result.blank) for result in results),
        len(results),
    )
    for name, timings in (
        ("greedy", [result.greedy_ms for result in results]),
        ("beam", [result.beam_ms for result in results]),
        ("partial", [result.partial_ms for result in results]),
    ):
        LOGGER.info("Median %s model time: %g ms", name, statistics.median(timings))


def main() -> None:
    """Read the manifest, evaluate a local model, and report its output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkout", type=Path, required=True, help="Local PoseT5 checkout."
    )
    parser.add_argument("--model", required=True, help="Checkpoint directory name.")
    parser.add_argument(
        "--tokenizer", type=Path, required=True, help="Local tokenizer."
    )
    parser.add_argument(
        "--manifest", type=Path, required=True, help="Clip and reference CSV."
    )
    parser.add_argument(
        "--poses", type=Path, required=True, help="Root for pose file paths."
    )
    parser.add_argument(
        "--limit", type=int, default=12, help="Maximum number of clips."
    )
    parser.add_argument("--output", type=Path, help="Save results as JSON.")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    try:
        clips = _read_manifest(args.manifest, args.limit)
        metric = cast(_Metric, import_module("sacrebleu.metrics").CHRF())
        results = _evaluate(
            args.checkout, args.model, args.tokenizer, args.poses, clips
        )
        _report(results, metric)
        if args.output:
            args.output.write_text(
                json.dumps(
                    [asdict(result) for result in results], ensure_ascii=False, indent=2
                )
                + "\n",
                encoding="utf-8",
            )
    except ModuleNotFoundError as error:
        parser.error(
            f"{error}. See the optional sentence model setup in docs/model-tools.md."
        )
    except (OSError, ValueError, RuntimeError, KeyError, csv.Error) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
