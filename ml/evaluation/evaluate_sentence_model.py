"""Run a local pretrained PoseT5 checkpoint on full, partial, and blank ISL inputs."""

import argparse
import csv
import json
import statistics
import sys
from importlib.util import module_from_spec, spec_from_file_location
from itertools import islice
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True, help="Local iSign-t5-pose-to-text repository")
    parser.add_argument("--model", required=True, help="Checkpoint directory name in the local repository")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Local tokenizer directory for the checkpoint")
    parser.add_argument("--manifest", type=Path, required=True, help="CSV with pose_file and text columns")
    parser.add_argument("--poses", type=Path, required=True, help="Directory relative to which pose_file paths resolve")
    parser.add_argument("--limit", type=int, default=12, help="Maximum number of clips to evaluate")
    parser.add_argument("--output", type=Path, help="Save reference, predictions and timings as JSON")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least 1")

    import numpy as np
    import torch
    from sacrebleu.metrics import CHRF
    from transformers import AutoTokenizer

    def load_source(name):
        path = args.checkout / "inference" / f"{name}.py"
        if not path.is_file():
            parser.error(f"Expected the upstream inference source at {path}")
        spec = spec_from_file_location(f"poset5_{name}", path)
        if spec is None or spec.loader is None:
            parser.error(f"Expected the upstream inference source at {path}")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    pose_utils = load_source("pose_utils")
    model_source = load_source("model")

    with args.manifest.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not {"pose_file", "text"} <= set(reader.fieldnames or []):
            parser.error("--manifest must contain pose_file and text columns")
        rows = list(islice(reader, args.limit))
    if not rows:
        parser.error("--manifest contains no clips")

    checkpoint = args.checkout / args.model
    encoder_state = torch.load(checkpoint / "pose_encoder.pt", map_location="cpu", weights_only=True)
    feature_count = encoder_state["encoder.0.weight"].shape[1]
    if feature_count not in (300, 600):
        parser.error(f"Unsupported pose feature count: {feature_count}")

    torch.set_num_threads(4)
    model = model_source.PoseT5(args.model, feature_count, str(checkpoint / "t5")).eval()
    model.pose_encoder.load_state_dict(encoder_state)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)

    def features(pose):
        normalized = pose_utils.normalize_pose(pose, "zscore")[:500]
        if feature_count == 300:
            return normalized
        return pose_utils.add_motion_features(normalized)

    @torch.inference_mode()
    def decode(frames, beams=1):
        tensor = torch.from_numpy(frames).unsqueeze(0).float()
        length = torch.tensor([len(frames)])
        start = perf_counter()
        ids = model.generate(
            tensor, length, max_length=36, num_beams=beams, early_stopping=beams > 1
        )
        text = tokenizer.decode(ids[0], skip_special_tokens=True).strip()
        return text, round((perf_counter() - start) * 1000)

    # Warm the runtime without putting any evaluation clips through the model first.
    decode(np.zeros((16, feature_count), dtype=np.float32))

    results = []
    for row in rows:
        path = args.poses / row["pose_file"]
        pose = pose_utils.load_pose_file(str(path))
        if pose.ndim != 2 or len(pose) < 2 or pose.shape[1] != 300 or not row["text"].strip():
            sys.exit(f"Expected at least two 300-feature frames and reference text for {path}")
        complete = features(pose)
        greedy, greedy_ms = decode(complete)
        beam, beam_ms = decode(complete, beams=4)
        partial, partial_ms = decode(features(pose[: len(pose) // 2]))
        blank, _ = decode(np.zeros_like(complete))
        entry = {
            "clip": row.get("id") or row["pose_file"],
            "reference": row["text"],
            "greedy": greedy,
            "beam": beam,
            "partial": partial,
            "blank": blank,
            "greedy_ms": greedy_ms,
            "beam_ms": beam_ms,
            "partial_ms": partial_ms,
        }
        results.append(entry)
        print(json.dumps(entry, ensure_ascii=False), flush=True)

    metric = CHRF()
    references = [[entry["reference"] for entry in results]]
    for field in ("greedy", "beam", "blank"):
        score = metric.corpus_score([entry[field] for entry in results], references).score
        print(f"{field} chrF: {score:.2f}")
    blanks_with_text = sum(bool(entry["blank"]) for entry in results)
    print(f"Blank input generated text on {blanks_with_text}/{len(results)} clips")
    for field in ("greedy_ms", "beam_ms", "partial_ms"):
        timing = statistics.median(entry[field] for entry in results)
        print(f"Median {field.removesuffix('_ms')} model time: {timing:g} ms")

    if args.output:
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
