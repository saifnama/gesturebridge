"""Compare the custom model inputs in Python and TypeScript."""

import json
import logging
import subprocess
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from ml.features import frame_vec, letter_vec, resample

LOGGER = logging.getLogger(__name__)
WEB = Path(__file__).resolve().parents[2] / "web"
TOLERANCE = 1e-5

TYPESCRIPT_CHECK = """
import { readFileSync } from "node:fs";
import { letterVec, frameVec, resample } from "./src/recognition/custom-features.ts";

const points = (values) => values?.map(([x, y, z]) => ({ x, y, z })) ?? null;
const inputs = JSON.parse(readFileSync(0, "utf8"));
const hands = inputs.hands.map(([left, right]) => ({
  left: points(left),
  right: points(right),
}));
const pose = points(inputs.pose);
const frames = hands.map((hand) => frameVec(hand, pose));
const array = (vector) => vector === null ? null : Array.from(vector);
process.stdout.write(JSON.stringify({
  letters: hands.map((hand) => array(letterVec(hand))),
  frames: frames.map(array),
  invalidShoulders: array(frameVec(hands[0], [pose[0], ...pose.slice(0, 5)])),
  repeatedFrame: array(resample(frames.slice(0, 1))),
  clip: array(resample(frames)),
}));
"""


def hand_points(offset: int) -> NDArray[np.float32]:
    """Make a synthetic hand with different values on each axis.

    Args:
        offset: Horizontal offset in pixels.

    Returns:
        A 21-by-3 array of pixel landmarks.
    """
    return np.array(
        [[offset + i * 2, 190 - i * 3 + i % 4, 5 - i * 0.75] for i in range(21)],
        dtype=np.float32,
    )


def assert_vector_matches(actual: object, expected: NDArray[np.float32] | None) -> None:
    """Compare missing vectors, vector sizes, and feature values.

    Args:
        actual: Vector returned by TypeScript.
        expected: Vector returned by Python.
    """
    if actual is None or expected is None:
        if actual is not None or expected is not None:
            raise AssertionError("Only one implementation returned a vector")
        return
    if not isinstance(actual, list) or not all(
        isinstance(value, int | float) for value in actual
    ):
        raise ValueError("Expected a vector of numbers from TypeScript.")
    np.testing.assert_allclose(
        actual, expected, atol=TOLERANCE, rtol=0, equal_nan=False
    )


def check_feature_parity() -> None:
    """Compare both implementations on the same synthetic landmark data."""
    pose = np.array(
        [
            [100, 80, 3],
            [220, 100, -3],
            [80, 130, 1],
            [240, 140, 2],
            [150, 160, -4],
            [170, 180, 6],
        ],
        dtype=np.float32,
    )
    hands = [(hand_points(90 + i), hand_points(210 - i)) for i in range(20)]
    cases = [*hands, (hands[0][0], None), (None, hands[0][1]), (None, None)]
    payload = {
        "hands": [
            [hand.tolist() if hand is not None else None for hand in pair]
            for pair in cases
        ],
        "pose": pose.tolist(),
    }
    result = subprocess.run(
        ["node", "--input-type=module", "--eval", TYPESCRIPT_CHECK],
        cwd=WEB,
        input=json.dumps(payload),
        capture_output=True,
        check=True,
        text=True,
        timeout=30,
    )
    output: object = json.loads(result.stdout)
    if not isinstance(output, dict):
        raise ValueError("Expected a feature result object.")
    frames = [frame_vec(left, right, pose) for left, right in cases]
    for key, expected in (
        ("letters", [letter_vec(left, right) for left, right in cases]),
        ("frames", frames),
    ):
        actual_rows: object = output.get(key)
        if not isinstance(actual_rows, list):
            raise ValueError(f"Missing feature rows for {key}.")
        for actual, vector in zip(actual_rows, expected, strict=True):
            assert_vector_matches(actual, vector)

    invalid_pose = pose.copy()
    invalid_pose[1] = pose[0]
    assert_vector_matches(
        output["invalidShoulders"], frame_vec(*cases[0], invalid_pose)
    )
    valid_frames = [frame for frame in frames if frame is not None]
    if len(valid_frames) != len(frames):
        raise AssertionError("The valid pose fixture returned an empty frame.")
    assert_vector_matches(output["repeatedFrame"], resample(valid_frames[:1]))
    assert_vector_matches(output["clip"], resample(valid_frames))
    LOGGER.info("Custom letter and phrase features match within %g", TOLERANCE)


def main() -> int:
    """Run the check and return a shell status."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        check_feature_parity()
    except FileNotFoundError:
        LOGGER.error("Install Node.js 24 and make sure node is on PATH.")
        return 1
    except subprocess.CalledProcessError as error:
        LOGGER.error("The TypeScript check failed:\n%s", error.stderr.rstrip())
        return 1
    except (AssertionError, ValueError, subprocess.TimeoutExpired) as error:
        LOGGER.error("Feature check failed: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
