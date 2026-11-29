"""Build the landmark vectors used by the browser's custom models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ml.paths import WEB_MODELS

if TYPE_CHECKING:
    from mediapipe.tasks.python.vision import HandLandmarkerResult, PoseLandmarkerResult

T = 16
FRAME_DIM = 144
LETTER_DIM = 128
POSE_IDX = [11, 12, 13, 14, 15, 16]
HAND_MODEL = WEB_MODELS / "gesturebridge-hand-tracker.task"
POSE_MODEL = WEB_MODELS / "gesturebridge-pose-tracker.task"
type FloatArray = NDArray[np.float32]


def assign(
    res: HandLandmarkerResult, w: int, h: int, swap: bool = False
) -> tuple[FloatArray | None, FloatArray | None]:
    """Assign pixel landmarks to hand slots. Swap labels for mirrored inputs."""
    hands: dict[str, FloatArray | None] = {"Left": None, "Right": None}
    for landmarks, categories in zip(res.hand_landmarks, res.handedness, strict=True):
        # ! The browser uses the other slot if two hands report the same label.
        name = (
            "Left" if categories and categories[0].category_name == "Left" else "Right"
        )
        if swap:
            name = "Right" if name == "Left" else "Left"
        if hands[name] is not None:
            name = "Right" if name == "Left" else "Left"
        if hands[name] is None:
            hands[name] = np.array(
                [[point.x * w, point.y * h, point.z * w] for point in landmarks],
                dtype=np.float32,
            )
    return hands["Left"], hands["Right"]


def pose6(res: PoseLandmarkerResult, w: int, h: int) -> FloatArray | None:
    """Return shoulder, elbow, and wrist landmarks in pixels."""
    if not res.pose_landmarks:
        return None
    landmarks = res.pose_landmarks[0]
    return np.array(
        [
            [landmarks[k].x * w, landmarks[k].y * h, landmarks[k].z * w]
            for k in POSE_IDX
        ],
        dtype=np.float32,
    )


def letter_vec(left: FloatArray | None, right: FloatArray | None) -> FloatArray | None:
    """Normalize both hands together and append two presence flags."""
    hands = [hand for hand in (left, right) if hand is not None]
    if not hands:
        return None
    points = hands[0] if len(hands) == 1 else np.concatenate(hands, axis=0)
    center = points.mean(axis=0)
    scale = float(np.linalg.norm(points - center, axis=1).max())
    if scale < 1e-6:
        scale = 1.0
    vector = np.zeros(LETTER_DIM, dtype=np.float32)
    if left is not None:
        vector[:63] = ((left - center) / scale).reshape(-1)
    if right is not None:
        vector[63:126] = ((right - center) / scale).reshape(-1)
    vector[126] = left is not None
    vector[127] = right is not None
    return vector


def frame_vec(
    left: FloatArray | None, right: FloatArray | None, p6: FloatArray
) -> FloatArray | None:
    """Normalize a phrase frame relative to its shoulder landmarks."""
    a, b = p6[0], p6[1]
    scale = float(np.hypot(a[0] - b[0], a[1] - b[1]))
    if scale < 1e-6:
        return None
    center = (a + b) / 2
    vector = np.zeros(FRAME_DIM, dtype=np.float32)
    if left is not None:
        vector[:63] = ((left - center) / scale).reshape(-1)
    if right is not None:
        vector[63:126] = ((right - center) / scale).reshape(-1)
    vector[126:] = ((p6 - center) / scale).reshape(-1)
    return vector


def resample(frames: Sequence[FloatArray]) -> FloatArray:
    """Sample frames at evenly spaced indices and return a flat vector."""
    if len(frames) == 0:
        raise ValueError("At least one frame is required for resampling.")
    # ! Match JavaScript's rounding at half-integer frame indices.
    last = len(frames) - 1
    indices = [int(i * last / (T - 1) + 0.5) for i in range(T)]
    return np.concatenate([frames[index] for index in indices], dtype=np.float32)
