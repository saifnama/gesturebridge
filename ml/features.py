"""MUST stay identical to web/src/features.ts. Points are in pixel units: (x*W, y*H, z*W)."""
import numpy as np
from pathlib import Path

T = 16
POSE_IDX = [11, 12, 13, 14, 15, 16]
MODELS = Path(__file__).resolve().parent.parent / "web" / "public" / "models"
HAND_MODEL = MODELS / "hand_landmarker.task"
POSE_MODEL = MODELS / "pose_landmarker_lite.task"


def assign(res, w, h, swap=False):
    """Hand slots by MediaPipe handedness label (same rule as the browser). swap=True if your images are mirrored."""
    hands = {"Left": None, "Right": None}
    for lms, cats in zip(res.hand_landmarks, res.handedness):
        name = cats[0].category_name
        if swap:
            name = "Right" if name == "Left" else "Left"
        if hands[name] is not None:
            name = "Right" if name == "Left" else "Left"
        if hands[name] is None:
            hands[name] = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], np.float32)
    return hands["Left"], hands["Right"]


def pose6(res, w, h):
    if not res.pose_landmarks:
        return None
    l = res.pose_landmarks[0]
    return np.array([[l[k].x * w, l[k].y * h, l[k].z * w] for k in POSE_IDX], np.float32)


def letter_vec(left, right):
    pts = [a for a in (left, right) if a is not None]
    if not pts:
        return None
    P = np.concatenate(pts, 0)
    c = P.mean(0)
    s = float(np.linalg.norm(P - c, axis=1).max())
    if s < 1e-6:
        s = 1.0
    v = np.zeros(128, np.float32)
    if left is not None:
        v[0:63] = ((left - c) / s).reshape(-1)
    if right is not None:
        v[63:126] = ((right - c) / s).reshape(-1)
    v[126] = left is not None
    v[127] = right is not None
    return v


def frame_vec(left, right, p6):
    a, b = p6[0], p6[1]
    s = float(np.hypot(a[0] - b[0], a[1] - b[1]))
    if s < 1e-6:
        return None
    c = (a + b) / 2
    v = np.zeros(144, np.float32)
    if left is not None:
        v[0:63] = ((left - c) / s).reshape(-1)
    if right is not None:
        v[63:126] = ((right - c) / s).reshape(-1)
    v[126:144] = ((p6 - c) / s).reshape(-1)
    return v


def resample(frames):
    n = len(frames)
    idx = [int(np.floor(i * (n - 1) / (T - 1) + 0.5)) for i in range(T)]
    return np.concatenate([frames[k] for k in idx]).astype(np.float32)
