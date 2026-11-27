"""INCLUDE videos -> phrase samples (16 x 144 each).
Usage: python extract_include.py --root path/to/INCLUDE --signs "Thank you,Sorry,Hello"
Finds folders named like '55. Thank you'. Labels come from the FOLDER name (the HF metadata label column has errors)."""
import argparse, re
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
from features import HAND_MODEL, POSE_MODEL, assign, pose6, frame_vec, resample

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--signs", default="", help="comma-separated names as they appear after the number in the folder")
ap.add_argument("--all", action="store_true", help="use every folder that contains videos (folder name = label)")
ap.add_argument("--out", default="data/phrases_include.npz")
ap.add_argument("--swap-hands", action="store_true")
a = ap.parse_args()
want = {s.strip().lower(): s.strip() for s in a.signs.split(",") if s.strip()}
assert want or a.all, "pass --signs \"A,B\" or --all"
VIDS = (".mov", ".mp4", ".avi")

def landmarkers():
    h = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2))
    p = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=mpp.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=vision.RunningMode.VIDEO, num_poses=1))
    return h, p

X, y, found = [], [], {}
for d in sorted(p for p in Path(a.root).rglob("*") if p.is_dir()):
    name = re.sub(r"^\d+\.\s*", "", d.name).strip().lower()
    vids = [p for p in sorted(d.iterdir()) if p.suffix.lower() in VIDS]
    if not vids or (name not in want and not a.all):
        continue
    label = want.get(name, re.sub(r"^\d+\.\s*", "", d.name).strip())
    for vf in vids:
        hand, pose = landmarkers()
        cap = cv2.VideoCapture(str(vf))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frames, i = [], 0
        while True:
            ok, img = cap.read()
            if not ok:
                break
            if img.shape[1] > 640:
                k = 640 / img.shape[1]; img = cv2.resize(img, None, fx=k, fy=k)
            h, w = img.shape[:2]
            m = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ts = int(i * 1000 / fps); i += 1
            hr, pr = hand.detect_for_video(m, ts), pose.detect_for_video(m, ts)
            l, r = assign(hr, w, h, a.swap_hands); p6 = pose6(pr, w, h)
            if p6 is not None and (l is not None or r is not None):
                f = frame_vec(l, r, p6)
                if f is not None:
                    frames.append(f)
        cap.release()
        if len(frames) >= 8:
            X.append(resample(frames)); y.append(label); found[label] = found.get(label, 0) + 1
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(a.out, X=np.array(X), y=np.array(y))
print("saved", len(X), "samples ->", a.out)
print("videos used per sign:", found)
missing = [v for v in want.values() if v not in found]
if missing:
    print("NOT FOUND or no usable frames:", missing, "(record these yourself in the app)")
