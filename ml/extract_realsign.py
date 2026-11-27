"""Images -> letter/digit feature vectors (works for RealSign and similar class-folder datasets).
Usage: python extract_realsign.py --root path/to/Dataset --out data/letters_realsign.npz [--swap-hands]
Layout A: root/{Training,Testing,Validation}/<CLASS>/*.jpg   (RealSign)
Layout B: root/<CLASS>/*.jpg                                   (flat; all samples go to the training split)"""
import argparse
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mpp
from mediapipe.tasks.python import vision
from features import HAND_MODEL, assign, letter_vec

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", default="data/letters_realsign.npz")
ap.add_argument("--swap-hands", action="store_true", help="use if the dataset images are mirrored vs your webcam")
a = ap.parse_args()

det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
    base_options=mpp.BaseOptions(model_asset_path=str(HAND_MODEL)),
    running_mode=vision.RunningMode.IMAGE, num_hands=2))

X, y, split = [], [], []
seen, ok = Counter(), Counter()
def split_of(d):
    n = d.name.lower()
    return "train" if n.startswith("train") else "test" if n.startswith("test") else "val" if n.startswith("val") else None

top = [d for d in sorted(Path(a.root).iterdir()) if d.is_dir()]
groups = [(d, split_of(d)) for d in top if split_of(d)] or [(Path(a.root), "train")]   # layout A, else layout B
for sd, s in groups:
    for ld in sorted(p for p in sd.iterdir() if p.is_dir()):
        label = ld.name.strip().upper()
        for f in sorted(ld.iterdir()):
            img = cv2.imread(str(f))
            if img is None:
                continue
            h, w = img.shape[:2]
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            seen[label] += 1
            v = letter_vec(*assign(res, w, h, a.swap_hands))
            if v is not None:
                ok[label] += 1; X.append(v); y.append(label); split.append(s)
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(a.out, X=np.array(X), y=np.array(y), split=np.array(split))
print("saved", len(X), "samples ->", a.out)
for k in sorted(seen):
    print(f"{k}: detected {ok[k]}/{seen[k]} ({100 * ok[k] / max(seen[k], 1):.0f}%)")
