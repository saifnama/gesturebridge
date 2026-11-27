"""Honest check of your data and models on a held-out split.
  1) trains a Random Forest baseline (sklearn) and reports accuracy, weakest classes, top confusions, single-sample latency
  2) optionally scores the exported web model JSON (letters.json / phrases.json) on the same samples, with the same math as the browser
python eval.py --task letters --data data/letters_realsign.npz data/letters_kaggle36.npz --model ../web/public/models/letters.json
python eval.py --task phrases --data data/phrases_include.npz --model ../web/public/models/phrases.json
Note: if a dataset has no 'test' split, a random 20% hold-out is used. Near-duplicate frames leak across it, so that number is optimistic."""
import argparse, json, time
from collections import Counter
import numpy as np
from sklearn.ensemble import RandomForestClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--task", choices=["letters", "phrases"], required=True)
ap.add_argument("--data", nargs="+", required=True)
ap.add_argument("--model", help="exported web model JSON to score on the same hold-out")
a = ap.parse_args()
rng = np.random.default_rng(0)

Xs, ys, ss = [], [], []
for f in a.data:
    d = np.load(f)
    Xs.append(d["X"]); ys.append(d["y"].astype(str))
    ss.append(d["split"].astype(str) if "split" in d.files else np.array(["?"] * len(d["X"])))
X, y, s = np.concatenate(Xs), np.concatenate(ys), np.concatenate(ss)
if (s == "test").any():
    te = s == "test"; src = "provided test split"
else:
    te = rng.random(len(X)) < 0.2; src = "RANDOM 20% hold-out (optimistic)"
Xtr, ytr, Xte, yte = X[~te], y[~te], X[te], y[te]
print(f"{len(Xtr)} train / {len(Xte)} test samples, {len(set(y))} classes, test = {src}")

rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0).fit(Xtr, ytr)
pred = rf.predict(Xte)
print(f"Random Forest baseline accuracy: {(pred == yte).mean():.3f}")
t = time.perf_counter()
for i in range(min(200, len(Xte))):
    rf.predict(Xte[i:i + 1])
print(f"RF single-sample latency on this machine: {(time.perf_counter() - t) / min(200, len(Xte)) * 1000:.1f} ms")

def report(name, pred):
    per = {c: float((pred[yte == c] == c).mean()) for c in sorted(set(yte))}
    print(f"[{name}] weakest classes:", ", ".join(f"{c} {v:.2f}" for c, v in sorted(per.items(), key=lambda kv: kv[1])[:6]))
    conf = Counter((t_, p_) for t_, p_ in zip(yte, pred) if t_ != p_).most_common(6)
    print(f"[{name}] top confusions (true->pred):", ", ".join(f"{t_}->{p_} x{n}" for (t_, p_), n in conf) or "none")

report("RF", pred)

if a.model:
    m = json.load(open(a.model)); labels = m["labels"]
    keep = np.isin(yte, labels)
    h = Xte[keep].astype(np.float32)
    for i, L in enumerate(m["layers"]):
        h = h @ np.array(L["W"], np.float32).reshape(L["nout"], L["nin"]).T + np.array(L["b"], np.float32)
        if i < len(m["layers"]) - 1:
            h = np.maximum(h, 0)
    mp = np.array(labels)[h.argmax(1)]
    print(f"Exported web model accuracy: {(mp == yte[keep]).mean():.3f} on {keep.sum()} samples ({(~keep).sum()} skipped: class not in model)")
    yte = yte[keep]; report("web model", mp)
