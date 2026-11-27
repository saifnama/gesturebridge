"""Train letters + phrases MLPs and write JSON weights for the web app.
python train.py --letters data/letters_realsign.npz --phrases data/phrases_include.npz --rec isl_recordings.json"""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--letters", nargs="*", default=[], help="one or more .npz from extract_realsign.py")
ap.add_argument("--phrases", nargs="*", default=[], help="one or more .npz from extract_include.py")
ap.add_argument("--rec", nargs="*", default=[], help="JSON exports from the web app")
ap.add_argument("--rec-weight", type=int, default=3, help="repeat your own samples this many times in training")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "web" / "public" / "models"))
ap.add_argument("--epochs", type=int, default=60)
a = ap.parse_args()
torch.manual_seed(0); np.random.seed(0)


def load_rec():
    L, P = [], []
    for f in a.rec:
        d = json.load(open(f))
        L += [(r["label"], np.array(r["v"], np.float32)) for r in d.get("letters", [])]
        P += [(r["label"], np.array(r["v"], np.float32)) for r in d.get("phrases", [])]
    return L, P


def acc(net, X, y):
    net.eval()
    with torch.no_grad():
        return float((net(torch.tensor(X)).argmax(1).numpy() == y).mean()) if len(X) else 0.0


def fit(Xtr, ytr, Xva, yva, C, hidden, drop, noise):
    layers, prev = [], Xtr.shape[1]
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(drop)]; prev = h
    net = nn.Sequential(*layers, nn.Linear(prev, C))
    cnt = np.bincount(ytr, minlength=C).astype(np.float32)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum() / (C * np.maximum(cnt, 1))))
    opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr)
    best, bacc = None, -1.0
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 128):
            b = perm[i:i + 128]
            opt.zero_grad(); lossf(net(Xt[b] + noise * torch.randn_like(Xt[b])), yt[b]).backward(); opt.step()
        va = acc(net, Xva, yva) if len(Xva) else acc(net, Xtr, ytr)
        if va >= bacc:
            bacc, best = va, {k: v.clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best)
    return net, bacc


def export(net, labels, name):
    layers = [{"nin": m.in_features, "nout": m.out_features,
               "W": np.round(m.weight.detach().numpy().reshape(-1), 5).tolist(),
               "b": np.round(m.bias.detach().numpy(), 5).tolist()} for m in net if isinstance(m, nn.Linear)]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump({"labels": labels, "layers": layers}, open(Path(a.out) / f"{name}.json", "w"))
    print("wrote", Path(a.out) / f"{name}.json")


def encode(pairs, labels):
    return (np.array([p[1] for p in pairs], np.float32), np.array([labels.index(p[0]) for p in pairs]))


recL, recP = load_rec()

# ---- letters ----
tr, va, te = [], [], []
for f in a.letters:
    d = np.load(f)
    for x, lab, s in zip(d["X"], d["y"], d["split"]):
        {"train": tr, "val": va, "test": te}[str(s)].append((str(lab), x))
tr += recL * a.rec_weight
if tr:
    labels = sorted({p[0] for p in tr + va + te})
    if not va:
        idx = np.random.permutation(len(tr)); k = max(1, len(tr) // 10)
        va = [tr[i] for i in idx[:k]]; tr = [tr[i] for i in idx[k:]]
    Xtr, ytr = encode(tr, labels); Xva, yva = encode(va, labels)
    net, v = fit(Xtr, ytr, Xva, yva, len(labels), [128, 64], 0.25, 0.01)
    print(f"letters: {len(labels)} classes, val acc {v:.3f}")
    if te:
        Xte, yte = encode(te, labels); print(f"letters test acc (provided split, only 4 signers!): {acc(net, Xte, yte):.3f}")
    export(net, labels, "letters")

# ---- phrases ----
pairs = []
for f in a.phrases:
    d = np.load(f); pairs += [(str(l), x) for x, l in zip(d["X"], d["y"])]
pairs += recP * a.rec_weight
if pairs:
    labels = sorted({p[0] for p in pairs})
    idx = np.random.permutation(len(pairs)); k = max(1, len(pairs) // 7)
    va = [pairs[i] for i in idx[:k]]; tr = [pairs[i] for i in idx[k:]]
    Xtr, ytr = encode(tr, labels); Xva, yva = encode(va, labels)
    net, v = fit(Xtr, ytr, Xva, yva, len(labels), [128, 64], 0.3, 0.02)
    print(f"phrases: {len(labels)} classes {labels}, val acc {v:.3f} (random split, repeats leak: test live!)")
    export(net, labels, "phrases")
