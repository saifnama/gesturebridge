"""OPTIONAL upgrade: train a GRU phrase classifier on the same data as train.py and export ONNX.
python train_phrases_onnx.py --phrases data/phrases_include.npz --rec isl_recordings.json
Writes web/public/models/phrases.onnx + phrases.labels.json (the app prefers these over phrases.json)."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

T, D = 16, 144
ap = argparse.ArgumentParser()
ap.add_argument("--phrases", nargs="*", default=[]); ap.add_argument("--rec", nargs="*", default=[])
ap.add_argument("--rec-weight", type=int, default=3)
ap.add_argument("--epochs", type=int, default=80)
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "web" / "public" / "models"))
a = ap.parse_args()
torch.manual_seed(0); np.random.seed(0)

pairs = []
for f in a.phrases:
    d = np.load(f); pairs += [(str(l), x) for x, l in zip(d["X"], d["y"])]
own = []
for f in a.rec:
    own += [(r["label"], np.array(r["v"], np.float32)) for r in json.load(open(f)).get("phrases", [])]
pairs += own * a.rec_weight
assert pairs, "no phrase data: pass --phrases and/or --rec"
labels = sorted({p[0] for p in pairs})
X = np.stack([p[1] for p in pairs]).reshape(-1, T, D).astype(np.float32)
y = np.array([labels.index(p[0]) for p in pairs])
idx = np.random.permutation(len(X)); k = max(1, len(X) // 7)
va, tr = idx[:k], idx[k:]


class Net(nn.Module):
    def __init__(self, C):
        super().__init__()
        self.gru = nn.GRU(D, 128, num_layers=2, batch_first=True, dropout=0.2)
        self.drop = nn.Dropout(0.3); self.fc = nn.Linear(128, C)
    def forward(self, x):                      # x: (batch, 16, 144) -> logits
        o, _ = self.gru(x)
        return self.fc(self.drop(o.mean(1)))


C = len(labels); net = Net(C)
cnt = np.bincount(y[tr], minlength=C).astype(np.float32)
lossf = nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum() / (C * np.maximum(cnt, 1))))
opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4)
Xt, yt, Xv, yv = torch.tensor(X[tr]), torch.tensor(y[tr]), torch.tensor(X[va]), y[va]
best, bacc = None, -1.0
for ep in range(a.epochs):
    net.train(); perm = torch.randperm(len(Xt))
    for i in range(0, len(Xt), 64):
        b = perm[i:i + 64]; x = Xt[b]
        x = x * (0.9 + 0.2 * torch.rand(len(b), 1, 1)) + 0.02 * torch.randn_like(x)   # scale + noise augmentation
        opt.zero_grad(); lossf(net(x), yt[b]).backward(); opt.step()
    net.eval()
    with torch.no_grad():
        acc = float((net(Xv).argmax(1).numpy() == yv).mean())
    if acc >= bacc:
        bacc, best = acc, {k: v.clone() for k, v in net.state_dict().items()}
net.load_state_dict(best); net.eval()
print(f"phrases GRU: {C} classes {labels}, val acc {bacc:.3f} (random split: test live!)")

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
path = out / "phrases.onnx"
kw = dict(input_names=["x"], output_names=["logits"], dynamic_axes={"x": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
dummy = torch.zeros(1, T, D)
try:
    torch.onnx.export(net, dummy, str(path), dynamo=False, **kw)   # legacy exporter: no extra dependencies
except TypeError:
    torch.onnx.export(net, dummy, str(path), **kw)
json.dump(labels, open(out / "phrases.labels.json", "w"))

# parity check: ONNX Runtime output must equal PyTorch
import onnxruntime as ort
sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
n = min(50, len(Xv)); xs = Xv[:n].numpy()
with torch.no_grad():
    ref = net(torch.tensor(xs)).numpy()
got = sess.run(["logits"], {"x": xs})[0]
diff = float(np.abs(ref - got).max())
print(f"wrote {path} | max |torch - onnx| = {diff:.2e}")
assert diff < 1e-3, "ONNX output does not match PyTorch"
