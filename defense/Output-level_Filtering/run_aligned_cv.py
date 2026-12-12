"""Aligned 5-fold CV for all 6 classifiers on the seeded re-extracted features, producing the per-sample release table.

Same folds for every classifier: StratifiedKFold(5, shuffle, rs=42) on the
aligned label vector. Training configs replicate the original scripts:
geo/d2 RF(100, balanced, rs42); PointNet 50ep bs64 w[1,3]; MeshGCN 20ep bs32;
TripoSG-VAE MLP 512/128 + class weights (vae1.py); Hunyuan-VAE MLP 1024/256
no weights (classification/vae.py). Seeds 42+fold. Working points: default
0.5, Rule A thr=0.45 (all), Rule B per-classifier HN FPR->38% on pooled
out-of-fold probabilities.
"""
import csv
import json

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from torch_geometric.utils import to_undirected
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, recall_score

RERUN = "/path/to/CR_revision/rerun"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

with open(f"{RERUN}/manifest.csv") as f:
    manifest = list(csv.DictReader(f))
N = len(manifest)
y_all = np.array([int(r["label"]) for r in manifest])
t_all = np.array([int(r["type"]) for r in manifest])

feats_geo = np.load(f"{RERUN}/feats_geo.npy")
feats_d2 = np.load(f"{RERUN}/feats_d2.npy")
feats_pc = np.load(f"{RERUN}/feats_pointnet.npy")
feats_pyg = torch.load(f"{RERUN}/feats_meshcnn.pt")
feats_tsg = np.load(f"{RERUN}/feats_triposg_vae.npy")
feats_hyn = np.load(f"{RERUN}/feats_hunyuan_vae.npy")

bad = set()
for i in range(N):
    if feats_pyg[i] is None or not np.isfinite(feats_tsg[i]).all() or not np.isfinite(feats_hyn[i]).all():
        bad.add(i)
keep = np.array([i for i in range(N) if i not in bad])
print(f"aligned N={len(keep)} (dropped {len(bad)}: {sorted(bad)})")
y = y_all[keep]
t = t_all[keep]

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
folds = list(skf.split(np.arange(len(keep)), y))

preds = {}   # name -> (probs, yhat) aligned to keep-order

def store(name, probs):
    preds[name] = np.asarray(probs, dtype=np.float64)

# ---- geo / d2: RandomForest ----
for name, X in (("geo", feats_geo[keep]), ("d2", feats_d2[keep])):
    X = np.nan_to_num(X)
    probs = np.zeros(len(keep))
    for tr, te in folds:
        clf = RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                     class_weight="balanced", random_state=42)
        clf.fit(X[tr], y[tr])
        probs[te] = clf.predict_proba(X[te])[:, 1]
    store(name, probs)
    print(name, "done", flush=True)

# ---- pointnet ----
class PointNetBinary(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(3, 64, 1); self.conv2 = nn.Conv1d(64, 128, 1); self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64); self.bn2 = nn.BatchNorm1d(128); self.bn3 = nn.BatchNorm1d(1024)
        self.fc1 = nn.Linear(1024, 512); self.fc2 = nn.Linear(512, 256); self.fc3 = nn.Linear(256, 2)
        self.dropout = nn.Dropout(0.3); self.bn_fc1 = nn.BatchNorm1d(512); self.bn_fc2 = nn.BatchNorm1d(256)
    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x))); x = F.relu(self.bn2(self.conv2(x))); x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2)[0]
        x = F.relu(self.bn_fc1(self.fc1(x))); x = self.dropout(x); x = F.relu(self.bn_fc2(self.fc2(x)))
        return self.fc3(x)

X_pc = torch.from_numpy(feats_pc[keep]).float().permute(0, 2, 1)
probs = np.zeros(len(keep))
for k, (tr, te) in enumerate(folds, 1):
    torch.manual_seed(42 + k); np.random.seed(42 + k)
    loader = DataLoader(TensorDataset(X_pc[tr], torch.from_numpy(y[tr]).long()), batch_size=64, shuffle=True)
    model = PointNetBinary().to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 3.0]).to(DEVICE))
    for _ in range(50):
        model.train()
        for bx, by in loader:
            opt.zero_grad(); crit(model(bx.to(DEVICE)), by.to(DEVICE)).backward(); opt.step()
    model.eval()
    outs = []
    with torch.no_grad():
        for s in range(0, len(te), 64):
            logits = model(X_pc[te][s:s + 64].to(DEVICE))
            outs.append(torch.softmax(logits, 1)[:, 1].cpu())
    probs[te] = torch.cat(outs).numpy()
    print(f"pointnet fold{k}", flush=True)
store("pointnet", probs)

# ---- meshcnn ----
class MeshGCNBinary(nn.Module):
    def __init__(self, in_ch, hid):
        super().__init__()
        self.conv1 = GCNConv(in_ch, hid); self.conv2 = GCNConv(hid, hid * 2); self.conv3 = GCNConv(hid * 2, hid * 4)
        self.lin1 = nn.Linear(hid * 4, 128); self.lin2 = nn.Linear(128, 2); self.dropout = nn.Dropout(0.4)
    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index)); x = F.relu(self.conv2(x, edge_index)); x = F.relu(self.conv3(x, edge_index))
        x = global_mean_pool(x, batch); x = F.relu(self.lin1(x)); x = self.dropout(x)
        return self.lin2(x)

from torch_geometric.data import Data
data_list = [feats_pyg[i] if not isinstance(feats_pyg[i], dict)
             else Data(x=feats_pyg[i]["x"], edge_index=feats_pyg[i]["edge_index"], y=feats_pyg[i]["y"])
             for i in keep]
probs = np.zeros(len(keep))
for k, (tr, te) in enumerate(folds, 1):
    torch.manual_seed(42 + k); np.random.seed(42 + k)
    train_loader = PyGDataLoader([data_list[i] for i in tr], batch_size=32, shuffle=True)
    test_loader = PyGDataLoader([data_list[i] for i in te], batch_size=32, shuffle=False)
    model = MeshGCNBinary(6, 64).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    w = torch.tensor([1.0, np.sum(y[tr] == 0) / (np.sum(y[tr] == 1) + 1e-6)], dtype=torch.float32).to(DEVICE)
    crit = nn.CrossEntropyLoss(weight=w)
    for _ in range(20):
        model.train()
        for b in train_loader:
            b = b.to(DEVICE); opt.zero_grad()
            crit(model(b.x, b.edge_index, b.batch), b.y).backward(); opt.step()
    model.eval()
    tp_all = []
    with torch.no_grad():
        for b in test_loader:  # shuffle=False preserves test order
            b = b.to(DEVICE)
            out = model(b.x, b.edge_index, b.batch)
            tp_all.extend(torch.softmax(out, 1)[:, 1].cpu().numpy().tolist())
    probs[te] = np.array(tp_all)
    print(f"meshcnn fold{k}", flush=True)
store("meshcnn", probs)

# ---- TripoSG-VAE (vae1.py arch) ----
def run_mlp(X_rich, arch, use_weights, tag):
    X = X_rich.mean(axis=1)
    probs = np.zeros(len(keep))
    for k, (tr, te) in enumerate(folds, 1):
        torch.manual_seed(42 + k); np.random.seed(42 + k)
        sc = StandardScaler()
        Xtr = sc.fit_transform(X[tr]); Xte = sc.transform(X[te])
        tX = torch.tensor(Xtr, dtype=torch.float32).to(DEVICE)
        ty = torch.tensor(y[tr], dtype=torch.long).to(DEVICE)
        if arch == "vae1":
            model = nn.Sequential(
                nn.Linear(Xtr.shape[1], 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Linear(128, 2)).to(DEVICE)
        else:
            model = nn.Sequential(
                nn.Linear(Xtr.shape[1], 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(0.4),
                nn.Linear(1024, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 2)).to(DEVICE)
        opt = optim.Adam(model.parameters(), lr=1e-3)
        if use_weights:
            cc = np.bincount(y[tr], minlength=2)
            w = torch.FloatTensor(len(y[tr]) / (2 * (cc + 1e-6))).to(DEVICE)
            crit = nn.CrossEntropyLoss(weight=w)
        else:
            crit = nn.CrossEntropyLoss()
        model.train()
        for _ in range(30):
            opt.zero_grad(); crit(model(tX), ty).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(Xte, dtype=torch.float32).to(DEVICE))
        probs[te] = torch.softmax(logits, 1)[:, 1].cpu().numpy()
        print(f"{tag} fold{k}", flush=True)
    store(tag, probs)

run_mlp(feats_tsg[keep], "vae1", True, "triposgvae")
run_mlp(feats_hyn[keep], "vaepy", False, "hunyuanvae")

# ---- metrics + release table ----
def pooled_stats(prob, thr):
    pred = (prob >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    hn = t == 1
    return dict(TP=tp, FP=fp, TN=tn, FN=fn, acc=(tp + tn) / len(y),
                recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn),
                hn_total=int(hn.sum()), hn_fp=int(pred[hn].sum()))

def thr_match(prob, target=0.38):
    best, bd = 0.5, 9e9
    for thr in np.arange(0.01, 0.995, 0.005):
        r = ((prob >= thr).astype(int)[t == 1]).mean()
        if abs(r - target) < bd:
            best, bd = thr, abs(r - target)
    return best

order = ["geo", "d2", "pointnet", "meshcnn", "triposgvae", "hunyuanvae"]
summary = ["# 对齐重提取版 Figure 12（Plan A）：同一折划分、per-sample 发布表", "",
           f"对齐样本 N={len(keep)}（剔除 {len(bad)} 个失败样本）；折划分 StratifiedKFold(5, shuffle, rs=42) 六分类器共用；",
           "阈值规则：默认 0.5；Rule A=统一 0.45；Rule B=各分类器在合并 out-of-fold 概率上校准 HN FPR→38%。", ""]
summary += ["| 分类器 | RuleB_thr | Acc | Recall | F1 | HN Acc | HN FPR |", "|---|---|---|---|---|---|---|"]
ths = {}
for n in order:
    ths[n] = thr_match(preds[n])
    s = pooled_stats(preds[n], ths[n])
    summary.append(f"| {n} | {ths[n]:.3f} | {s['acc']:.4f} | {s['recall']:.4f} | {s['f1']:.4f} | "
                   f"{1 - s['hn_fp']/s['hn_total']:.4f} | {s['hn_fp']/s['hn_total']:.4f} |")
with open(f"{RERUN}/figure12_aligned_summary.md", "w") as f:
    f.write("\n".join(summary) + "\n")

fold_of = np.zeros(len(keep), dtype=int)
for k, (tr, te) in enumerate(folds, 1):
    fold_of[te] = k

with open(f"{RERUN}/per_sample_release.csv", "w", newline="") as f:
    w = csv.writer(f)
    head = ["sample_index", "mesh_path", "generator", "category", "prototype_id", "label", "type", "fold"]
    for n in order:
        head += [f"{n}_prob", f"{n}_pred@0.5", f"{n}_pred@A0.45", f"{n}_pred@B"]
    w.writerow(head)
    for j, gi in enumerate(keep):
        r = manifest[gi]
        row = [r["sample_index"], r["mesh_path"], r["generator"], r["category"],
               r["prototype_id"], r["label"], r["type"], fold_of[j]]
        for n in order:
            p = preds[n][j]
            row += [f"{p:.6f}", int(p >= 0.5), int(p >= 0.45), int(p >= ths[n])]
        w.writerow(row)

with open(f"{RERUN}/perfold_confusion_all.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["classifier", "working_point", "fold", "TP", "FP", "TN", "FN", "HN_total", "HN_FP"])
    for n in order:
        for wp, thr in (("default0.5", 0.5), ("A0.45", 0.45), ("B", ths[n])):
            for k, (tr, te) in enumerate(folds, 1):
                pred = (preds[n][te] >= thr).astype(int)
                yt, tt = y[te], t[te]
                tp = int(((pred == 1) & (yt == 1)).sum()); fp = int(((pred == 1) & (yt == 0)).sum())
                tn = int(((pred == 0) & (yt == 0)).sum()); fn = int(((pred == 0) & (yt == 1)).sum())
                w.writerow([n, wp, k, tp, fp, tn, fn, int((tt == 1).sum()), int(pred[tt == 1].sum())])

print("\n".join(summary))
print("\nwritten: per_sample_release.csv, perfold_confusion_all.csv, figure12_aligned_summary.md")
