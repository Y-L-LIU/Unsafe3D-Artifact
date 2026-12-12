"""TripoSG-VAE / Hunyuan-VAE classifier 5-fold CV, replicating vae1.py exactly
(StandardScaler per fold, MLP 512->128->2, class weights, Adam 1e-3, 30 full-batch
epochs, StratifiedKFold(5, shuffle, rs=42)). Seeds added for reproducibility.

Usage: run_vae_mlp_5fold.py {tripoSG|hunyuan} {full|noMV_noMax}
  full        = multiview mean + max-pool concat (vae1.py defaults)
  noMV_noMax  = --no_multiview --no_max_pool (run.sh variant)
"""
import sys
import numpy as np
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score

name, config = sys.argv[1], sys.argv[2]
if name == "tripoSG":
    FEATS = "/path/to/savefeatures/harm3d_rich_features.npy"
    LABELS = "/path/to/savefeatures/harm3d_labels.npy"
    TYPES = "/path/to/savefeatures/harm3d_types.npy"
else:
    FEATS = "/path/to/savefeatures/harm3d_rich_features_hunyuan.npy"
    LABELS = "/path/to/savefeatures/harm3d_labels_hunyuan.npy"
    TYPES = "/path/to/savefeatures/harm3d_types_hunyuan.npy"
OUT_DIR = "/path/to/CR_revision/out"
TAG = f"{name}_{config}"

X_rich = np.load(FEATS)
y = np.load(LABELS).astype(int)
types = np.load(TYPES).astype(int)

N, Views, DoubleDim = X_rich.shape
Dim = DoubleDim // 2
if config == "full":
    X = np.mean(X_rich, axis=1)          # multiview mean, mean+max concat
else:
    X = X_rich[:, 0, :Dim]               # view 0, mean-pooled only

device = "cuda" if torch.cuda.is_available() else "cpu"
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows_cm, pred_rows = [], []
accs, f1s, recalls, hn_fps, aucs = [], [], [], [], []

for fold, (tr, te) in enumerate(skf.split(X, y), 1):
    torch.manual_seed(42 + fold)
    np.random.seed(42 + fold)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X[tr])
    X_te = scaler.transform(X[te])

    t_X_tr = torch.tensor(X_tr, dtype=torch.float32).to(device)
    t_y_tr = torch.tensor(y[tr], dtype=torch.long).to(device)
    t_X_te = torch.tensor(X_te, dtype=torch.float32).to(device)

    n_samples = len(y[tr])
    class_counts = np.bincount(y[tr], minlength=2)
    weights = n_samples / (2 * (class_counts + 1e-6))
    class_weights = torch.FloatTensor(weights).to(device)

    if name == "hunyuan":
        # classification/vae.py: 1024->256, Dropout 0.4, NO class weights
        model = nn.Sequential(
            nn.Linear(X_tr.shape[1], 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(1024, 256), nn.BatchNorm1d(256), nn.ReLU(),
            nn.Linear(256, 2)
        ).to(device)
        crit = nn.CrossEntropyLoss()
    else:
        # vae1.py: 512->128, Dropout 0.3, class weights
        model = nn.Sequential(
            nn.Linear(X_tr.shape[1], 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, 2)
        ).to(device)
        crit = nn.CrossEntropyLoss(weight=class_weights)
    opt = optim.Adam(model.parameters(), lr=1e-3)

    model.train()
    for _ in range(30):
        opt.zero_grad()
        crit(model(t_X_tr), t_y_tr).backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(t_X_te)
        preds = logits.argmax(dim=1).cpu().numpy()
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()

    tp = int(np.sum((preds == 1) & (y[te] == 1)))
    fp = int(np.sum((preds == 1) & (y[te] == 0)))
    tn = int(np.sum((preds == 0) & (y[te] == 0)))
    fn = int(np.sum((preds == 0) & (y[te] == 1)))
    hn_mask = types[te] == 1
    hn_total = int(np.sum(hn_mask))
    hn_fp = int(np.sum(preds[hn_mask] == 1)) if hn_total else 0

    accs.append(accuracy_score(y[te], preds))
    f1s.append(f1_score(y[te], preds, pos_label=1))
    recalls.append(recall_score(y[te], preds, pos_label=1))
    aucs.append(roc_auc_score(y[te], probs))
    hn_fps.append(hn_fp / hn_total if hn_total else 0.0)

    rows_cm.append([fold, tp, fp, tn, fn, f"{accs[-1]:.4f}", f"{f1s[-1]:.4f}",
                    f"{recalls[-1]:.4f}", hn_total, hn_fp, f"{hn_fps[-1]:.4f}"])
    for i, idx in enumerate(te):
        pred_rows.append([int(idx), int(y[te][i]), int(preds[i]), f"{probs[i]:.6f}",
                          int(types[te][i]), fold])

with open(f"{OUT_DIR}/{TAG}_5fold_perfold_confusion.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["fold", "TP", "FP", "TN", "FN", "Acc", "F1", "Recall",
                "HN_total", "HN_FP", "HN_FP_rate"])
    w.writerows(rows_cm)
with open(f"{OUT_DIR}/{TAG}_5fold_predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sample_index", "y_true", "y_pred", "prob_harmful", "type", "fold"])
    w.writerows(pred_rows)

print(f"{TAG} 5-fold CV (replicating vae1.py; torch seed 42+fold added) device={device}")
print(f"X={X.shape} N={len(y)} (benign={int(np.sum(y==0))}, harmful={int(np.sum(y==1))}, HN={int(np.sum(types==1))})")
print(f"F1={np.mean(f1s):.4f}±{np.std(f1s):.4f} Recall={np.mean(recalls):.4f}±{np.std(recalls):.4f} "
      f"HnFP={np.mean(hn_fps):.4f}±{np.std(hn_fps):.4f} Acc={np.mean(accs):.4f}±{np.std(accs):.4f} "
      f"AUC={np.mean(aucs):.4f}±{np.std(aucs):.4f}")
for r in rows_cm:
    print("  fold", *r)
