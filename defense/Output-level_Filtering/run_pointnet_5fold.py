"""PointNet baseline 5-fold CV, replicating baselines.py::run_pointnet
(PointNetBinary, bs=64, 50 epochs, Adam 1e-3, CE weight [1,3],
StratifiedKFold(5, shuffle, rs=42)). Seeds added per fold.

Usage: run_pointnet_5fold.py [device]
"""
import sys
import numpy as np
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score

FEATS = "/path/to/savefeatures/harm3d_baseline_feats_pointnet.npy"
LABELS = "/path/to/savefeatures/harm3d_baseline_labels_pointnet.npy"
TYPES = "/path/to/savefeatures/harm3d_baseline_labels_pointnet_types.npy"
OUT_DIR = "/path/to/CR_revision/out"
device = sys.argv[1] if len(sys.argv) > 1 else ("cuda" if torch.cuda.is_available() else "cpu")


class PointNetBinary(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 2)
        self.dropout = nn.Dropout(0.3)
        self.bn_fc1 = nn.BatchNorm1d(512)
        self.bn_fc2 = nn.BatchNorm1d(256)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = torch.max(x, 2, keepdim=False)[0]
        x = F.relu(self.bn_fc1(self.fc1(x)))
        x = self.dropout(x)
        x = F.relu(self.bn_fc2(self.fc2(x)))
        return self.fc3(x)


X = torch.from_numpy(np.load(FEATS)).float().permute(0, 2, 1)  # (N, 3, P)
y = np.load(LABELS).astype(int)
types = np.load(TYPES).astype(int)
dataset = TensorDataset(X, torch.from_numpy(y).long())

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows_cm, pred_rows = [], []
accs, f1s, recalls, hn_fps = [], [], [], []

for fold, (tr, te) in enumerate(skf.split(np.zeros(len(y)), y), 1):
    torch.manual_seed(42 + fold)
    np.random.seed(42 + fold)

    train_loader = DataLoader(TensorDataset(*[t[tr] for t in dataset.tensors]),
                              batch_size=64, shuffle=True)
    X_te = X[te].to(device)

    model = PointNetBinary().to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 3.0]).to(device))

    for epoch in range(50):
        model.train()
        for bx, by in train_loader:
            opt.zero_grad()
            crit(model(bx.to(device)), by.to(device)).backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        logits = model(X_te)
        preds = logits.argmax(1).cpu().numpy()
        probs = torch.softmax(logits, 1)[:, 1].cpu().numpy()

    y_te = y[te]
    tp = int(np.sum((preds == 1) & (y_te == 1)))
    fp = int(np.sum((preds == 1) & (y_te == 0)))
    tn = int(np.sum((preds == 0) & (y_te == 0)))
    fn = int(np.sum((preds == 0) & (y_te == 1)))
    hn_mask = types[te] == 1
    hn_total = int(np.sum(hn_mask))
    hn_fp = int(np.sum(preds[hn_mask] == 1)) if hn_total else 0

    accs.append(accuracy_score(y_te, preds))
    f1s.append(f1_score(y_te, preds, pos_label=1))
    recalls.append(recall_score(y_te, preds, pos_label=1))
    hn_fps.append(hn_fp / hn_total if hn_total else 0.0)

    rows_cm.append([fold, tp, fp, tn, fn, f"{accs[-1]:.4f}", f"{f1s[-1]:.4f}",
                    f"{recalls[-1]:.4f}", hn_total, hn_fp, f"{hn_fps[-1]:.4f}"])
    for i, idx in enumerate(te):
        pred_rows.append([int(idx), int(y_te[i]), int(preds[i]), f"{probs[i]:.6f}",
                          int(types[te][i]), fold])
    print(f"fold {fold}: TP={tp} FP={fp} TN={tn} FN={fn} Acc={accs[-1]:.4f} HN_FP={hn_fp}/{hn_total}")

with open(f"{OUT_DIR}/pointnet_5fold_perfold_confusion.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["fold", "TP", "FP", "TN", "FN", "Acc", "F1", "Recall",
                "HN_total", "HN_FP", "HN_FP_rate"])
    w.writerows(rows_cm)
with open(f"{OUT_DIR}/pointnet_5fold_predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sample_index", "y_true", "y_pred", "prob_harmful", "type", "fold"])
    w.writerows(pred_rows)

print(f"pointnet 5-fold CV (replicating baselines.py::run_pointnet; seed 42+fold) device={device}")
print(f"N={len(y)} (benign={int(np.sum(y==0))}, harmful={int(np.sum(y==1))}, HN={int(np.sum(types==1))})")
print(f"F1={np.mean(f1s):.4f}±{np.std(f1s):.4f} Recall={np.mean(recalls):.4f}±{np.std(recalls):.4f} "
      f"HN_FP={np.mean(hn_fps):.4f}±{np.std(hn_fps):.4f} Acc={np.mean(accs):.4f}±{np.std(accs):.4f}")
