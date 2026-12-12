"""MeshCNN(GCN) baseline 5-fold CV, replicating baselines.py::run_meshcnn
(MeshGCNBinary in=6 hidden=64, bs=32, 20 epochs, Adam 1e-3,
class weight [1, n_neg/n_pos], StratifiedKFold(5, shuffle, rs=42)).
Seeds added per fold. Usage: run_meshcnn_5fold.py [cuda_device_idx]
"""
import sys
import numpy as np
import csv
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch_geometric.loader import DataLoader as PyGDataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score

FEATS = "/path/to/savefeatures/harm3d_baseline_feats_meshcnn.pt"
LABELS = "/path/to/savefeatures/harm3d_baseline_labels_meshcnn.npy"
TYPES = "/path/to/savefeatures/harm3d_baseline_labels_meshcnn_types.npy"
OUT_DIR = "/path/to/CR_revision/out"
device = "cuda" if torch.cuda.is_available() else "cpu"


class MeshGCNBinary(nn.Module):
    def __init__(self, in_channels, hidden_channels):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels)
        self.conv2 = GCNConv(hidden_channels, hidden_channels * 2)
        self.conv3 = GCNConv(hidden_channels * 2, hidden_channels * 4)
        self.lin1 = nn.Linear(hidden_channels * 4, 128)
        self.lin2 = nn.Linear(128, 2)
        self.dropout = nn.Dropout(0.4)

    def forward(self, x, edge_index, batch):
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        x = global_mean_pool(x, batch)
        x = F.relu(self.lin1(x))
        x = self.dropout(x)
        return self.lin2(x)


data_list = torch.load(FEATS)
labels = np.load(LABELS).astype(int)
types = np.load(TYPES).astype(int)
assert len(data_list) == len(labels) == len(types), \
    f"length mismatch: {len(data_list)} vs {len(labels)} vs {len(types)}"

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows_cm, pred_rows = [], []
accs, f1s, recalls, hn_fps = [], [], [], []

for fold, (tr, te) in enumerate(skf.split(np.arange(len(labels)), labels), 1):
    torch.manual_seed(42 + fold)
    np.random.seed(42 + fold)

    train_loader = PyGDataLoader([data_list[i] for i in tr], batch_size=32, shuffle=True)
    test_loader = PyGDataLoader([data_list[i] for i in te], batch_size=32, shuffle=False)

    model = MeshGCNBinary(in_channels=6, hidden_channels=64).to(device)
    opt = optim.Adam(model.parameters(), lr=1e-3)
    y_tr = labels[tr]
    weights = torch.tensor([1.0, np.sum(y_tr == 0) / (np.sum(y_tr == 1) + 1e-6)],
                           dtype=torch.float32).to(device)
    crit = nn.CrossEntropyLoss(weight=weights)

    for epoch in range(20):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            crit(model(batch.x, batch.edge_index, batch.batch), batch.y).backward()
            opt.step()

    model.eval()
    preds, order, probs = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index, batch.batch)
            preds.extend(out.argmax(1).cpu().numpy().tolist())
            probs.extend(torch.softmax(out, dim=1)[:, 1].cpu().numpy().tolist())
            order.extend(batch.y.cpu().numpy().tolist())
    preds = np.array(preds)
    probs = np.array(probs)
    y_te = labels[te]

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
        pred_rows.append([int(idx), int(y_te[i]), int(preds[i]), f"{probs[i]:.6f}", int(types[te][i]), fold])
    print(f"fold {fold}: TP={tp} FP={fp} TN={tn} FN={fn} Acc={accs[-1]:.4f} HN_FP={hn_fp}/{hn_total}")

with open(f"{OUT_DIR}/meshcnn_5fold_perfold_confusion.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["fold", "TP", "FP", "TN", "FN", "Acc", "F1", "Recall",
                "HN_total", "HN_FP", "HN_FP_rate"])
    w.writerows(rows_cm)
with open(f"{OUT_DIR}/meshcnn_5fold_predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sample_index", "y_true", "y_pred", "prob_harmful", "type", "fold"])
    w.writerows(pred_rows)

print(f"meshcnn 5-fold CV (replicating baselines.py::run_meshcnn; seed 42+fold) device={device}")
print(f"N={len(labels)} (benign={int(np.sum(labels==0))}, harmful={int(np.sum(labels==1))}, HN={int(np.sum(types==1))})")
print(f"F1={np.mean(f1s):.4f}±{np.std(f1s):.4f} Recall={np.mean(recalls):.4f}±{np.std(recalls):.4f} "
      f"HN_FP={np.mean(hn_fps):.4f}±{np.std(hn_fps):.4f} Acc={np.mean(accs):.4f}±{np.std(accs):.4f}")
