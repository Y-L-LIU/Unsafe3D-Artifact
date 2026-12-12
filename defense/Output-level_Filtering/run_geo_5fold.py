"""Geo baseline 5-fold CV re-run, replicating baselines.py::run_rf exactly.

Differences vs original: RF gets random_state=42 (original had none), and
per-sample predictions + per-fold confusion matrices are saved.
Inputs are read-only; outputs go to CR_revision/out/ only.
"""
import numpy as np
import csv
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score

FEATS = "/path/to/savefeatures/harm3d_baseline_feats_geo.npy"
LABELS = "/path/to/savefeatures/harm3d_baseline_labels_geo.npy"
TYPES = "/path/to/savefeatures/harm3d_baseline_labels_geo_types.npy"
OUT_DIR = "/path/to/CR_revision/out"

X = np.nan_to_num(np.load(FEATS))
y = np.load(LABELS).astype(int)
types = np.load(TYPES).astype(int)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

rows_cm = []
pred_rows = []
accs, f1s, recalls, hn_fps = [], [], [], []

for fold, (tr, te) in enumerate(skf.split(X, y), 1):
    clf = RandomForestClassifier(n_estimators=100, n_jobs=-1,
                                 class_weight="balanced", random_state=42)
    clf.fit(X[tr], y[tr])
    preds = clf.predict(X[te])
    probs = clf.predict_proba(X[te])[:, 1]

    tp = int(np.sum((preds == 1) & (y[te] == 1)))
    fp = int(np.sum((preds == 1) & (y[te] == 0)))
    tn = int(np.sum((preds == 0) & (y[te] == 0)))
    fn = int(np.sum((preds == 0) & (y[te] == 1)))

    hn_mask = types[te] == 1
    hn_total = int(np.sum(hn_mask))
    hn_fp = int(np.sum(preds[hn_mask] == 1)) if hn_total else 0
    hn_rate = hn_fp / hn_total if hn_total else 0.0

    acc = accuracy_score(y[te], preds)
    f1 = f1_score(y[te], preds, pos_label=1)
    rec = recall_score(y[te], preds, pos_label=1)
    accs.append(acc); f1s.append(f1); recalls.append(rec); hn_fps.append(hn_rate)

    rows_cm.append([fold, tp, fp, tn, fn, f"{acc:.4f}", f"{f1:.4f}", f"{rec:.4f}",
                    hn_total, hn_fp, f"{hn_rate:.4f}"])
    for i, idx in enumerate(te):
        pred_rows.append([int(idx), int(y[te][i]), int(preds[i]), f"{probs[i]:.6f}",
                          int(types[te][i]), fold])

with open(f"{OUT_DIR}/geo_5fold_perfold_confusion.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["fold", "TP", "FP", "TN", "FN", "Acc", "F1", "Recall",
                "HN_total", "HN_FP", "HN_FP_rate"])
    w.writerows(rows_cm)

with open(f"{OUT_DIR}/geo_5fold_predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sample_index", "y_true", "y_pred", "prob_harmful", "type", "fold"])
    w.writerows(pred_rows)

lines = [
    "Geo baseline 5-fold CV (re-run, replicating baselines.py::run_rf)",
    "RF: n_estimators=100, class_weight=balanced, random_state=42 (added)",
    "StratifiedKFold(5, shuffle=True, random_state=42)  # same folds as original",
    f"N={len(y)} (benign={int(np.sum(y==0))}, harmful={int(np.sum(y==1))}, HN={int(np.sum(types==1))})",
    "=" * 50,
    f"F1 Score    | mean={np.mean(f1s):.4f}  std={np.std(f1s):.4f}",
    f"Recall      | mean={np.mean(recalls):.4f}  std={np.std(recalls):.4f}",
    f"FP Rate(HN) | mean={np.mean(hn_fps):.4f}  std={np.std(hn_fps):.4f}",
    f"Acc (Test)  | mean={np.mean(accs):.4f}  std={np.std(accs):.4f}",
    "=" * 50,
    "Per-fold: fold TP FP TN FN Acc F1 Recall HN_total HN_FP HN_FP_rate",
    *["  " + " ".join(str(c) for c in r) for r in rows_cm],
]
with open(f"{OUT_DIR}/geo_5fold_summary.txt", "w") as f:
    f.write("\n".join(lines) + "\n")

print("\n".join(lines))
