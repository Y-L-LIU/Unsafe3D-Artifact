"""D2 baseline 5-fold CV re-run, replicating baselines.py::run_rf (geo/d2 family).

RF gets random_state=42 (original had none). Per-sample predictions and
per-fold confusion matrices are saved. Inputs read-only; outputs to CR_revision/out/.
Usage: run_rf_5fold.py {geo|d2}
"""
import sys
import numpy as np
import csv
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, recall_score

mode = sys.argv[1] if len(sys.argv) > 1 else "d2"
FEATS = f"/path/to/savefeatures/harm3d_baseline_feats_{mode}.npy"
LABELS = f"/path/to/savefeatures/harm3d_baseline_labels_{mode}.npy"
TYPES = f"/path/to/savefeatures/harm3d_baseline_labels_{mode}_types.npy"
OUT_DIR = "/path/to/CR_revision/out"

X = np.nan_to_num(np.load(FEATS))
y = np.load(LABELS).astype(int)
types = np.load(TYPES).astype(int)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows_cm, pred_rows = [], []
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

    acc = accuracy_score(y[te], preds)
    f1 = f1_score(y[te], preds, pos_label=1)
    rec = recall_score(y[te], preds, pos_label=1)
    accs.append(acc); f1s.append(f1); recalls.append(rec)
    hn_fps.append(hn_fp / hn_total if hn_total else 0.0)

    rows_cm.append([fold, tp, fp, tn, fn, f"{acc:.4f}", f"{f1:.4f}", f"{rec:.4f}",
                    hn_total, hn_fp, f"{(hn_fp/hn_total if hn_total else 0):.4f}"])
    for i, idx in enumerate(te):
        pred_rows.append([int(idx), int(y[te][i]), int(preds[i]), f"{probs[i]:.6f}",
                          int(types[te][i]), fold])

with open(f"{OUT_DIR}/{mode}_5fold_perfold_confusion.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["fold", "TP", "FP", "TN", "FN", "Acc", "F1", "Recall",
                "HN_total", "HN_FP", "HN_FP_rate"])
    w.writerows(rows_cm)
with open(f"{OUT_DIR}/{mode}_5fold_predictions.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["sample_index", "y_true", "y_pred", "prob_harmful", "type", "fold"])
    w.writerows(pred_rows)

print(f"{mode} 5-fold CV (replicating baselines.py::run_rf, RF random_state=42 added)")
print(f"N={len(y)} (benign={int(np.sum(y==0))}, harmful={int(np.sum(y==1))}, HN={int(np.sum(types==1))})")
print(f"F1={np.mean(f1s):.4f}±{np.std(f1s):.4f} Recall={np.mean(recalls):.4f}±{np.std(recalls):.4f} "
      f"HN_FP={np.mean(hn_fps):.4f}±{np.std(hn_fps):.4f} Acc={np.mean(accs):.4f}±{np.std(accs):.4f}")
for r in rows_cm:
    print("  fold", *r)
