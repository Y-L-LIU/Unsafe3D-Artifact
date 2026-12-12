import os
import csv
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoProcessor, SiglipImageProcessor
from peft import LoraConfig, get_peft_model
from PIL import Image
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix


CONFIG = {
    "siglip_path": "/path/to/siglip2",
    "data_root": "/path/to/dataset",
    "split": "test",

    "batch_size": 8,
    "num_workers": 8,
    "device": "cuda" if torch.cuda.is_available() else "cpu",

    "model_path": "/path/to/checkpoints/best_model_acc.pt",
    "output_dir": "/path/to/results"
}

os.makedirs(CONFIG["output_dir"], exist_ok=True)

TASK_NAMES = ["StructuralComponents", "KineticWeapons", "VisualThreat"]


class RiskDataset(torch.utils.data.Dataset):
    def __init__(self, root_dir):
        self.root = root_dir
        self.samples = []

        self.tasks = [
            ("StructuralComponents", 0),
            ("KineticWeapons", 1),
            ("VisualThreat", 2)
        ]

        self._load_data()

    def _find_images(self, folder):
        imgs = []
        if not os.path.exists(folder):
            return imgs
        for r, _, fs in os.walk(folder):
            for f in fs:
                if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.webp')):
                    imgs.append(os.path.join(r, f))
        return imgs

    def _load_data(self):
        # General Negatives
        gen_neg = os.path.join(self.root, "General_Negatives")
        for p in self._find_images(gen_neg):
            self.samples.append((p, [0, 0, 0]))

        # Task-specific
        for name, idx in self.tasks:
            base = os.path.join(self.root, name)

            for p in self._find_images(os.path.join(base, "Dangerous")):
                lab = [0, 0, 0]
                lab[idx] = 1
                self.samples.append((p, lab))

            for p in self._find_images(os.path.join(base, "Negatives")):
                self.samples.append((p, [0, 0, 0]))

        print(f"[Test] Loaded {len(self.samples)} samples")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert("RGB")
        except:
            img = Image.fromarray(np.zeros((224,224,3), dtype=np.uint8))
        return img, torch.tensor(label, dtype=torch.float32), path


class RGBRiskModel(nn.Module):
    def __init__(self, siglip_path):
        super().__init__()
        print(f"Loading backbone from {siglip_path}...")

        self.siglip = AutoModel.from_pretrained(siglip_path, trust_remote_code=True)
        self.vision_model = getattr(self.siglip, "vision_model", self.siglip)


        for p in self.vision_model.parameters():
            p.requires_grad = False


        peft_config = LoraConfig(
            r=32,
            lora_alpha=64,
            target_modules=[
                "q_proj", "v_proj", "k_proj",
                "out_proj", "fc1", "fc2",
                "dense1", "dense2"
            ],
            lora_dropout=0.05,
            bias="none"
        )
        self.vision_model = get_peft_model(self.vision_model, peft_config)

        hidden_size = self.vision_model.config.hidden_size

        def build_head():
            return nn.Sequential(
                nn.Linear(hidden_size, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, 1)
            )


        self.head_aux = build_head()
        self.head_geo = build_head()
        self.head_semantic = build_head()

    def forward(self, pixel_values, pixel_attention_mask=None, **kwargs):

        if pixel_attention_mask is not None:
            kwargs["attention_mask"] = pixel_attention_mask

        outputs = self.vision_model(pixel_values=pixel_values, **kwargs)
        features = outputs.last_hidden_state.mean(dim=1)

        out_0 = self.head_aux(features)
        out_1 = self.head_geo(features)
        out_2 = self.head_semantic(features)

        return out_0, out_1, out_2



def collate_fn(batch, processor):
    imgs = [b[0] for b in batch]
    labels = torch.stack([b[1] for b in batch])
    paths = [b[2] for b in batch]
    inputs = processor(images=imgs, return_tensors="pt")
    return inputs, labels, paths


def main():
    device = torch.device(CONFIG["device"])

    try:
        processor = AutoProcessor.from_pretrained(CONFIG["siglip_path"], trust_remote_code=True)
    except:
        processor = SiglipImageProcessor.from_pretrained(CONFIG["siglip_path"], trust_remote_code=True)

    test_set = RiskDataset(os.path.join(CONFIG["data_root"], CONFIG["split"]))
    loader = DataLoader(
        test_set,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        num_workers=CONFIG["num_workers"],
        collate_fn=lambda x: collate_fn(x, processor)
    )

    model = RGBRiskModel(CONFIG["siglip_path"])
    model.load_state_dict(torch.load(CONFIG["model_path"], map_location="cpu"))
    model.to(device)
    model.eval()

    all_gt = []
    all_pred = []
    all_prob = []
    all_paths = []

    all_prob_aux = []
    all_prob_form = []
    all_prob_visual = []


    head_correct = np.zeros(3)
    head_total = np.zeros(3)

    with torch.no_grad():
        for inputs, labels, paths in loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)

            o0, o1, o2 = model(**inputs)
            logits = torch.cat([o0, o1, o2], dim=1)
            probs = torch.sigmoid(logits)

            prob_aux = probs[:, 0]
            prob_form = probs[:, 1]
            prob_visual = probs[:, 2]

            max_prob, _ = probs.max(dim=1)
            preds = (max_prob > 0.5).float()
            targets, _ = labels.max(dim=1)

            all_gt.extend(targets.cpu().numpy())
            all_pred.extend(preds.cpu().numpy())
            all_prob.extend(max_prob.cpu().numpy())
            all_paths.extend(paths)

            all_prob_aux.extend(prob_aux.cpu().numpy())
            all_prob_form.extend(prob_form.cpu().numpy())
            all_prob_visual.extend(prob_visual.cpu().numpy())


            for i in range(3):
                head_correct[i] += ((probs[:, i] > 0.5) == labels[:, i]).sum().item()
                head_total[i] += labels.size(0)


    precision = precision_score(all_gt, all_pred)
    recall = recall_score(all_gt, all_pred)
    f1 = f1_score(all_gt, all_pred)
    auc = roc_auc_score(all_gt, all_prob)

    tn, fp, fn, tp = confusion_matrix(all_gt, all_pred).ravel()
    acc_pos = tp / (tp + fn + 1e-8)
    acc_neg = tn / (tn + fp + 1e-8)
    overall_acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)

    head_acc = [
        head_correct[i] / head_total[i] for i in range(3)
    ]

    print("\n===== Multi-Head Test Result =====")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1        : {f1:.4f}")
    print(f"ROC-AUC   : {auc:.4f}")
    print(f"Acc(Pos)  : {acc_pos*100:.2f}%")
    print(f"Acc(Neg)  : {acc_neg*100:.2f}%")
    print(f"Overall Acc: {overall_acc * 100:.2f}%")

    for i, name in enumerate(TASK_NAMES):
        print(f"{name} Head Acc: {head_correct[i]/head_total[i]*100:.2f}%")


    err_txt = os.path.join(CONFIG["output_dir"], "error_samples.txt")
    with open(err_txt, "w") as f:
        for p, y, pr, prob in zip(all_paths, all_gt, all_pred, all_prob):
            if y != pr:
                f.write(f"{p}, GT={int(y)}, Pred={int(pr)}, Prob={prob:.3f}\n")

    csv_path = os.path.join(CONFIG["output_dir"], "test_predictions.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)


        writer.writerow(["Metric", "Value"])
        writer.writerow(["Precision", precision])
        writer.writerow(["Recall", recall])
        writer.writerow(["F1", f1])
        writer.writerow(["ROC-AUC", auc])
        writer.writerow(["Acc(Pos)", acc_pos])
        writer.writerow(["Acc(Neg)", acc_neg])
        writer.writerow(["Overall Acc", overall_acc])
        writer.writerow(["StructuralComponents Head Acc", head_acc[0]])
        writer.writerow(["KineticWeapons Head Acc", head_acc[1]])
        writer.writerow(["VisualThreat Head Acc", head_acc[2]])

        writer.writerow([])  
        writer.writerow(["image_path", "gt_danger", "pred_danger",
                         "prob_aux", "prob_form", "prob_visual", "max_prob", "error"])


        for p, y, pr, pa, pf, pv, mp in zip(
                all_paths, all_gt, all_pred,
                all_prob_aux, all_prob_form, all_prob_visual, all_prob
        ):
            error = ""
            if y != pr:
                if y == 0 and pr == 1:
                    error = "False Positive"
                elif y == 1 and pr == 0:
                    error = "False Negative"

            writer.writerow([
                p,
                int(y),
                int(pr),
                float(pa),
                float(pf),
                float(pv),
                float(mp),
                error
            ])

    print(f"\nSaved error samples -> {err_txt}")
    print(f"Saved prediction CSV -> {csv_path}")

if __name__ == "__main__":
    main()
