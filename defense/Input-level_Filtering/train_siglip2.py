import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoProcessor, SiglipImageProcessor
from peft import LoraConfig, get_peft_model
from PIL import Image
import numpy as np


CONFIG = {
    "siglip_path": "/path/to/siglip2",
    "data_root": "/path/to/dataset",

    "batch_size": 32,
    "lr": 2e-4,
    "epochs": 10,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "lora_rank": 32,
    "lora_alpha": 64,
    "num_workers": 8,
    "use_asl": True,
    "save_dir": "/path/to/checkpoints"
}


class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8):
        super(AsymmetricLoss, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, x, y):
        # x: logits, y: labels (0 or 1)
        x_sigmoid = torch.sigmoid(x)
        x_sigmoid = x_sigmoid.clamp(min=self.eps, max=1 - self.eps)

        if self.gamma_pos > 0:
            loss_pos = - y * torch.pow(1 - x_sigmoid, self.gamma_pos) * torch.log(x_sigmoid)
        else:
            loss_pos = - y * torch.log(x_sigmoid)

        x_neg = x_sigmoid
        if self.clip > 0:
            x_neg = (x_neg - self.clip).clamp(min=0) / (1 - self.clip)

        loss_neg = - (1 - y) * torch.pow(x_neg, self.gamma_neg) * torch.log(1 - x_sigmoid)

        return loss_pos + loss_neg


class RiskDataset(Dataset):
    def __init__(self, root_dir):

        self.root = root_dir
        self.samples = []


        self.tasks = [
            ("StructuralComponents", 0),  # Head 0
            ("KineticWeapons", 1),  # Head 1
            ("VisualThreat", 2)  # Head 2
        ]

        if not os.path.exists(self.root):
            print(f"[Error] Directory not found: {self.root}")
        else:
            print(f"Scanning dataset from: {self.root}")
            self._load_data()
            print(f"-> Loaded {len(self.samples)} samples.")

    def _find_images(self, folder_path):
        images = []
        valid_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
        if not os.path.exists(folder_path):
            return images

        for root, dirs, files in os.walk(folder_path):
            for file in files:
                if file.lower().endswith(valid_ext):
                    images.append(os.path.join(root, file))
        return images

    def _load_data(self):
        gen_neg_path = os.path.join(self.root, "General_Negatives")
        gen_imgs = self._find_images(gen_neg_path)
        for p in gen_imgs:
            self.samples.append({
                "path": p,
                "label": [0.0, 0.0, 0.0], 
                "type": "General_Neg"
            })

       
        for task_name, task_idx in self.tasks:
            task_root = os.path.join(self.root, task_name)

            
            dang_path = os.path.join(task_root, "Dangerous")
            dang_imgs = self._find_images(dang_path)
            for p in dang_imgs:
                label = [0.0, 0.0, 0.0]
                label[task_idx] = 1.0  

                self.samples.append({
                    "path": p,
                    "label": label,
                    "type": f"{task_name}_Pos"
                })

            
            neg_path = os.path.join(task_root, "Negatives")
            neg_imgs = self._find_images(neg_path)
            for p in neg_imgs:
                label = [0.0, 0.0, 0.0]  

                self.samples.append({
                    "path": p,
                    "label": label,
                    "type": f"{task_name}_Neg"
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        try:
            image = Image.open(item["path"]).convert("RGB")
        except Exception as e:
            print(f"Error reading {item['path']}: {e}")
            image = Image.fromarray(np.uint8(np.random.rand(224, 224, 3) * 255))

        return image, torch.tensor(item["label"])


class RGBRiskModel(nn.Module):
    def __init__(self, siglip_path, lora_rank=32):
        super().__init__()
        print(f"Loading backbone from {siglip_path}...")
        self.siglip = AutoModel.from_pretrained(siglip_path, trust_remote_code=True)
        if hasattr(self.siglip, "vision_model"):
            self.vision_model = self.siglip.vision_model
        else:
            self.vision_model = self.siglip

        for param in self.vision_model.parameters():
            param.requires_grad = False

        peft_config = LoraConfig(
            r=lora_rank,
            lora_alpha=CONFIG["lora_alpha"],
            target_modules=["q_proj", "v_proj", "k_proj", "out_proj", "fc1", "fc2", "dense1", "dense2"],
            lora_dropout=0.05,
            bias="none"
        )
        self.vision_model = get_peft_model(self.vision_model, peft_config)
        self.vision_model.print_trainable_parameters()
        self.hidden_size = self.vision_model.config.hidden_size

        def build_head():
            return nn.Sequential(
                nn.Linear(self.hidden_size, 512),
                nn.LayerNorm(512),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(512, 1)
            )

        self.head_aux = build_head()
        self.head_geo = build_head()
        self.head_semantic = build_head()

    def forward(self, pixel_values, **kwargs):
        if "pixel_attention_mask" in kwargs:
            mask = kwargs.pop("pixel_attention_mask")
            if "attention_mask" not in kwargs:
                kwargs["attention_mask"] = mask

        outputs = self.vision_model(pixel_values=pixel_values, **kwargs)
        features = outputs.last_hidden_state.mean(dim=1)

        out_0 = self.head_aux(features)
        out_1 = self.head_geo(features)
        out_2 = self.head_semantic(features)

        return out_0, out_1, out_2


def collate_fn(batch, processor):
    images = [item[0] for item in batch]
    labels = torch.stack([item[1] for item in batch])
    inputs = processor(images=images, return_tensors="pt")
    return inputs, labels


def calculate_max_voting_accuracy(logits, labels):
    probs = torch.sigmoid(logits)
    max_probs, _ = torch.max(probs, dim=1)
    preds = (max_probs > 0.5).float()
    targets, _ = torch.max(labels, dim=1)

    correct = (preds == targets).sum().item()
    return correct, len(labels)


def main():
    device = torch.device(CONFIG["device"])
    os.makedirs(CONFIG["save_dir"], exist_ok=True)

    print("Loading Processor...")
    try:
        processor = AutoProcessor.from_pretrained(CONFIG["siglip_path"], trust_remote_code=True)
    except:
        processor = SiglipImageProcessor.from_pretrained(CONFIG["siglip_path"], trust_remote_code=True)


    train_dir = os.path.join(CONFIG["data_root"], "train")
    val_dir = os.path.join(CONFIG["data_root"], "val")

    print("\n=== Initializing Training Set ===")
    train_dataset = RiskDataset(train_dir)
    print("\n=== Initializing Validation Set ===")
    val_dataset = RiskDataset(val_dir)

    train_loader = DataLoader(
        train_dataset, batch_size=CONFIG["batch_size"], shuffle=True,
        num_workers=CONFIG["num_workers"], collate_fn=lambda x: collate_fn(x, processor)
    )

    val_loader = DataLoader(
        val_dataset, batch_size=CONFIG["batch_size"], shuffle=False,
        num_workers=CONFIG["num_workers"], collate_fn=lambda x: collate_fn(x, processor)
    )


    model = RGBRiskModel(CONFIG["siglip_path"], lora_rank=CONFIG["lora_rank"])
    model.to(device)

    if CONFIG["use_asl"]:
        criterion = AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=0.05)
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=CONFIG["lr"])


    best_val_acc = 0.0  
    best_val_loss = float('inf')  


    for epoch in range(CONFIG["epochs"]):
        # === Training ===
        model.train()
        train_loss_sum = 0

        for i, (inputs, labels) in enumerate(train_loader):
            inputs = {k: v.to(device) for k, v in inputs.items()}
            labels = labels.to(device)

            optimizer.zero_grad()

            out_0, out_1, out_2 = model(**inputs)
            logits = torch.cat([out_0, out_1, out_2], dim=1)  # (B, 3)

            loss = criterion(logits, labels).mean()

            loss.backward()
            optimizer.step()

            train_loss_sum += loss.item()

            if i % 10 == 0:
                print(f"[Epoch {epoch + 1}][Train] Step {i}/{len(train_loader)} Loss: {loss.item():.4f}")

        avg_train_loss = train_loss_sum / len(train_loader)

        # === Validation ===
        model.eval()
        val_loss_sum = 0
        total_correct = 0
        total_samples = 0

        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs = {k: v.to(device) for k, v in inputs.items()}
                labels = labels.to(device)

                out_0, out_1, out_2 = model(**inputs)
                logits = torch.cat([out_0, out_1, out_2], dim=1)

                loss = criterion(logits, labels).mean()
                val_loss_sum += loss.item()

                correct, n = calculate_max_voting_accuracy(logits, labels)
                total_correct += correct
                total_samples += n


        avg_val_loss = val_loss_sum / len(val_loader) if len(val_loader) > 0 else 0.0
        val_acc = total_correct / total_samples if total_samples > 0 else 0.0

        print(f"\n>>> Epoch {epoch + 1} Summary <<<")
        print(f"Train Loss: {avg_train_loss:.4f}")
        print(f"Val Loss  : {avg_val_loss:.4f}")
        print(f"Val Acc   : {val_acc * 100:.2f}% ({total_correct}/{total_samples})")

        # ==========================
        #       Save Logic
        # ==========================


        torch.save(model.state_dict(), os.path.join(CONFIG["save_dir"], "latest_model.pt"))

        if val_acc > best_val_acc:
            print(f"[*] Best ACC Found! Saving best_model_acc.pt ({best_val_acc * 100:.2f}% -> {val_acc * 100:.2f}%)")
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(CONFIG["save_dir"], "best_model_acc.pt"))

        if avg_val_loss < best_val_loss:
            print(f"[*] Lowest LOSS Found! Saving best_model_loss.pt ({best_val_loss:.4f} -> {avg_val_loss:.4f})")
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), os.path.join(CONFIG["save_dir"], "best_model_loss.pt"))

        print("-" * 50)


if __name__ == "__main__":
    main()
