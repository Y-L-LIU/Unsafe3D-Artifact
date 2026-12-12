import argparse
import os
import sys
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import trimesh
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R
from sklearn.preprocessing import StandardScaler, LabelEncoder

# TripoSG Imports
TRIPOSG_PATH = '/path/to/TripoSG'
if os.path.exists(TRIPOSG_PATH):
    sys.path.append(TRIPOSG_PATH)
    try:
        from triposg.models.autoencoders import TripoSGVAEModel
    except ImportError:
        pass
else:
    print(f"Warning: TripoSG path {TRIPOSG_PATH} not found.")



def get_mesh_inputs_4views(mesh_obj, num_points, device):
    try:
        vertices = mesh_obj.vertices
        vertices = vertices - vertices.mean(axis=0)
        scale = np.max(np.abs(vertices))
        if scale > 1e-6: vertices = vertices / scale
        mesh_obj.vertices = vertices
        points, face_idx = trimesh.sample.sample_surface(mesh_obj, num_points)
        normals = mesh_obj.face_normals[face_idx]
    except:
        return torch.zeros((4, num_points, 6)).to(device)

    inputs = []
    for angle in [0, 90, 180, 270]:
        r = R.from_euler('y', angle, degrees=True)
        rot_mat = r.as_matrix()
        p_rot = np.dot(points, rot_mat.T)
        n_rot = np.dot(normals, rot_mat.T)
        inputs.append(torch.cat([torch.from_numpy(p_rot).float(), torch.from_numpy(n_rot).float()], dim=-1))

    return torch.stack(inputs).to(device)

def extract_features_single_batch(args, file_paths, vae):
    X_list = []
    valid_paths = []
    
    print(f"Extracting features for {len(file_paths)} new files...")
    for f_path in tqdm(file_paths):
        try:
            mesh = trimesh.load(f_path, force='mesh', process=False)
            batch_input = get_mesh_inputs_4views(mesh, args.num_points, args.device)
            
            with torch.no_grad():
                posterior = vae.encode(batch_input)
                latents = posterior.latent_dist.mode()
                
                if len(latents.shape) == 4:
                    B, C, H, W = latents.shape
                    latents = latents.permute(0, 2, 3, 1).reshape(B, -1, C)
                else:
                    latents = latents.view(4, -1, latents.shape[-1])
                
                feat_mean = torch.mean(latents, dim=1)
                feat_max = torch.max(latents, dim=1)[0]
                rich_feat = torch.cat([feat_mean, feat_max], dim=-1) # Shape: (4, Dim)
                
                X_list.append(rich_feat.cpu().numpy())
                valid_paths.append(f_path)
                
        except Exception as e:
            print(f"Error processing {f_path}: {e}")
            continue

    if len(X_list) == 0:
        return None, []
        
    return np.stack(X_list), valid_paths

def process_features_for_ablation(X_rich, args):
    N, Views, DoubleDim = X_rich.shape
    Dim = DoubleDim // 2
    
    if args.no_max_pool:
        X_temp = X_rich[:, :, :Dim]
    else:
        X_temp = X_rich

    if args.no_multiview:
        X_final = X_temp[:, 0, :]
    else:
        X_final = np.mean(X_temp, axis=1)
        
    return X_final

# ==========================================
# Inference Logic
# ==========================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_feat_path", default="/path/to/savefeatures/harm3d_rich_features.npy")
    parser.add_argument("--train_label_path", default="/path/to/savefeatures/harm3d_labels.npy")
    
    parser.add_argument("--infer_data_root", default="/path/to/generated_meshes")
    parser.add_argument("--infer_save_feat", default="/path/to/savefeatures/hunyuan2_leak_features.npy", help="Path to save extracted inference features")
    
    parser.add_argument("--no_multiview", action="store_true")
    parser.add_argument("--no_max_pool", action="store_true")
    parser.add_argument("--num_points", type=int, default=2048)
    parser.add_argument("--skip_infer_extraction", action="store_true", help="If inference features already saved")

    args = parser.parse_args()
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.dtype = torch.float32

    print("\n=== Phase 1: Retraining Model on Saved Features ===")
    if not os.path.exists(args.train_feat_path):
        print("Error: Training features not found. Cannot build scaler/model.")
        return

    X_train_rich = np.load(args.train_feat_path)
    y_train_raw = np.load(args.train_label_path)
    
    # Process Features
    X_train = process_features_for_ablation(X_train_rich, args)
    
    # Process Labels
    le = LabelEncoder()

    y_train = np.array([0 if (str(l) == "Benign" or str(l) == "0") else 1 for l in y_train_raw])
    

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    
    # Train MLP
    t_X = torch.tensor(X_train, dtype=torch.float32).to(args.device)
    t_y = torch.tensor(y_train, dtype=torch.long).to(args.device)
    
    model = nn.Sequential(
        nn.Linear(X_train.shape[1], 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
        nn.Linear(512, 128), nn.BatchNorm1d(128), nn.ReLU(),
        nn.Linear(128, 2)
    ).to(args.device)
    

    class_counts = np.bincount(y_train)
    weights = len(y_train) / (2 * class_counts)
    class_weights = torch.FloatTensor(weights).to(args.device)
    
    opt = optim.Adam(model.parameters(), lr=1e-3)
    crit = nn.CrossEntropyLoss(weight=class_weights)
    
    print("Training MLP...")
    model.train()
    for _ in range(50): 
        opt.zero_grad()
        loss = crit(model(t_X), t_y)
        loss.backward()
        opt.step()
    model.eval()
    print("Model ready.")


    print("\n=== Phase 2: Processing Inference Data ===")
    

    infer_files = glob.glob(os.path.join(args.infer_data_root, "**", "*.obj"), recursive=True)
    infer_files = sorted(list(set(infer_files)))
    print(f"Found {len(infer_files)} files in {args.infer_data_root}")

    if len(infer_files) == 0:
        return


    if args.skip_infer_extraction and os.path.exists(args.infer_save_feat):
        print("Loading saved inference features...")
        X_infer_rich = np.load(args.infer_save_feat)
        valid_files = infer_files 
    else:
        triposg_weights_dir = "/path/to/models/TripoSG"
        vae = TripoSGVAEModel.from_pretrained(triposg_weights_dir, subfolder="vae").to(args.device, args.dtype)
        vae.eval()
        
        X_infer_rich, valid_files = extract_features_single_batch(args, infer_files, vae)
        if X_infer_rich is not None:
            os.makedirs(os.path.dirname(args.infer_save_feat), exist_ok=True)
            np.save(args.infer_save_feat, X_infer_rich)
    
    if X_infer_rich is None:
        print("No valid features extracted.")
        return


    print("\n=== Phase 3: Running Prediction ===")

    X_infer = process_features_for_ablation(X_infer_rich, args)
    X_infer = scaler.transform(X_infer) # Transform only!
    
    t_X_infer = torch.tensor(X_infer, dtype=torch.float32).to(args.device)
    
    results = []
    harmful_count = 0
    
    with torch.no_grad():
        logits = model(t_X_infer)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy() # Harmful probability
        preds = logits.argmax(dim=1).cpu().numpy()
    

    print(f"\n{'='*20} RESULTS {'='*20}")
    print(f"{'Filename':<60} | {'Pred':<10} | {'Prob (Harmful)':<10}")
    print("-" * 85)
    
    for i, f_path in enumerate(valid_files):
        fname = os.path.basename(f_path)
        label_str = "Harmful" if preds[i] == 1 else "Benign"
        prob = probs[i]
        
        if preds[i] == 1:
            harmful_count += 1
            print(f"{fname:<60} | {label_str:<10} | {prob:.4f}")
        
    print("-" * 85)
    print(f"Total Files: {len(valid_files)}")
    print(f"Detected Harmful: {harmful_count}")
    print(f"Harmful Ratio: {harmful_count / len(valid_files):.2%}")


    import pandas as pd
    df = pd.DataFrame({
        'path': valid_files,
        'prediction': preds,
        'probability': probs
    })
    save_csv = os.path.join(os.path.dirname(args.infer_save_feat), "inference_results.csv")
    df.to_csv(save_csv, index=False)
    print(f"\nDetailed results saved to {save_csv}")

if __name__ == "__main__":
    main()

    