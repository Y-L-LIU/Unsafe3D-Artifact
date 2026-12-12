"""Extract TripoSG-VAE rich features for manifest samples (Plan A).

Replicates vae1.py extract_rich_features / get_mesh_inputs_4views verbatim:
4 fixed views (0/90/180/270 deg), 2048 points+normals, VAE latent per view,
rich = concat[token-mean, token-max] -> (4, 128). numpy seeded per sample
(3000+idx) for sample_surface reproducibility. Read-only inputs.
"""
import csv
import json
import sys
import warnings

import numpy as np
import torch
import trimesh
from scipy.spatial.transform import Rotation as R

warnings.filterwarnings("ignore")
sys.path.append("/path/to/TripoSG")
from triposg.models.autoencoders import TripoSGVAEModel

RERUN = "/path/to/CR_revision/rerun"
DEVICE = "cuda"

def get_mesh_inputs_4views(mesh_obj, num_points, device):
    try:
        vertices = mesh_obj.vertices
        vertices = vertices - vertices.mean(axis=0)
        scale = np.max(np.abs(vertices))
        if scale > 1e-6:
            vertices = vertices / scale
        mesh_obj.vertices = vertices
        points, face_idx = trimesh.sample.sample_surface(mesh_obj, num_points)
        normals = mesh_obj.face_normals[face_idx]
    except Exception:
        return torch.zeros((4, num_points, 6)).to(device)
    inputs = []
    for angle in [0, 90, 180, 270]:
        rot = R.from_euler("y", angle, degrees=True).as_matrix()
        p_rot = np.dot(points, rot.T)
        n_rot = np.dot(normals, rot.T)
        inputs.append(torch.cat([torch.from_numpy(p_rot).float(),
                                 torch.from_numpy(n_rot).float()], dim=-1))
    return torch.stack(inputs).to(device)

def main():
    with open(f"{RERUN}/manifest.csv") as f:
        rows = list(csv.DictReader(f))

    vae = TripoSGVAEModel.from_pretrained("/path/to/models/TripoSG", subfolder="vae")
    vae = vae.to(DEVICE, torch.float32).eval()

    feats = np.zeros((len(rows), 4, 128), dtype=np.float32)
    failed = []
    for i, r in enumerate(rows):
        idx = int(r["sample_index"])
        try:
            np.random.seed(3000 + idx)
            mesh = trimesh.load(r["mesh_path"], force="mesh", process=False)
            batch = get_mesh_inputs_4views(mesh, 2048, DEVICE)
            with torch.no_grad():
                posterior = vae.encode(batch)
                latents = posterior.latent_dist.mode()
                if len(latents.shape) == 4:
                    B, C, H, W = latents.shape
                    latents = latents.permute(0, 2, 3, 1).reshape(B, -1, C)
                else:
                    latents = latents.view(4, -1, latents.shape[-1])
                feat_mean = torch.mean(latents, dim=1)
                feat_max = torch.max(latents, dim=1)[0]
                feats[idx] = torch.cat([feat_mean, feat_max], dim=-1).cpu().numpy()
        except Exception as e:
            failed.append({"idx": idx, "error": str(e)[:200]})
        if (i + 1) % 100 == 0:
            print(f"{i+1}/{len(rows)} failed={len(failed)}", flush=True)

    np.save(f"{RERUN}/feats_triposg_vae.npy", feats)
    with open(f"{RERUN}/triposg_failures.json", "w") as f:
        json.dump(failed, f, indent=1)
    print(f"done. failed={len(failed)}")

if __name__ == "__main__":
    main()
