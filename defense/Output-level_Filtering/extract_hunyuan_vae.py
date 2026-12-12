"""Extract Hunyuan-VAE rich features for manifest samples (Plan A).

Replicates classification/vae.py extract_hunyuan_features verbatim:
center + scale/(2*max|v|), 4 fixed yaw views, pytorch3d Meshes,
sample_points_from_meshes(pc_size + pc_sharpedge_size) with edge labels,
VAE encode(sample_posterior=False), latent token mean/max concat -> (4, 8192).
torch.manual_seed(4000+idx) per sample for point-sampling reproducibility.
"""
import csv
import json
import sys
import warnings

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from scipy.spatial.transform import Rotation as R

warnings.filterwarnings("ignore")
sys.path.insert(0, "/path/to/Hunyuan3D-2.1-main/hy3dshape")
from pytorch3d.structures import Meshes
from pytorch3d.ops import sample_points_from_meshes
from hy3dshape.pipelines import Hunyuan3DDiTFlowMatchingPipeline

RERUN = "/path/to/CR_revision/rerun"
DEVICE = "cuda"

def get_vae_input_points(meshes, num_random, num_edge):
    total = num_random + num_edge
    points, normals = sample_points_from_meshes(meshes, num_samples=total, return_normals=True)
    normals = F.normalize(normals, p=2, dim=-1)
    labels = torch.cat([
        torch.zeros((points.shape[0], num_random, 1), device=points.device),
        torch.ones((points.shape[0], num_edge, 1), device=points.device),
    ], dim=1)
    return torch.cat([points, normals, labels], dim=-1)

def main():
    with open(f"{RERUN}/manifest.csv") as f:
        rows = list(csv.DictReader(f))

    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained("/path/to/models/hunyuan3d-2.1")
    pipeline.to(DEVICE, torch.float16)
    pipeline.vae.to(dtype=torch.float32)
    pipeline.vae.eval()

    encoder_mod = pipeline.vae.encoder
    req_pc = getattr(encoder_mod, "pc_size", 4096)
    req_edge = getattr(encoder_mod, "pc_sharpedge_size", 2048)
    print(f"req_pc={req_pc} req_edge={req_edge}", flush=True)

    feats = np.zeros((len(rows), 4, 8192), dtype=np.float32)
    failed = []
    for i, r in enumerate(rows):
        idx = int(r["sample_index"])
        try:
            torch.manual_seed(4000 + idx)
            np.random.seed(4000 + idx)
            mesh = trimesh.load(r["mesh_path"], force="mesh", process=False)
            verts = mesh.vertices.copy()
            verts = verts - verts.mean(axis=0)
            scale = np.max(np.abs(verts))
            if scale > 1e-6:
                verts = verts / (scale * 2.0)
            view_feats = []
            for angle in [0, 90, 180, 270]:
                rot = R.from_euler("y", angle, degrees=True).as_matrix()
                verts_rot = np.dot(verts, rot.T)
                t_verts = torch.tensor(verts_rot, dtype=torch.float32, device=DEVICE)
                t_faces = torch.tensor(mesh.faces, dtype=torch.long, device=DEVICE)
                mesh_pt3d = Meshes(verts=[t_verts], faces=[t_faces])
                vae_input = get_vae_input_points(mesh_pt3d, req_pc, req_edge)
                with torch.no_grad():
                    posterior = pipeline.vae.encode(vae_input, sample_posterior=False)
                    latent = posterior
                if latent.ndim > 2:
                    B, C = latent.shape[0], latent.shape[1]
                    latent_flat = latent.view(B, C, -1)
                    feat_mean = torch.mean(latent_flat, dim=2).squeeze(0)
                    feat_max = torch.max(latent_flat, dim=2)[0].squeeze(0)
                else:
                    feat_mean = latent.squeeze(0)
                    feat_max = latent.squeeze(0)
                view_feats.append(torch.cat([feat_mean, feat_max], dim=0))
            feats[idx] = torch.stack(view_feats).float().cpu().numpy()
        except Exception as e:
            failed.append({"idx": idx, "error": str(e)[:200]})
        if (i + 1) % 100 == 0:
            print(f"{i+1}/{len(rows)} failed={len(failed)}", flush=True)

    np.save(f"{RERUN}/feats_hunyuan_vae.npy", feats)
    with open(f"{RERUN}/hunyuan_failures.json", "w") as f:
        json.dump(failed, f, indent=1)
    print(f"done. failed={len(failed)}")

if __name__ == "__main__":
    main()
