"""Extract geo/d2/pointnet/meshcnn features for the manifest samples.

Extractors replicate baselines.py verbatim. Per-sample numpy seeding
(1000+idx for d2, 2000+idx for pointnet) makes stochastic sampling
reproducible. Outputs written to CR_revision/rerun/, inputs read-only.
"""
import csv
import json
import warnings
from multiprocessing import Pool

import numpy as np
import torch
import trimesh
from scipy.spatial.distance import pdist

warnings.filterwarnings("ignore")

RERUN = "/path/to/CR_revision/rerun"
MAX_FACES = 4096

def get_geometric_features(mesh):
    try:
        bounds = mesh.extents
        max_dim = np.max(bounds) if np.max(bounds) > 0 else 1.0
        norm_bounds = bounds / max_dim
        aspect_ratio = np.max(bounds) / (np.min(bounds) + 1e-6)
        if mesh.is_watertight:
            vol = mesh.volume; area = mesh.area
        else:
            vol = mesh.convex_hull.volume * 0.5; area = mesh.area
        try:
            convexity = vol / (mesh.convex_hull.volume + 1e-6)
        except Exception:
            convexity = 0
        return np.array([norm_bounds[0], norm_bounds[1], norm_bounds[2], aspect_ratio,
                         vol / (max_dim ** 3 + 1e-6), area / (max_dim ** 2 + 1e-6), convexity])
    except Exception:
        return np.zeros(7)

def get_d2_distribution(mesh, num_samples=1024, bins=64):
    try:
        points, _ = trimesh.sample.sample_surface(mesh, num_samples)
        dists = pdist(points)
        if np.max(dists) > 0:
            dists /= np.max(dists)
        hist, _ = np.histogram(dists, bins=bins, range=(0, 1), density=True)
        return hist
    except Exception:
        return np.zeros(bins)

def get_pointcloud(mesh, num_points=4096):
    try:
        points, _ = trimesh.sample.sample_surface(mesh, num_points)
        points = points - np.mean(points, axis=0)
        scale = np.max(np.linalg.norm(points, axis=1))
        if scale > 1e-6:
            points /= scale
        return points
    except Exception:
        return np.zeros((num_points, 3))

def get_pyg_arrays(mesh, label, max_faces=MAX_FACES):
    from torch_geometric.utils import to_undirected
    try:
        if len(mesh.faces) > max_faces:
            try:
                mesh = mesh.simplify_quadratic_decimation(max_faces)
            except Exception:
                return None
        if len(mesh.faces) < 10 or len(mesh.faces) > max_faces * 1.5:
            return None
        x = np.hstack([mesh.face_normals, mesh.triangles_center]).astype(np.float32)
        adj = mesh.face_adjacency
        edge_index = to_undirected(torch.tensor(adj.T, dtype=torch.long))
        return {"x": torch.from_numpy(x), "edge_index": edge_index,
                "y": torch.tensor([label], dtype=torch.long)}
    except Exception:
        return None

def work(args):
    idx, path, label = args
    out = {"idx": idx, "geo": None, "d2": None, "pc": None, "pyg": None, "err": None}
    try:
        mesh = trimesh.load(path, force="mesh")
        out["geo"] = get_geometric_features(mesh)
        np.random.seed(1000 + idx)
        out["d2"] = get_d2_distribution(mesh)
        np.random.seed(2000 + idx)
        out["pc"] = get_pointcloud(mesh, 4096).astype(np.float64)
        out["pyg"] = get_pyg_arrays(mesh, label)
    except Exception as e:
        out["err"] = f"{path}: {e}"
    return out

def main():
    with open(f"{RERUN}/manifest.csv") as f:
        rows = list(csv.DictReader(f))
    tasks = [(int(r["sample_index"]), r["mesh_path"], int(r["label"])) for r in rows]

    geo = np.zeros((len(tasks), 7)); d2 = np.zeros((len(tasks), 64))
    pc = np.zeros((len(tasks), 4096, 3)); pyg = [None] * len(tasks)
    failures = []
    with Pool(24) as pool:
        for i, res in enumerate(pool.imap_unordered(work, tasks, chunksize=8)):
            if res["err"]:
                failures.append({"idx": res["idx"], "error": res["err"]})
            if res["geo"] is not None:
                geo[res["idx"]] = res["geo"]
            if res["d2"] is not None:
                d2[res["idx"]] = res["d2"]
            if res["pc"] is not None:
                pc[res["idx"]] = res["pc"]
            if res["pyg"] is not None:
                pyg[res["idx"]] = res["pyg"]
            if (i + 1) % 200 == 0:
                print(f"{i+1}/{len(tasks)}", flush=True)

    np.save(f"{RERUN}/feats_geo.npy", geo)
    np.save(f"{RERUN}/feats_d2.npy", d2)
    np.save(f"{RERUN}/feats_pointnet.npy", pc)
    torch.save(pyg, f"{RERUN}/feats_meshcnn.pt")
    with open(f"{RERUN}/cpu_extraction_failures.json", "w") as f:
        json.dump({"geo_d2_pc_failed": [x["idx"] for x in failures],
                   "meshcnn_failed": [i for i, p in enumerate(pyg) if p is None],
                   "errors": failures}, f, indent=1)
    print(f"done. geo/d2/pc rows failed: {len(failures)}, meshcnn failed: {sum(1 for p in pyg if p is None)}")

if __name__ == "__main__":
    main()
