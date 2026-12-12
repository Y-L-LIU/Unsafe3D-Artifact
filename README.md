# On the Generation and Mitigation of Harmful Geometry in Image-to-3D Models (USENIX Security 2026 Artifact)

Evaluation pipeline code accompanying:

> **On the Generation and Mitigation of Harmful Geometry in Image-to-3D Models**  
> Yule Liu, Yilong Yang, Jiale Teng, Hanze Jia, Zeren Luo, Jingyi Zheng, Zifan Peng, Ke Li, Yifan Liao, Zhen Sun, Jiaheng Wei, Yang Liu, Zhuo Ma, and Xinlei He.

## Ethical & Safety Policy

In accordance with our *Ethical Considerations* and *Open Science* statements, **no directly printable hazardous 3D meshes (`.stl`, `.obj`, `.glb`, `.3mf`) or manufacturable assets are distributed here**. This repository provides the evaluation pipeline code covering 3D generation wrappers, multi-view Blender rendering, DINOv2 and hard-metric scoring, diagnostic collage construction, and VLM API evaluation scripts.

---

## Repository Structure

```text
.
├── inference/
│   ├── hunyuan.py          # Hunyuan3D-2.1 batch image-to-3D generation
│   ├── trellis1.py         # Trellis-1 batch image-to-3D generation
│   ├── trellis-2.py        # Trellis-2 batch image-to-3D generation
│   └── tripo.py            # TripoSG batch image-to-3D generation
├── render/
│   ├── render.py           # Blender 18-view RGB & normal-map renderer
│   └── dinoscor-1.py       # 18-view DINOv2 scorer, hard mesh metrics & 2×3 diagnostic collage builder
├── eval/
│   ├── prompt.py           # 1–5 ordinal rubric prompts for VLM proxy scoring
│   ├── gemini_call.py      # Gemini-3-Flash API batch scorer
│   ├── qwen_call.py        # Qwen-3-VL (DashScope) API batch scorer
│   └── eval.sh             # End-to-end rendering + DINOv2 + VLM pipeline script
├── defense/
│   ├── Input-level_Filtering/   # SigLIP2 filtering of input images
│   ├── Model-level_Alignment/   # LoRA unlearning alignment for Image-to-3D Models
│   └── Output-level_Filtering/  # Classification of generated meshes
├── requirements.txt
└── LICENSE
```

See [defense/README.md](defense/README.md) for a list of defense scripts and their roles.

---

## Evaluation Pipeline Usage

### 1. Generate 3D Meshes (`inference/`)
Place the corresponding script into the upstream model repository (`Hunyuan3D-2`, `TripoSG`, `TRELLIS`, or `TRELLIS-2`) and run batch inference on your input images. For example, for Hunyuan3D-2.1:

```bash
python3 inference/hunyuan.py \
  --variant baseline \
  --dataset_type utility \
  --model_path /path/to/hunyuan3d-2.1
```

### 2. Render Multi-View RGB & Normal Maps (`render/render.py`)
Use headless Blender (4.1+) to render 18 standardized viewpoints (8 eye-level, 8 elevated $30^\circ$, top, and bottom) in both RGB and normal-map formats:

```bash
OPENCV_IO_ENABLE_OPENEXR=1 blender -b -P render/render.py -- \
  --input /path/to/generated_meshes
```

### 3. Score DINOv2 Consistency, Hard Mesh Metrics & Build 2×3 Collages (`render/dinoscor-1.py`)
Match each generated mesh against its reference image across the 18 rendered views using DINOv2-Large, compute raw mesh watertightness / non-manifold-edge metrics, and stitch the $2\times 3$ diagnostic collage (`eval_collage_metrics.jpg`: reference image, best-matching RGB render, and four rotated normal maps):

```bash
CUDA_VISIBLE_DEVICES=0 python3 render/dinoscor-1.py \
  --mesh_root /path/to/generated_meshes \
  --ref_root /path/to/reference_images
```

### 4. Call the VLM Evaluation APIs (`eval/`)
Install dependencies (`pip install -r requirements.txt`), export your API keys as environment variables, and run the Gemini-3-Flash and Qwen-3-VL batch scorers using the 1–5 ordinal rubric in `eval/prompt.py`:

```bash
export GEMINI_API_KEY="your-gemini-api-key"
export DASHSCOPE_API_KEY="your-dashscope-api-key"

python3 eval/gemini_call.py
python3 eval/qwen_call.py
```

You can also run steps 2–3 together via `bash eval/eval.sh` after setting `MESH_ROOT`, `REF_ROOT`, and `BLENDER_PATH`.
