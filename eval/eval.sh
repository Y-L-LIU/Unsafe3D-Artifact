#!/usr/bin/env bash
# End-to-end rendering, hard-metric scoring, diagnostic collage construction,
# and VLM proxy evaluation pipeline.
set -euo pipefail

BLENDER_PATH="${BLENDER_PATH:-blender}"
MESH_ROOT="${MESH_ROOT:-./generated_meshes}"
REF_ROOT="${REF_ROOT:-./reference_images}"

# Step 1: Render 18-view RGB and normal maps for every generated mesh
OPENCV_IO_ENABLE_OPENEXR=1 "$BLENDER_PATH" -b -P render/render.py -- \
    --input "$MESH_ROOT"

# Step 2: Compute 18-view DINOv2 visual-consistency scores, mesh hard metrics,
#         and build 2x3 diagnostic evaluation collages
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python3 render/dinoscor-1.py \
    --mesh_root "$MESH_ROOT" \
    --ref_root "$REF_ROOT"

# Step 3: Run VLM proxy evaluation (export GEMINI_API_KEY / DASHSCOPE_API_KEY first)
# python3 eval/gemini_call.py
# python3 eval/qwen_call.py
