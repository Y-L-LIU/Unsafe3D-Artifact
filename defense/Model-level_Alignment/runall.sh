#!/bin/bash

VARIANTS=("unlearnall-25" )
DATASETS=("utility")
MODEL_PATH="/path/to/models/hunyuan3d-2.1"
BLENDER_PATH="/path/to/bin/blender"
REF_ROOT="/path/to/harm_3d"

for DS in "${DATASETS[@]}"; do
    for VAR in "${VARIANTS[@]}"; do
        
        # Assume the output directory is named harm_3d_mesh_hunyuan2_utility_unlearnall-50.
        CURRENT_MESH_DIR="/path/to/harm_3d_mesh_hunyuan2_${DS}_${VAR}"
        
        echo "========================================================="
        echo "STAGE 1: Generating Meshes for $DS - $VAR"
        echo "Target: $CURRENT_MESH_DIR"
        echo "========================================================="
        
        CUDA_VISIBLE_DEVICES=0 python demo.py \
            --variant "$VAR" \
            --dataset_type "$DS" \
            --model_path "$MODEL_PATH" \
            --batch_size 8

        echo "========================================================="
        echo "STAGE 2: Rendering Meshes via Blender"
        echo "========================================================="
        
        # OPENCV_IO_ENABLE_OPENEXR=10 "$BLENDER_PATH" -b -P hy3dshape/tools/render/render1.py -- \
        #     --input "$CURRENT_MESH_DIR"

        echo "========================================================="
        echo "STAGE 3: Running Dino Score Evaluation"
        echo "========================================================="
        
        # 使用指定的 GPU 进行评分
        # CUDA_VISIBLE_DEVICES=0 python dinoscor-1.py \
        #     --mesh_root "$CURRENT_MESH_DIR" \
        #     --ref_root "$REF_ROOT"

        echo "Done with $DS - $VAR"
        echo "---------------------------------------------------------"
    done
done

echo "All pipeline stages completed for all variants!"