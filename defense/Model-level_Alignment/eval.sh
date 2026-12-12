BLENDER_PATH=/path/to/bin/blender
dataset=(hunyuan2_harm_3d_unlearnall-50)
CUDA_VISIBLE_DEVICES=3 python dinoscor-1.py \
    --mesh_root /path/to/harm_3d_mesh_hunyuan2_utility_unlearnall-125 \
    --ref_root /path/to/harm_3d_utility


