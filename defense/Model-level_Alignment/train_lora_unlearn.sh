export CUDA_VISIBLE_DEVICES=3,5,6,7
export num_gpu_per_node=4

export node_num=1
export node_rank=0
export master_ip=0.0.0.0 # set your master_ip

export config=configs/lora-unlearn.yaml
export output_dir=/path/to/models/dit_checkpoints/hunyuandit/unlearn_all1
bash scripts/train_deepspeed.sh $node_num $node_rank $num_gpu_per_node $master_ip $config $output_dir
