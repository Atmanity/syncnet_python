#!/bin/bash

# Training configuration
gpus=3,4 # A1: (0,1) or (3,4). A2: (0,1) or (2,3)
epoch=300
batch_size=64 # batch_size per GPU (total effective batch_size = batch_size * num_gpus)
datasets="HDTF RAVDESS" #"HDTF RAVDESS" # "TheSkinDeep"
lr=5e-4 # 1e-3
gc=1.0 # gradient clipping
dim_w=512 # 1024 for LIA-X
dim_m=20  # 40 for LIA-X
lia_version='LIA_v3' # highres | LIA_v3 | LIA_X
# lia_path="./checkpoints/lia-x.pt" # checkpoints/float.pth
# lia_path="./checkpoints/float.pth"
lia_path="./checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth"
data_root_dir="./data/"
r_s_scale=1.0 # 10.0 for LIA-X
num_processes=$(echo $gpus | tr ',' '\n' | wc -l)

datasets_str=$(echo $datasets | tr ' ' '_')
total_batch_size=$((batch_size * num_processes))
exp_name="debug"
# exp_name="LIAX002_epoch_${epoch}_lr_${lr}_bs_${total_batch_size}_rsscale_${r_s_scale}_${datasets_str}"

netstat -tulpn | grep 29500

# Find available ports in the range
for port in {29500..29510}; do
    if ! netstat -tulpn | grep -q ":$port "; then
        echo "Port $port is available"
        break
    fi
done

# Set environment variables for proper GPU mode detection
export CUDA_VISIBLE_DEVICES=$gpus
export ACCELERATE_NUM_PROCESSES=$num_processes

# Launch training
if [ $num_processes -eq 1 ]; then
    python train_multigpu.py \
        --epochs $epoch \
        --batch_size $batch_size \
        --datasets $datasets \
        --lr $lr \
        --gc $gc \
        --save_every_n_epochs 25 \
        --root_dir $data_root_dir \
        --exp_name $exp_name \
        --lia_path $lia_path \
        --lia_version $lia_version \
        --dim_w $dim_w \
        --dim_m $dim_m \
        --r_s_scale $r_s_scale \
        --save_intermediate_video
else
    accelerate launch \
        --num_processes $num_processes \
        --multi_gpu \
        --gpu_ids $gpus \
        --main_process_port $port \
        train_multigpu.py \
        --epochs $epoch \
        --batch_size $batch_size \
        --datasets $datasets \
        --lr $lr \
        --gc $gc \
        --save_every_n_epochs 25 \
        --root_dir $data_root_dir \
        --exp_name $exp_name \
        --lia_path $lia_path \
        --lia_version $lia_version \
        --dim_w $dim_w \
        --dim_m $dim_m \
        --r_s_scale $r_s_scale \
        --save_intermediate_video
fi
