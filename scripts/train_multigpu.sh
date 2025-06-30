#!/bin/bash

# Training configuration
gpus=3,4 # A1: (0,1) or (3,4). A2: (0,1) or (2,3)
epoch=350
batch_size=128 # Reduced for multi-GPU (will be split across GPUs)
datasets="HDTF RAVDESS"
lr=1e-3
gamma=1.5
gc=1.0 # gradient clipping
data_root_dir="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/FLOAT/"
num_processes=$(echo $gpus | tr ',' '\n' | wc -l)

datasets_str=$(echo $datasets | tr ' ' '_')
exp_name="epoch_${epoch}_lr_${lr}_bs_${batch_size}_gamma_${gamma}_gc_${gc}_${datasets_str}_multigpu"

netstat -tulpn | grep 29500

# Find available ports in the range
for port in {29500..29510}; do
    if ! netstat -tulpn | grep -q ":$port "; then
        echo "Port $port is available"
        break
    fi
done

# Launch distributed training
accelerate launch \
    --multi_gpu \
    --num_processes $num_processes \
    --gpu_ids $gpus \
    --main_process_port $port \
    train_multigpu.py \
    --epochs $epoch \
    --batch_size $batch_size \
    --datasets $datasets \
    --lr $lr \
    --gamma $gamma \
    --gc $gc \
    --save_every_n_epochs 25 \
    --root_dir $data_root_dir \
    --exp_name $exp_name
