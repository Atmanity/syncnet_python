#!/bin/bash

# Training configuration
gpus=2,3
epoch=1000
batch_size=512 # Reduced for multi-GPU (will be split across GPUs)
datasets="HDTF RAVDESS"
lr=4e-3
gamma=1.5
gc=1.0 # gradient clipping
num_processes=$(echo $gpus | tr ',' '\n' | wc -l)

datasets_str=$(echo $datasets | tr ' ' '_')
exp_name="epoch_${epoch}_lr_${lr}_bs_${batch_size}_gamma_${gamma}_gc_${gc}_${datasets_str}_multigpu"

# Launch distributed training
accelerate launch \
    --multi_gpu \
    --num_processes $num_processes \
    --gpu_ids $gpus \
    train_multigpu.py \
    --epochs $epoch \
    --batch_size $batch_size \
    --datasets $datasets \
    --lr $lr \
    --gamma $gamma \
    --gc $gc \
    --save_every_n_epochs 1 \
    --exp_name $exp_name
