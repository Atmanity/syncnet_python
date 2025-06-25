#!/bin/bash

epoch=1000
batch_size=64
dataset="RAVDESS"
lr=1e-4
gamma=1.5
gc=1.0 # gradient clipping
# dataset="HDTF"
# exp_name="epoch_${epoch}_${dataset}_cfv_debug-start_from_pretrained_rsbugfixed"
exp_name="epoch_${epoch}_lr_${lr}_bs_${batch_size}_gamma_${gamma}_gc_${gc}_${dataset}"

python train.py \
    --epochs $epoch \
    --batch_size $batch_size \
    --dataset $dataset \
    --lr $lr \
    --gamma $gamma \
    --gc $gc \
    --exp_name $exp_name


# epoch=24
# exp_name="epoch_${epoch}_combined"

# python train.py \
#     --epochs $epoch \
#     --batch_size 2 \
#     --exp_name $exp_name
