#!/bin/bash

epoch=1000
batch_size=128
dataset="RAVDESS"
lr=8e-4
# dataset="HDTF"
# exp_name="epoch_${epoch}_${dataset}_cfv_debug-start_from_pretrained_rsbugfixed"
exp_name="epoch_${epoch}_lr_${lr}_bs_${batch_size}_${dataset}"

python train.py \
    --epochs $epoch \
    --batch_size $batch_size \
    --dataset $dataset \
    --lr $lr \
    --exp_name $exp_name


# epoch=24
# exp_name="epoch_${epoch}_combined"

# python train.py \
#     --epochs $epoch \
#     --batch_size 2 \
#     --exp_name $exp_name
