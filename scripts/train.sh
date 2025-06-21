#!/bin/bash

epoch=8
dataset="RAVDESS"
# dataset="HDTF"
exp_name="epoch_${exp_name}_${dataset}_audiofixed"

python train.py \
    --epochs $epoch \
    --batch_size 2 \
    --dataset $dataset \
    --exp_name $exp_name


# epoch=24
# exp_name="epoch_${epoch}_combined"

# python train.py \
#     --epochs $epoch \
#     --batch_size 2 \
#     --exp_name $exp_name
