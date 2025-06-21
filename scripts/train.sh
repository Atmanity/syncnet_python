#!/bin/bash

# exp_name="epoch16"
exp_name="epoch8_hdtf"

python train.py \
    --epochs 16 \
    --batch_size 2 \
    --dataset "HDTF" \
    --exp_name $exp_name
