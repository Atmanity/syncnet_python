#!/bin/bash

REF_PATH=assets/sam_altman.webp
AUD_PATH=assets/aud-sample-vs-1.wav
CHECKPOINT_PATH="./checkpoints/float.pth"
# CHECKPOINT_PATH="./checkpoints/loss_fixed/001.pth"

python generate.py \
    --ref_path $REF_PATH \
    --aud_path $AUD_PATH \
    --seed 15 \
    --a_cfg_scale 2 \
    --e_cfg_scale 1 \
    --ckpt_path $CHECKPOINT_PATH \
    # --no_crop                    # [optional] skip cropping
