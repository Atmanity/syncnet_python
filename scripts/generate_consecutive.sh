#!/bin/bash

# Example inference without previous video
REF_PATH=assets/georgia_input_512x512_v5.png
AUD_PATH=assets/part0.wav
CHECKPOINT_PATH="./checkpoints/float.pth"

python generate.py \
    --ref_path $REF_PATH \
    --aud_path $AUD_PATH \
    --seed 15 \
    --a_cfg_scale 2 \
    --e_cfg_scale 1 \
    --ckpt_path $CHECKPOINT_PATH \
    --save_latent
    # --no_crop                    # [optional] skip cropping

# Example inference to generate consecutive video following the previous video
REF_PATH=assets/georgia_input_512x512_v5.png
AUD_PATH=assets/part2.wav
CHECKPOINT_PATH="./checkpoints/float.pth"
PREV_VIDEO_PATH="/home/ysuh/code/float_listening/results/part1.mp4"
PREV_R_S_PATH="/home/ysuh/code/float_listening/results/part1_latent.pt"

python generate.py \
    --ref_path $REF_PATH \
    --aud_path $AUD_PATH \
    --seed 15 \
    --a_cfg_scale 2 \
    --e_cfg_scale 1 \
    --ckpt_path $CHECKPOINT_PATH \
    --save_latent \
    --prev_video_path $PREV_VIDEO_PATH \
    --prev_r_s_path $PREV_R_S_PATH
    # --no_crop                    # [optional] skip cropping
