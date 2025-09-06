#!/bin/bash

# REF_PATH=assets/sam_altman.webp
# AUD_PATH=assets/aud-sample-vs-1.wav
REF_PATH=assets/georgia_input_512x512_v5.png
AUD_PATH=assets/part2.wav
CHECKPOINT_PATH="./checkpoints/float.pth"
PREV_VIDEO_PATH="/home/ysuh/code/float_listening/results/2025-09-06T04-07-01-georgia_input_512x512_v5-part1-nfe10-seed15-acfg2.0-ecfg1.0-None.mp4"
PREV_R_S_PATH="/home/ysuh/code/float_listening/results/2025-09-06T04-07-01-georgia_input_512x512_v5-part1-nfe10-seed15-acfg2.0-ecfg1.0-None_latent.pt"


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
