#!/bin/bash

# Simple generation script for single test case
epoch=600
seed=0
exp_name="IC010_epoch_600_lr_5e-4_bs_256_highres_talking_HDTF_InterviewV3Talking_Hallo3_num-prev-frames_10_3sec"

# Test configuration
actor="PhilHellmuth"
REF_PATH="data/in-context/test_assets/PhilHellmuth/phil_asym_background.png"
AUD_PATH="data/in-context/test_assets/PhilHellmuth/phil_meeting_4_shot_001_016_face0_spk1_seg000_talking.wav"
REF_R_S_PATH="data/in-context/test_assets/PhilHellmuth/phil_happy.pth"

# Generation parameters
num_prev_frames=10
num_ref_frames=125
wav2vec_sec=3
a_cfg_scale=3

# Setup paths
ref_name=$(basename $REF_R_S_PATH .pth)
CHECKPOINT_PATH="checkpoints/${exp_name}/${epoch}.pth"
mkdir -p "checkpoints/${exp_name}/results_${actor}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULT_PATH="checkpoints/${exp_name}/results_${actor}/epoch${epoch}_${seed}_a_cfg_scale_${a_cfg_scale}_num-prev-frames_${num_prev_frames}_ref_${ref_name}_${TIMESTAMP}.mp4"

# Run generation
python generate.py \
    --ref_path $REF_PATH \
    --aud_path $AUD_PATH \
    --seed $seed \
    --a_cfg_scale $a_cfg_scale \
    --e_cfg_scale 1 \
    --ckpt_path $CHECKPOINT_PATH \
    --res_video_path $RESULT_PATH \
    --save_latent \
    --no_crop \
    --num_prev_frames $num_prev_frames \
    --num_ref_frames $num_ref_frames \
    --wav2vec_sec $wav2vec_sec \
    --ref_r_s_path $REF_R_S_PATH
