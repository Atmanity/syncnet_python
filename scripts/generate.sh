#!/bin/bash

# Simple generation script for single test case
epoch=600
seed=0
exp_name="IC010_epoch_600_lr_5e-4_bs_256_highres_talking_HDTF_InterviewV3Talking_Hallo3_num-prev-frames_10_3sec"

# Test configuration
# Phil 1st combination
# actor="PhilHellmuth"
# REF_PATH="data/in-context/test_assets/PhilHellmuth/phil_asym_background.png"
# AUD_PATH="data/in-context/test_assets/PhilHellmuth/phil_meeting_4_shot_001_016_face0_spk1_seg000_talking.wav"
# REF_R_S_PATH="data/in-context/test_assets/PhilHellmuth/phil_happy.pth"
# REF_VIDEO_3D_PATH="data/in-context/test_assets/PhilHellmuth/phil_happy_smirk_feats.pth"

# Jessica 1st combination
# actor="JessicaWeiss"
# REF_PATH="data/in-context/test_assets/JessicaWeiss/input_512x512_v1.png"
# AUD_PATH="data/in-context/test_assets/JessicaWeiss/jessica_weiss_upscaled_talking_11.wav"
# REF_R_S_PATH="data/in-context/test_assets/JessicaWeiss/jessica.pth"
# REF_VIDEO_3D_PATH="data/in-context/test_assets/JessicaWeiss/jessica_smirk_feats.pth"

# Chloe 1st combination
actor="ChloeTing"
REF_PATH="data/in-context/test_assets/ChloeTing/chloe_ting_talking_40_f249.png"
AUD_PATH="data/in-context/test_assets/ChloeTing/chloe_ting_talking_40.wav"
REF_R_S_PATH="data/in-context/test_assets/ChloeTing/chloe_puckering_lip.pth"
REF_VIDEO_3D_PATH="data/in-context/test_assets/ChloeTing/chloe_puckering_lip_smirk_feats.pth"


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
CUDA_VISIBLE_DEVICES=7 python generate.py \
    --ref_path $REF_PATH \
    --aud_path $AUD_PATH \
    --seed $seed \
    --a_cfg_scale $a_cfg_scale \
    --e_cfg_scale 1 \
    --ckpt_path $CHECKPOINT_PATH \
    --res_video_path $RESULT_PATH \
    --no_crop \
    --num_prev_frames $num_prev_frames \
    --num_ref_frames $num_ref_frames \
    --wav2vec_sec $wav2vec_sec \
    --ref_r_s_path $REF_R_S_PATH \
    --ref_video_3d_path $REF_VIDEO_3D_PATH \
    --use_3d_feats replace \
    --norm_3d_feats
