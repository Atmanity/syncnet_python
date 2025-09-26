#!/bin/bash

# ckpt_path="/home/ysuh/code/float_mingi/checkpoints/epoch_600_lr_5e-4_bs_256_HDTF_RAVDESS_Hallo3_alpha_std_speed10/600_converted.pth"
ckpt_path="/home/ysuh/code/float_mingi/checkpoints/epoch_600_lr_5e-4_bs_256_RealTalkListening_PsychologyIsListening_AmplifyMeHubListening_SeamlessV3Listening_alpha_mean_std_speed-mean-std-10/201_converted.pth"
exp_name="BL008"
mode="listening"
lia_version="LIA_v3"
lia_path="checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth"

PYTHONPATH=./ python tools/generate_behavior_control.py \
    --ckpt_path $ckpt_path \
    --use_alpha_std \
    --use_alpha_mean \
    --use_speed_std \
    --use_speed_mean \
    --speed_std_scale 10.0 \
    --speed_mean_scale 10.0 \
    --lia_version $lia_version \
    --lia_path $lia_path \
    --mode $mode \
    --exp_name $exp_name
