#!/bin/bash

# Define arrays of (exp_name, ckpt_path) pairs
declare -a exp_names=(
    # "mingi"
    # "BT002"
    # "BT008"
    # "BL007"
    # "BL008"
    "BT022"
    "BL022"
)

declare -a ckpt_paths=(
    # "/home/ysuh/code/float_mingi/checkpoints/epoch_600_lr_5e-4_bs_256_HDTF_RAVDESS_Hallo3_alpha_std_speed_state_dict_only.pth" # mingi
    # "/home/ysuh/code/float_mingi/checkpoints/epoch_600_lr_5e-4_bs_256_HDTF_RAVDESS_Hallo3_alpha_std_speed10/600_converted.pth" # BT002
    # "/home/ysuh/code/float_mingi/checkpoints/epoch_600_lr_5e-4_bs_256_HDTF_RAVDESS_Hallo3_alpha_mean_std_speed-mean-std-10/600_converted.pth" # BT008
    # "/home/ysuh/code/float_mingi/checkpoints/epoch_600_lr_5e-4_bs_256_RealTalkListening_PsychologyIsListening_AmplifyMeHubListening_alpha_std_speed10/600_converted.pth"
    # "/home/ysuh/code/float_mingi/checkpoints/epoch_600_lr_5e-4_bs_256_RealTalkListening_PsychologyIsListening_AmplifyMeHubListening_SeamlessV3Listening_alpha_mean_std_speed-mean-std-10/201_converted.pth"
    ""
)

declare -a modes=(
    # "talking"
    # "talking"
    # "talking"
    # "listening"
    # "listening"
    "talking"
    "listening"
)

# Define custom arguments for each experiment
declare -a custom_args=(
    # "--use_alpha_std --use_speed_mean --speed_mean_scale 1.0"
    # "--use_alpha_std --use_speed_mean --speed_mean_scale 10.0"
    # "--use_alpha_mean --use_alpha_std --use_speed_mean --use_speed_std --speed_mean_scale 10.0 --speed_std_scale 10.0"
    # "--use_alpha_std --use_speed_mean --speed_mean_scale 10.0"
    # "--use_alpha_mean --use_alpha_std --use_speed_mean --use_speed_std --speed_mean_scale 10.0 --speed_std_scale 10.0"
    "--use_alpha_mean --use_alpha_std --use_speed_mean --use_speed_std --speed_mean_scale 10.0 --speed_std_scale 10.0"
    "--use_alpha_mean --use_alpha_std --use_speed_mean --use_speed_std --speed_mean_scale 10.0 --speed_std_scale 10.0"
)

# Common parameters
lia_version="LIA_v3"
lia_path="checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth"
test_asset_root="data/behavior_control/influencer_v1_mini"

# Iterate over triplets
for i in "${!exp_names[@]}"; do
    exp_name="${exp_names[$i]}"
    ckpt_path="${ckpt_paths[$i]}"
    mode="${modes[$i]}"
    args="${custom_args[$i]}"

    echo "======================================"
    echo "Running experiment: $exp_name"
    echo "Checkpoint: $ckpt_path"
    echo "Mode: $mode"
    echo "Custom args: $args"
    echo "======================================"

    PYTHONPATH=./ python tools/generate_behavior_control.py \
        --ckpt_path $ckpt_path \
        --lia_version $lia_version \
        --lia_path $lia_path \
        --mode $mode \
        --exp_name $exp_name \
        --test_asset_root $test_asset_root \
        --no_crop \
        $args
done
