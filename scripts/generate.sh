#!/bin/bash

# epochs=(350)
epochs=(226)
seed=0

exp_names=(
    # "original"
    "IC010_epoch_600_lr_5e-4_bs_256_highres_talking_HDTF_InterviewV3Talking_Hallo3_num-prev-frames_10_3sec"
)

# EMO="neutral"
# actor="sam_altman"
# REF_PATH=assets/sam_altman_512x512.jpg
# # REF_PATH=assets/sam_altman.webp
# AUD_PATH=assets/aud-sample-vs-1.wav

# Actor configurations
ACTORS=(
    "CholeTing"
    "JessicaWeiss"
    "PhilHellmuth"
)

REF_PATHS=(
    "/home/ysuh/code/float_in-context/data/in-context/test_assets/chloe_ting_talking_40_f249.png"
    "/models/avatar_float/jessica/input_512x512_v1.png"
    "data/in-context/test_assets/phil_asym_background.png"
)

AUD_PATHS=(
    "data/in-context/test_assets/chloe_ting_talking_40.wav"
    "data/in-context/test_assets/jessica_weiss_upscaled_talking_11.wav"
    "data/in-context/test_assets/phil_meeting_4_shot_001_016_face0_spk1_seg000_talking.wav"
)

REF_R_S_PATHS=(
    "data/in-context/test_assets/chloe_puckering_lip.pth"
    "data/in-context/test_assets/jessica.pth"
    "data/in-context/test_assets/phil_asym.pth"
)

num_prev_frames=10
num_ref_frames=125 #0 # 125
wav2vec_sec=3 #3

for exp_name in ${exp_names[@]}; do
    for epoch in ${epochs[@]}; do
        for i in ${!ACTORS[@]}; do
            actor=${ACTORS[$i]}
            REF_PATH=${REF_PATHS[$i]}
            AUD_PATH=${AUD_PATHS[$i]}

            for REF_R_S_PATH in ${REF_R_S_PATHS[@]}; do
                # Extract reference name from path for result naming
                ref_name=$(basename $REF_R_S_PATH .pth)

                # CHECKPOINT_PATH="checkpoints/float.pth"
                CHECKPOINT_PATH="checkpoints/${exp_name}/${epoch}.pth"
                # RESULT_PATH="results/epoch${epoch}_${exp_name}.mp4"
                mkdir -p "checkpoints/${exp_name}/results_${actor}"
                TIMESTAMP=$(date +%Y%m%d_%H%M%S)
                RESULT_PATH="checkpoints/${exp_name}/results_${actor}/epoch${epoch}_${seed}_num-prev-frames_${num_prev_frames}_ref_${ref_name}_${TIMESTAMP}.mp4"

                python generate.py \
                    --ref_path $REF_PATH \
                    --aud_path $AUD_PATH \
                    --seed $seed \
                    --a_cfg_scale 2 \
                    --e_cfg_scale 1 \
                    --ckpt_path $CHECKPOINT_PATH \
                    --res_video_path $RESULT_PATH \
                    --save_latent \
                    --no_crop \
                    --num_prev_frames $num_prev_frames \
                    --num_ref_frames $num_ref_frames \
                    --wav2vec_sec $wav2vec_sec \
                    --ref_r_s_path $REF_R_S_PATH
                    # --prev_r_s_path $PREV_R_S_PATH \
                    # --prev_video_path $PREV_VIDEO_PATH \
            done
        done
    done
done
