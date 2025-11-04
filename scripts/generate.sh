#!/bin/bash

epochs=(350)

exp_names=(
    # "epoch_1000_lr_2e-3_bs_256_gamma_1.5_gc_1.0_HDTF_RAVDESS_multigpu"
    # "epoch_350_lr_1e-3_bs_128_gamma_1.5_gc_1.0_HDTF_RAVDESS_multigpu_ravdesshighres_cfvfixed"
    # "epoch_350_lr_1e-3_bs_128_gamma_3_gc_1.0_HDTF_RAVDESS_multigpu_ravdesshighres_cfvfixed"
    "epoch_350_lr_1e-3_bs_128_HDTF_RAVDESS"
    # "original"
)

# EMO="neutral"
actor="sam_altman"
REF_PATH=assets/sam_altman.webp
AUD_PATH=assets/aud-sample-vs-1.wav
# actor="actor02"
# REF_PATH="/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/Actor_02/01-01-01-01-01-01-02/00001.jpg"
# AUD_PATH="/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/Actor_02/01-01-01-01-01-01-02.wav"
# actor="sam_with_actor02_voice"
# actor="actor02_with_sam_voice"
# REF_PATH="/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/Actor_01/01-01-01-01-01-01-01/00001.jpg"
# AUD_PATH="/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/Actor_01/01-01-01-01-01-01-01.wav"
# actor="actor01"
# REF_PATH="assets/steve_jobs.jpeg"
# # AUD_PATH="assets/steve_iphone_clean.wav"
# AUD_PATH="assets/sj_atmanity_1.wav"
# actor="stevejobs_atmanity"
# REF_PATH="assets/Elon_Musk.jpg"
# AUD_PATH="assets/ood_musk.wav"
# actor="elonmusk_a3"
# REF_PATH="assets/sj5.jpg"
# AUD_PATH="assets/sj5.wav"
# actor="sj5_a3"
# REF_PATH="assets/SJ_512x512.png"
# actor="sj_512x512"
# REF_PATH="assets/CP2.png"
# AUD_PATH="assets/cp_atmanity_1.wav"
# AUD_PATH="assets/cp_atmanity_2.wav"
# actor="cp1"
# actor="cp2"
# actor="ColonelSanders"
# REF_PATH="assets/ColonelSanders.jpg"
# AUD_PATH="assets/ColonelSanders_KFC_19.wav"

# PREV_R_S_PATH="videos_eval/hallo3/speaking_to_listening/single-channel_epoch_300_lr_1e-3_bs_256_TheSkinDeepListening_PsychologyIsListening_AmplifyMeHubListening_listening/0001f2bb9ca6a3a8e21e8c8d37f35700_latent.pt"
# PREV_VIDEO_PATH="videos_eval/hallo3/speaking_to_listening/single-channel_epoch_300_lr_1e-3_bs_256_TheSkinDeepListening_PsychologyIsListening_AmplifyMeHubListening_listening/0001f2bb9ca6a3a8e21e8c8d37f35700.mp4"

for exp_name in ${exp_names[@]}; do
    for epoch in ${epochs[@]}; do
        seed=0
        # for seed in {0..19}; do
            CHECKPOINT_PATH="checkpoints/${exp_name}/${epoch}.pth"
            # RESULT_PATH="results/epoch${epoch}_${exp_name}.mp4"
            mkdir -p "checkpoints/${exp_name}/results_${actor}"
            RESULT_PATH="checkpoints/${exp_name}/results_${actor}/epoch${epoch}_${seed}.mp4"

            python generate.py \
                --ref_path $REF_PATH \
                --aud_path $AUD_PATH \
                --seed $seed \
                --a_cfg_scale 3 \
                --e_cfg_scale 1 \
                --ckpt_path $CHECKPOINT_PATH \
                --res_video_path $RESULT_PATH \
                --save_latent \
                # --prev_r_s_path $PREV_R_S_PATH \
                # --prev_video_path $PREV_VIDEO_PATH \
                # --emo $EMO \
                # --no_crop                    # [optional] skip cropping
        # done
    done
done
