#!/bin/bash

CHECKPOINT_PATH="./checkpoints/float.pth"
TEST_ASSETS_ROOT="/home/ysuh/code/float_mingi/test_assets/influencers_v1"
influencer_list=(
    "PhilHellmuth"
    "JamieHess"
    "ChloeTing"
    "ChristiLukasiak"
    "JessicaWeiss"
    "GeorgiaHassarati"
    "IsabelTimerman"
    "CatherineMccord"
)

OUTPUT_DIR="results/comparison_original_float"
mkdir -p $OUTPUT_DIR

for influencer in "${influencer_list[@]}"; do
    ref_img_dir="${TEST_ASSETS_ROOT}/${influencer}/ref_img/"
    aud_dir="${TEST_ASSETS_ROOT}/${influencer}/audio/"
    mkdir -p ${OUTPUT_DIR}/${influencer}
    for ref_img in "${ref_img_dir}"*.png; do
        [[ -f "$ref_img" ]] || continue
        for aud in "${aud_dir}"*.wav; do
            [[ -f "$aud" ]] || continue
            REF_PATH=$ref_img
            AUD_PATH=$aud
            ref_img_name=$(basename "$ref_img" .png)
            aud_name=$(basename "$aud" .wav)

            echo "Generating video for ${influencer} ${ref_img_name} ${aud_name}"
            echo "Reference image: $REF_PATH"
            echo "Audio: $AUD_PATH"
            echo "Output: ${OUTPUT_DIR}/${influencer}/${ref_img_name}/${aud_name}.mp4"
            mkdir -p ${OUTPUT_DIR}/${influencer}/${ref_img_name}

            python generate.py \
                --ref_path $REF_PATH \
                --aud_path $AUD_PATH \
                --seed 15 \
                --a_cfg_scale 2 \
                --e_cfg_scale 1 \
                --ckpt_path $CHECKPOINT_PATH \
                --res_video_path ${OUTPUT_DIR}/${influencer}/${ref_img_name}/${aud_name}.mp4
                # --no_crop                    # [optional] skip cropping
            echo "Done"
        done
    done    
done