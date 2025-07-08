#!/bin/bash

EVAL_SET="hallo3"
# VIDEO_LIST="${EVAL_SET}_video_eval.txt"
VIDEO_LIST="hallo3_video_file_first100.txt"
VIDEO_DIR="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/videos"
FRAMES_DIR="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/cropped_frames"
AUDIO_DIR="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/hallo3/audios"
GT_DIR="./videos_eval/${EVAL_SET}/GT"
# FLOAT original
# OUTPUT_DIR="./videos_eval/${EVAL_SET}/FLOAT_orig"
# CKPT_PATH="./checkpoints/float.pth"
# Trained
OUTPUT_DIR="./videos_eval/${EVAL_SET}/epoch_350_lr_1e-3_bs_128_gamma_1.2_gc_1.0_HDTF_RAVDESS_multigpu_cfvfixed"
CKPT_PATH="./checkpoints/epoch_350_lr_1e-3_bs_128_gamma_1.2_gc_1.0_HDTF_RAVDESS_multigpu_cfvfixed/350.pth"

mkdir -p ${OUTPUT_DIR}
mkdir -p ${GT_DIR}

python tools/generate_videos.py \
    --video_list ${VIDEO_LIST} \
    --ref_dir ${FRAMES_DIR} \
    --audio_dir ${AUDIO_DIR} \
    --res_dir ${OUTPUT_DIR} \
    --ckpt_path ${CKPT_PATH} \
    --a_cfg_scale 2.0 \
    --r_cfg_scale 1.0 \
    --e_cfg_scale 1.0

# Create GT videos by making symbolic links
for video_id in $(cat ${VIDEO_LIST}); do
    cp ${VIDEO_DIR}/${video_id}.mp4 ${GT_DIR}/${video_id}.mp4
done