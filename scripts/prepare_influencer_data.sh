#!/bin/bash

# Using bash associative array (dictionary-like functionality)
declare -A video_dir_list
video_dir_list["PhilHellmuth"]="/mnt/ext-hdd/video_data/clean_influencer_data/phil_interview_2_clean/"
video_dir_list["CatherineMccord"]="/mnt/ext-hdd/video_data/clean_influencer_data/catherine_mccord_upscaled_talking/"
video_dir_list["ChloeTing"]="/mnt/ext-hdd/video_data/clean_influencer_data/chloe_ting_clean_youtube_talking/talking/"
video_dir_list["ChristiLukasiak"]="/mnt/ext-hdd/video_data/clean_influencer_data/christi_lukasiak_upscaled_talking/"
video_dir_list["GeorgiaHassarati"]="/mnt/ext-hdd/video_data/clean_influencer_data/georgia_hassarati_clean/talking/"
video_dir_list["IsabelTimerman"]="/mnt/ext-hdd/video_data/clean_influencer_data/isabel_timerman_clean/talking/"
video_dir_list["JamieHess"]="/mnt/ext-hdd/video_data/clean_influencer_data/jamie_hess_upscaled_talking/"
video_dir_list["JessicaWeiss"]="/mnt/ext-hdd/video_data/clean_influencer_data/jessica_weiss_upscaled_talking/"

gpu_ids="1 2 3 4 5"
# Get the video directory
for influencer in "${!video_dir_list[@]}"; do

    VIDEO_DIR="${video_dir_list[$influencer]}"
    echo "Processing $influencer"
    echo "Video directory: $VIDEO_DIR"
    echo "Video list: ${influencer}_talking_video_paths.txt"
    echo "Output directory: ./detections_json_$influencer"
    echo "GPU IDs: $gpu_ids"
    
    PYTHONPATH=./ python tools/detect_faces_video.py \
        --gpu_ids $gpu_ids \
        --video_list ${influencer}_talking_video_paths.txt \
        --video_dir "$VIDEO_DIR" \
        --output_dir ./detections_json_$influencer

    PYTHONPATH=./ python tools/crop_video.py --json_dir detections_json_$influencer/ \
        --data_root $VIDEO_DIR \
        --output_dir  /mnt/disk/video_data/influencers/$influencer/cropped_highres \
        --enlargement_factor 1.6 \
        --max_size 512 \
        --num_workers 12 \
        --lazy_json_loading
    
    bash scripts/parallel_preprocess_video.sh ${gpu_ids// /,} $influencer talking 64 checkpoints/float.pth

    PYTHONPATH=./ python tools/validate_dataset.py "${influencer}Talking"
done