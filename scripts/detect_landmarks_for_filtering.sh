#!/bin/bash

GPU_IDS="2 5"
N_FRAMES=5
### The Skin Deep New
# VIDEO_DIR=/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/the_skin_deep/
# VIDEO_LIST=TheSkinDeepNew_video_paths_listening.txt
# OUTPUT_DIR=./detections_json_theskindeepnew_for_filtering
###
VIDEO_DIR=/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/psychology_is
VIDEO_LIST=PsychologyIs_video_paths_listening.txt
OUTPUT_DIR=./detections_json_psychology-is_for_filtering
###
# VIDEO_DIR=/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/amplify_me_hub
# VIDEO_LIST=AmplifyMeHub_video_paths_listening.txt
# OUTPUT_DIR=./detections_json_amplify-me-hub_for_filtering

python tools/detect_landmarks_for_filtering_TheSkinDeepNew.py \
    --gpu_ids $GPU_IDS \
    --video_dir $VIDEO_DIR \
    --video_list $VIDEO_LIST \
    --output_dir $OUTPUT_DIR \
    --n_frame_per_video $N_FRAMES
