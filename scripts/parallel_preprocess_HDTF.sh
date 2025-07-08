#!/bin/bash

HDTF_ROOT="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/HDTF"
JSON_DIR="./detections_json_HDTF"

python tools/detect_faces.py \
    --gpu_ids 1 2 \
    --video_dir ${HDTF_ROOT}/frames \
    --video_list ${HDTF_ROOT}/video_files.txt \
    --output_dir ${JSON_DIR}

echo "Detecting faces done"

python tools/crop_frames.py \
    --json_dir ${JSON_DIR} \
    --video_dir ${HDTF_ROOT}/frames \
    --video_list ${HDTF_ROOT}/video_files.txt \
    --num_workers 8 \
    --enlargement_factor 1.6 \
    --output_dir ${HDTF_ROOT}/cropped_frames \
    --max_size 512 \
    --frame_workers 4

echo "Cropping frames done"
