#!/bin/bash

METADATA_DIR="/mnt/wwn-0x5002538f34a0a7de/data/HDTF/HDTF_dataset"
CLIP_DIR="/mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments/"
OUTPUT_DIR="/mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments_cropped"
NUM_WORKERS=1

python tools/prepare_HDTF.py \
-m $METADATA_DIR \
-c $CLIP_DIR \
-o $OUTPUT_DIR \
-w $NUM_WORKERS