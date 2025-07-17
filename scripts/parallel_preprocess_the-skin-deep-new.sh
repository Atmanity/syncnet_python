#!/bin/bash

# Parallel preprocessing script for The Skin Deep dataset
# Usage: ./scripts/parallel_preprocess_the-skin-deep.sh [gpu_list] [root_dir] [output_name] [batch_size]
# Example: ./scripts/parallel_preprocess_the-skin-deep.sh "3,4,5" "/path/to/data" "output.pth" 128

# Default values
GPU_LIST=${1:-"0,1,2,3"}
ROOT_DIR=${2:-"/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/the_skin_deep/"}
OUTPUT_NAME=${3:-"the-skin-deep-new_latents.pth"}
BATCH_SIZE=${4:-64}
RELATIVE_VIDEO_LIST_FILE=${5:-"/home/ysuh/code/float/TheSkinDeepNew_video_paths_listening.txt"}

# Parse GPU list into array
IFS=',' read -ra GPU_ARRAY <<< "$GPU_LIST"
NUM_GPUS=${#GPU_ARRAY[@]}

echo "Starting parallel preprocessing with $NUM_GPUS GPUs: ${GPU_ARRAY[*]}"
echo "Root directory: $ROOT_DIR"
echo "Output name: $OUTPUT_NAME"
echo "Batch size: $BATCH_SIZE"

# Create array to store process IDs
# pids=()

# # Start preprocessing on each specified GPU
# for ((i=0; i<$NUM_GPUS; i++)); do
#     gpu_id=${GPU_ARRAY[$i]}
#     rank=$i
#     echo "Starting GPU $gpu_id (rank $rank)..."
#     CUDA_VISIBLE_DEVICES=$gpu_id python tools/extract_motion_latents_the-skin-deep-new.py \
#         --rank $rank \
#         --world_size $NUM_GPUS \
#         --root_dir "${ROOT_DIR}" \
#         --video_list_file "${RELATIVE_VIDEO_LIST_FILE}" \
#         --output_path "$OUTPUT_NAME" \
#         --batch_size $BATCH_SIZE &

#     # Store the process ID
#     pids+=($!)

#     # Small delay to avoid GPU initialization conflicts
#     sleep 2
# done

# echo "All processes started. Waiting for completion..."

# # Wait for all processes to complete
# for pid in "${pids[@]}"; do
#     wait $pid
#     if [ $? -eq 0 ]; then
#         echo "Process $pid completed successfully"
#     else
#         echo "Process $pid failed with error code $?"
#         exit 1
#     fi
# done

# echo "All preprocessing completed. Concatenating results..."

# # Concatenate the results
# python tools/concatenate_latents.py \
#     --output_name "$OUTPUT_NAME" \
#     --num_gpus $NUM_GPUS

# echo "Parallel preprocessing and concatenation completed!"
# echo "Final output saved to: $OUTPUT_NAME"

# Create final h5py dataset file from concatenated latents
echo "Creating h5py dataset file..."
python tools/prepare_the-skin-deep-new.py \
    --root_dir "$ROOT_DIR" \
    --video_list_file "$RELATIVE_VIDEO_LIST_FILE" \
    --r_s_path "$OUTPUT_NAME" \
    --h5_path "./data/the-skin-deep-new_preprocessed.h5" \
    --fps 25 \
    --audio_sample_rate 16000

if [ $? -eq 0 ]; then
    echo "H5py dataset file created successfully"
else
    echo "Failed to create h5py dataset file"
    exit 1
fi
