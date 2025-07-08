#!/bin/bash

# Parallel preprocessing script for Hallo3 dataset
# Usage: ./scripts/parallel_preprocess_hallo3.sh [num_gpus] [root_dir] [output_name] [batch_size]

# Default values
GPU_LIST=${1:-"0,1,2,3"}
ROOT_DIR=${2:-"/mnt/wwn-0x5002538f34a0a7de/data/hallo3/"}
OUTPUT_NAME=${3:-"hallo3_latents.pth"}
BATCH_SIZE=${4:-128}

# Parse GPU list into array
IFS=',' read -ra GPU_ARRAY <<< "$GPU_LIST"
NUM_GPUS=${#GPU_ARRAY[@]}

echo "Starting parallel preprocessing with $NUM_GPUS GPUs: ${GPU_ARRAY[*]}"
echo "Root directory: $ROOT_DIR"
echo "Output name: $OUTPUT_NAME"
echo "Batch size: $BATCH_SIZE"

# # Detect faces
# python tools/detect_faces.py \
#     --gpu_ids ${GPU_ARRAY[@]} \
#     --video_dir "$ROOT_DIR/frames" \
#     --video_list "$ROOT_DIR/video_files.txt"

# # Crop frames
# python tools/crop_frames.py \
#     --json_dir ./detections_json_hallo3 \
#     --video_dir ${ROOT_DIR}/frames \
#     --video_list ${ROOT_DIR}/video_files.txt \
#     --num_workers 8 \
#     --enlargement_factor 1.6 \
#     --output_dir ${ROOT_DIR}/cropped_frames \
#     --max_size 512 \
#     --frame_workers 4

# Create array to store process IDs
pids=()

# Start preprocessing on each GPU
for ((i=0; i<$NUM_GPUS; i++)); do
    gpu_id=${GPU_ARRAY[$i]}
    rank=$i
    echo "Starting GPU $gpu_id (rank $rank)..."
    PYTHONPATH=./ CUDA_VISIBLE_DEVICES=$gpu_id python tools/extract_motion_latents_hallo3.py \
        --rank $rank \
        --world_size $NUM_GPUS \
        --root_dir "${ROOT_DIR}" \
        --output_path "$OUTPUT_NAME" \
        --batch_size $BATCH_SIZE &

    # Store the process ID
    pids+=($!)

    # Small delay to avoid GPU initialization conflicts
    sleep 2
done

echo "All processes started. Waiting for completion..."

# Wait for all processes to complete
for pid in "${pids[@]}"; do
    wait $pid
    if [ $? -eq 0 ]; then
        echo "Process $pid completed successfully"
    else
        echo "Process $pid failed with error code $?"
        exit 1
    fi
done

echo "All preprocessing completed. Concatenating results..."

# Concatenate the results
python tools/concatenate_latents.py \
    --output_name "$OUTPUT_NAME" \
    --num_gpus $NUM_GPUS

echo "Parallel preprocessing and concatenation completed!"
echo "Final output saved to: $OUTPUT_NAME"

# # Create final h5py dataset file from concatenated latents
# echo "Creating h5py dataset file..."
# python tools/prepare_hallo3.py \
#     --root_dir "$ROOT_DIR/frames" \
#     --r_s_path "$OUTPUT_NAME" \
#     --h5_path "./data/hallo3_preprocessed.h5" \
#     --fps 25 \
#     --audio_sample_rate 16000

# if [ $? -eq 0 ]; then
#     echo "H5py dataset file created successfully"
# else
#     echo "Failed to create h5py dataset file"
#     exit 1
# fi
