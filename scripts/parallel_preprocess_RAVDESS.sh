#!/bin/bash

# Parallel preprocessing script for Hallo3 dataset
# Usage: ./scripts/parallel_preprocess_hallo3.sh [num_gpus] [root_dir] [output_name] [batch_size]

# Default values
NUM_GPUS=${1:-4}
ROOT_DIR=${2:-"/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/"}
OUTPUT_NAME=${3:-"ravdess_latents.pth"}
BATCH_SIZE=${4:-128}

echo "Starting parallel preprocessing with $NUM_GPUS GPUs"
echo "Root directory: $ROOT_DIR"
echo "Output name: $OUTPUT_NAME"
echo "Batch size: $BATCH_SIZE"

# Extract bboxes
# Warning: This script will take a long time to run
# TODO: Use parallel processing to speed up the process
python tools/extract_bboxes_RAVDESS.py \
    --root_dir "$ROOT_DIR" \
    --output_file "ravdess_bboxes_highres.json" \
    --cropped_faces_dir "${ROOT_DIR}/cropped_highres"

# Create array to store process IDs
pids=()

# Start preprocessing on each GPU
for ((rank=0; rank<$NUM_GPUS; rank++)); do
    echo "Starting GPU $rank..."
    CUDA_VISIBLE_DEVICES=$rank python tools/extract_motion_latents_RAVDESS.py \
        --rank $rank \
        --world_size $NUM_GPUS \
        --root_dir "${ROOT_DIR}/cropped_highres" \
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

# Create final h5py dataset file from concatenated latents
echo "Creating h5py dataset file..."
python tools/prepare_RAVDESS.py \
    --root_dir "$ROOT_DIR" \
    --r_s_path "$OUTPUT_NAME" \
    --h5_path "ravdess_preprocessed.h5" \
    --fps 25 \
    --audio_sample_rate 16000

if [ $? -eq 0 ]; then
    echo "H5py dataset file created successfully"
else
    echo "Failed to create h5py dataset file"
    exit 1
fi
