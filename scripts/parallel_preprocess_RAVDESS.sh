#!/bin/bash

# Parallel preprocessing script for RAVDESS dataset
# Usage: ./scripts/parallel_preprocess_RAVDESS.sh [gpu_list] [root_dir] [batch_size] [float_path] [latents_output_name] [h5_output_name]

# Default values
GPU_LIST=${1:-"0,1,2,3"}
ROOT_DIR=${2:-"/mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/"}
BATCH_SIZE=${3:-128}
FLOAT_PATH=${4:-"checkpoints/float.pth"}
LATENTS_OUTPUT_NAME=${5:-"ravdess_latents_finetuned-lia.pth"}
H5_OUTPUT_NAME=${6:-"ravdess_preprocessed_finetuned-lia.h5"}

# Parse GPU list into array
IFS=',' read -ra GPU_ARRAY <<< "$GPU_LIST"
NUM_GPUS=${#GPU_ARRAY[@]}

echo "Starting parallel preprocessing with $NUM_GPUS GPUs: ${GPU_ARRAY[*]}"
echo "Root directory: $ROOT_DIR"
echo "Latents output name: $LATENTS_OUTPUT_NAME"
echo "H5 output name: $H5_OUTPUT_NAME"
echo "Batch size: $BATCH_SIZE"
echo "Float path: $FLOAT_PATH"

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
for ((i=0; i<$NUM_GPUS; i++)); do
    gpu_id=${GPU_ARRAY[$i]}
    rank=$i
    echo "Starting GPU $gpu_id (rank $rank)..."
    PYTHONPATH=./ CUDA_VISIBLE_DEVICES=$gpu_id python tools/extract_motion_latents_RAVDESS.py \
        --rank $rank \
        --world_size $NUM_GPUS \
        --root_dir "${ROOT_DIR}/cropped_highres" \
        --output_path "$LATENTS_OUTPUT_NAME" \
        --batch_size $BATCH_SIZE \
        --float_path $FLOAT_PATH &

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
    --output_name "$LATENTS_OUTPUT_NAME" \
    --num_gpus $NUM_GPUS

echo "Parallel preprocessing and concatenation completed!"
echo "Final output saved to: $LATENTS_OUTPUT_NAME"

# Create final h5py dataset file from concatenated latents
echo "Creating h5py dataset file..."
python tools/prepare_RAVDESS.py \
    --root_dir "$ROOT_DIR" \
    --r_s_path "$LATENTS_OUTPUT_NAME" \
    --h5_path "$H5_OUTPUT_NAME" \
    --fps 25 \
    --audio_sample_rate 16000

if [ $? -eq 0 ]; then
    echo "H5py dataset file created successfully"
else
    echo "Failed to create h5py dataset file"
    exit 1
fi
