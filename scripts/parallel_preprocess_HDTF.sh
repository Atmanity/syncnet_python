#!/bin/bash

# Parallel preprocessing script for HDTF dataset
# Usage: ./scripts/parallel_preprocess_HDTF.sh [gpu_list] [root_dir] [output_name] [batch_size] [filelist_path]

# Default values
GPU_LIST=${1:-"0,1,2,3"}
ROOT_DIR=${2:-"/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/HDTF/"}
OUTPUT_NAME=${3:-"HDTF_latents_newdet.pth"}
BATCH_SIZE=${4:-128} # 128 for a2, 64 for a1
JSON_DIR="./detections_json_HDTF"

# Parse GPU list into array
IFS=',' read -ra GPU_ARRAY <<< "$GPU_LIST"
NUM_GPUS=${#GPU_ARRAY[@]}

echo "Starting parallel preprocessing with $NUM_GPUS GPUs: ${GPU_ARRAY[*]}"
echo "Root directory: $ROOT_DIR"
echo "Output name: $OUTPUT_NAME"
echo "Batch size: $BATCH_SIZE"
echo "File list path: ${FILELIST_PATH:-"None (will scan filesystem)"}"

python tools/detect_faces.py \
    --gpu_ids ${GPU_ARRAY[@]} \
    --video_dir ${ROOT_DIR}/frames \
    --video_list ${ROOT_DIR}/video_files.txt \
    --output_dir ${JSON_DIR}

echo "Detecting faces done"

python tools/crop_frames.py \
    --json_dir ${JSON_DIR} \
    --video_dir ${ROOT_DIR}/frames \
    --video_list ${ROOT_DIR}/video_files.txt \
    --num_workers 8 \
    --enlargement_factor 1.6 \
    --output_dir ${ROOT_DIR}/cropped_frames \
    --max_size 512 \
    --frame_workers 4

echo "Cropping frames done"

# Create array to store process IDs
pids=()

# Start preprocessing on each GPU
for ((i=0; i<$NUM_GPUS; i++)); do
    gpu_id=${GPU_ARRAY[$i]}
    rank=$i
    echo "Starting GPU $gpu_id (rank $rank)..."
    PYTHONPATH=./ CUDA_VISIBLE_DEVICES=$gpu_id python tools/extract_motion_latents_HDTF.py \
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
