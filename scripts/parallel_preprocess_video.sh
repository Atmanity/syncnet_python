#!/bin/bash

# Parallel preprocessing script for The Skin Deep dataset
# Usage: ./scripts/parallel_preprocess_video.sh [gpu_list] [dataset_name] [mode] [batch_size] [float_path] [video_list_file]
# Example: ./scripts/parallel_preprocess_video.sh "3,4,5" "PsychologyIs" "listening" 128 "/home/ysuh/code/float/PsychologyIs_video_paths_listening.txt" "checkpoints/float.pth"

# Default values
GPU_LIST=${1:-"0,1,2,3"}
DATASET_NAME=${2:-"PsychologyIs"}
MODE=${3:-"listening"}
BATCH_SIZE=${4:-64}
FLOAT_PATH=${5:-"checkpoints/float.pth"}
if [ "$MODE" == "listening" ]; then
    RELATIVE_VIDEO_LIST_FILE=${6:-"/home/ysuh/code/float/${DATASET_NAME}_listening_video_paths.txt"}
elif [ "$MODE" == "talking" ]; then
    RELATIVE_VIDEO_LIST_FILE=${6:-"/home/ysuh/code/float/${DATASET_NAME}_talking_video_paths.txt"}
else
    echo "Invalid mode: $MODE"
    exit 1
fi

# Function to convert PascalCase to kebab-case
pascal_to_kebab() {
    echo "$1" | sed 's/\([A-Z]\)/-\1/g' | sed 's/^-//' | tr '[:upper:]' '[:lower:]'
}
pascal_to_folder_name() {
    echo "$1" | sed 's/\([A-Z]\)/-\1/g' | sed 's/^-//' | tr '[:upper:]' '[:lower:]' | sed 's/-/_/g'
}

# Convert dataset name to kebab-case for file names
DATASET_KEBAB=$(pascal_to_kebab "$DATASET_NAME")
DATASET_KEBAB=${DATASET_KEBAB}_${MODE}
DATASET_FOLDER_NAME=$(pascal_to_folder_name "$DATASET_NAME")

OUTPUT_NAME="${DATASET_KEBAB}_latents.pth"
# A1
ROOT_DIR="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/${DATASET_FOLDER_NAME}"
# A2
ROOT_DIR="/mnt/wd1/data/youtube/${DATASET_FOLDER_NAME}/processed"
# ROOT_DIR="/mnt/wwn-0x5002538f34a0a7de/data/RealTalk/cropped_2p5xlarge_cropagain/"


# Parse GPU list into array
IFS=',' read -ra GPU_ARRAY <<< "$GPU_LIST"
NUM_GPUS=${#GPU_ARRAY[@]}

echo "Starting parallel preprocessing with $NUM_GPUS GPUs: ${GPU_ARRAY[*]}"
echo "Root directory: $ROOT_DIR"
echo "Output name: $OUTPUT_NAME"
echo "Batch size: $BATCH_SIZE"

# Create array to store process IDs
pids=()

# Start preprocessing on each specified GPU
for ((i=0; i<$NUM_GPUS; i++)); do
    gpu_id=${GPU_ARRAY[$i]}
    rank=$i
    echo "Starting GPU $gpu_id (rank $rank)..."
    PYTHONPATH=./ CUDA_VISIBLE_DEVICES=$gpu_id python tools/extract_motion_latents_video.py \
        --rank $rank \
        --world_size $NUM_GPUS \
        --root_dir "${ROOT_DIR}" \
        --video_list_file "${RELATIVE_VIDEO_LIST_FILE}" \
        --output_path "$OUTPUT_NAME" \
        --batch_size $BATCH_SIZE \
        --float_path "$FLOAT_PATH" &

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
# python tools/prepare_video-dataset-with-speaking-scores.py \
python tools/prepare_video-dataset.py \
    --root_dir "$ROOT_DIR" \
    --video_list_file "$RELATIVE_VIDEO_LIST_FILE" \
    --r_s_path "$OUTPUT_NAME" \
    --h5_path "./data/${DATASET_KEBAB}_preprocessed.h5" \
    --fps 25 \
    --audio_sample_rate 16000

if [ $? -eq 0 ]; then
    echo "H5py dataset file created successfully"
else
    echo "Failed to create h5py dataset file"
    exit 1
fi
