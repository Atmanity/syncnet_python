#!/bin/bash

# Default values
GPU_LIST=${1:-"6"}
DATASET_NAME=${2:-"Interview_v3"}  # HDTF, RAVDESS, Hallo3_hq, Hallo3, Interview_v3
BATCH_SIZE=${3:-300}
RESIZE_H=${4:-512}
RESIZE_W=${5:-512}
RELATIVE_VIDEO_LIST_FILE=${6:-"video_paths/${DATASET_NAME}_talking_video_paths.txt"}


if [ "$DATASET_NAME" == "HDTF" ]; then
    # a1
    # DATASET_ROOT_DIR="/mnt/disk/video_data/HDTF/clipped_segments_cropped_highres"
    # a4
    DATASET_ROOT_DIR="/mnt/667A81BA54BECACE/data/HDTF/clipped_segments_cropped_highres"
elif [ "$DATASET_NAME" == "RAVDESS" ]; then
    # a1
    # DATASET_ROOT_DIR="/mnt/disk/video_data/RAVDESS/cropped_highres_new/"
    # a4
    DATASET_ROOT_DIR="/mnt/667A81BA54BECACE/data/RAVDESS/cropped_highres_new/"
elif [ "$DATASET_NAME" == "Hallo3_hq" ]; then
    # a1
    # DATASET_ROOT_DIR="/mnt/disk/video_data/Hallo3/cropped_highres"
    # a4
    DATASET_ROOT_DIR="/mnt/667A81BA54BECACE/data/Hallo3/cropped_highres"
elif [ "$DATASET_NAME" == "Hallo3" ]; then
    # a1
    # DATASET_ROOT_DIR="/mnt/disk/video_data/Hallo3/cropped_highres"
    # a4
    DATASET_ROOT_DIR="/mnt/667A81BA54BECACE/data/Hallo3/cropped_highres"
elif [ "$DATASET_NAME" == "Interview_v3" ]; then
    # a1
    DATASET_ROOT_DIR="/mnt/ext-hdd/video_data/preprocessed_data"
else
    echo "Dataset $DATASET_NAME not available."
fi


mkdir -p ./features
LATENTS_PATH="./features/${DATASET_NAME}_3d_features_${RESIZE_H}x${RESIZE_W}.pth"

mkdir -p ./hdf5_highres
H5_PATH="./hdf5_highres/${DATASET_NAME}_3d_features_${RESIZE_H}x${RESIZE_W}.h5"


# Parse GPU list into array
IFS=',' read -ra GPU_ARRAY <<< "$GPU_LIST"
NUM_GPUS=${#GPU_ARRAY[@]}


### For debugging ###
# CUDA_VISIBLE_DEVICES=6 python generate_video_dataset_landmarks.py \
#         --rank 0 \
#         --world_size 1 \
#         --root_dir "${DATASET_ROOT_DIR}" \
#         --video_dataset_name "${DATASET_NAME}" \
#         --video_list_file "${RELATIVE_VIDEO_LIST_FILE}" \
#         --output_path "$LATENTS_PATH" \
#         --resize_height $RESIZE_H \
#         --resize_width $RESIZE_W \
#         --batch_size $BATCH_SIZE \
#         --checkpoint pretrained_models/SMIRK_em1.pt

# Create array to store process IDs
pids=()

# Start preprocessing on each GPU
for ((i=0; i<$NUM_GPUS; i++)); do
    gpu_id=${GPU_ARRAY[$i]}
    rank=$i
    echo "Starting GPU $gpu_id (rank $rank)..."
    CUDA_VISIBLE_DEVICES=$gpu_id python generate_video_dataset_landmarks.py \
        --rank $rank \
        --world_size $NUM_GPUS \
        --root_dir "${DATASET_ROOT_DIR}" \
        --video_dataset_name "${DATASET_NAME}" \
        --video_list_file "${RELATIVE_VIDEO_LIST_FILE}" \
        --output_path "$LATENTS_PATH" \
        --resize_height $RESIZE_H \
        --resize_width $RESIZE_W \
        --batch_size $BATCH_SIZE \
        --checkpoint pretrained_models/SMIRK_em1.pt &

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

echo "All preprocessing completed. Concatenating results and saving to HDF5 file..."

# Concatenate the results and save to HDF5 file
python prepare_video_dataset.py \
    --root_dir "${DATASET_ROOT_DIR}" \
    --video_dataset_name "${DATASET_NAME}" \
    --video_list_file "${RELATIVE_VIDEO_LIST_FILE}" \
    --feature_path "$LATENTS_PATH" \
    --hdf5_path "$H5_PATH" \
    --num_gpus $NUM_GPUS

echo "Done! Final output saved to: $H5_PATH"