#!/bin/bash
# 
# Prepare influencer ref motion latents
# Usage: ./scripts/prepare_influencer_ref_motion_latents.sh [gpu_list] [mode] [batch_size] [lia_path] [lia_version] [video_root_dir] [relative_video_list_file]
# Example: ./scripts/prepare_influencer_ref_motion_latents.sh "1" "listening" 64 "checkpoints/float.pth" "highres" "data/video-dataset" "video_list/PsychologyIs_listening.txt"
#
# Prepare video list file
# Example: cd /home/ysuh/code/float_mingi/influencer_reference_videos_v2/; ls -1 */*/*.mp4 > /home/ysuh/code/float/video_list/influencer_reference_videos_v2.txt

# Default values
GPU_LIST=${1:-"0,1"}
LIA_PATH=${2:-"checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth"}
LIA_VERSION=${3:-"LIA_v3"}
VIDEO_ROOT_DIR=${4:-"/home/ysuh/code/float_mingi/influencer_reference_videos_v2/"}
RELATIVE_VIDEO_LIST_FILE=${5:-"video_list/influencer_reference_videos_v2.txt"}
BATCH_SIZE=32

LATENTS_PATH="./data/latents_${LIA_VERSION}/influencer_reference_videos_v2_latents.pth"
SAVE_PATH="./data/influencers/influencer_reference_videos_v2.pth"
mkdir -p $(dirname $SAVE_PATH)

# Parse GPU list into array
IFS=',' read -ra GPU_ARRAY <<< "$GPU_LIST"
NUM_GPUS=${#GPU_ARRAY[@]}

echo "Starting parallel preprocessing with $NUM_GPUS GPUs: ${GPU_ARRAY[*]}"
echo "Root directory: $VIDEO_ROOT_DIR"
echo "Latents path: $LATENTS_PATH"
echo "Batch size: $BATCH_SIZE"
echo "LIA path: $LIA_PATH"
echo "LIA version: $LIA_VERSION"
echo "Relative video list file: $RELATIVE_VIDEO_LIST_FILE"

# # Create array to store process IDs
# pids=()

# # Start preprocessing on each specified GPU
# for ((i=0; i<$NUM_GPUS; i++)); do
#     gpu_id=${GPU_ARRAY[$i]}
#     rank=$i
#     echo "Starting GPU $gpu_id (rank $rank)..."
#     PYTHONPATH=./ CUDA_VISIBLE_DEVICES=$gpu_id python tools/extract_motion_latents_video.py \
#         --rank $rank \
#         --world_size $NUM_GPUS \
#         --root_dir "${VIDEO_ROOT_DIR}" \
#         --video_list_file "${RELATIVE_VIDEO_LIST_FILE}" \
#         --output_path "$LATENTS_PATH" \
#         --batch_size $BATCH_SIZE \
#         --lia_path "$LIA_PATH" \
#         --lia_version "$LIA_VERSION" &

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
#     --output_name "$LATENTS_PATH" \
#     --num_gpus $NUM_GPUS

# echo "Parallel preprocessing and concatenation completed!"
# echo "Final output saved to: $LATENTS_PATH"

# Create final h5py dataset file from concatenated latents
python tools/save_video_motion_latents.py \
    --root_dir "$VIDEO_ROOT_DIR" \
    --video_list_file "$RELATIVE_VIDEO_LIST_FILE" \
    --r_s_path "$LATENTS_PATH" \
    --save_path "$SAVE_PATH"

echo "Influencer reference videos motion latents prepared successfully"
echo "Final output saved to: $SAVE_PATH"