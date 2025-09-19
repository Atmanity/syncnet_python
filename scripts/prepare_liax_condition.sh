# Default values
GPU_LIST=${1:-"0,1,2,3"}
DATASET_ROOT_DIR="/home/ysuh/code/float_mingi/influencer_reference_videos_v2"
LIA_VERSION="LIA_X"
BATCH_SIZE=8 # 8 in a1.
LIA_PATH="checkpoints/lia-x.pt"
INFLUENCER_LIST=(
    "CatherineMccord"
    "ChloeTing"
    "ChristiLukasiak"
    "GeorgiaHassarati"
    "IsabelTierman"
    "JamieHess"
    "JessicaWeiss"
    "PhilHellmuth"
    "EyebrowsMan"
)
MODE_LIST=(
    "listening"
    "talking"
)

### Create video list file
for influencer in "${INFLUENCER_LIST[@]}"; do
    for mode in "${MODE_LIST[@]}"; do
        echo "Influencer: $influencer, Mode: $mode"
        if [ "$mode" == "talking" ] && [ "$influencer" == "EyebrowsMan" ]; then
            continue
        fi
        echo "Creating video list file for $influencer in $mode"
        RELATIVE_VIDEO_LIST_FILE="${DATASET_ROOT_DIR}/video_list/${mode}/${influencer}.txt"
        echo "Video list file: $RELATIVE_VIDEO_LIST_FILE"
        mkdir -p $(dirname $RELATIVE_VIDEO_LIST_FILE)
        ls -1 ${DATASET_ROOT_DIR}/${mode}/${influencer}/*.mp4 > $RELATIVE_VIDEO_LIST_FILE
    done
done

# Parse GPU list into array
IFS=',' read -ra GPU_ARRAY <<< "$GPU_LIST"
NUM_GPUS=${#GPU_ARRAY[@]}

echo "Starting parallel preprocessing with $NUM_GPUS GPUs: ${GPU_ARRAY[*]}"
echo "Root directory: $DATASET_ROOT_DIR"
echo "Batch size: $BATCH_SIZE"

for influencer in "${INFLUENCER_LIST[@]}"; do
    for mode in "${MODE_LIST[@]}"; do
        echo "Influencer: $influencer, Mode: $mode"
        RELATIVE_VIDEO_LIST_FILE="${DATASET_ROOT_DIR}/video_list/${mode}/${influencer}.txt"
        LATENTS_PATH="${DATASET_ROOT_DIR}/latents_${LIA_VERSION}/${mode}/${influencer}_latents.pth"
        mkdir -p $(dirname $LATENTS_PATH)

        echo "Latents path: $LATENTS_PATH"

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
                --root_dir "${DATASET_ROOT_DIR}" \
                --video_list_file "${RELATIVE_VIDEO_LIST_FILE}" \
                --output_path "$LATENTS_PATH" \
                --batch_size $BATCH_SIZE \
                --lia_path "$LIA_PATH" \
                --lia_version "$LIA_VERSION" &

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
            --output_name "$LATENTS_PATH" \
            --num_gpus $NUM_GPUS

        echo "Parallel preprocessing and concatenation completed!"
        echo "Final output saved to: $LATENTS_PATH"
    done
done
