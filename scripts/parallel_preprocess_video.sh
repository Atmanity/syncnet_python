#!/bin/bash

# Parallel preprocessing script for The Skin Deep dataset
# Usage: ./scripts/parallel_preprocess_video.sh [gpu_list] [dataset_name] [mode] [batch_size] [float_path]
# Example: ./scripts/parallel_preprocess_video.sh "3,4,5" "PsychologyIs" "listening" 128 "checkpoints/float.pth"
# Example: bash ./scripts/parallel_preprocess_video.sh 1,2,3 RAVDESS talking 128 checkpoints/float.pth
# Example: bash ./scripts/parallel_preprocess_video.sh 1,2,3 RealTalk listening 128 checkpoints/float.pth
# Example: bash ./scripts/parallel_preprocess_video.sh 1 PsychologyIs listening 32 checkpoints/lia-x.pt LIA_X
# Example: bash ./scripts/parallel_preprocess_video.sh 1 Hallo3 talking 32 checkpoints/lia-x.pt LIA_X /home/ysuh/code/float/video_list/Hallo3_talking_over_hyperiqa50.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 1,2,3 Seamless_v1 listening 32 checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth LIA_v3 Seamless_v1_listening_video_paths.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 1 Seamless_v3 listening 32 checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth LIA_v3 Seamless_v3_listening_video_paths.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 1 Seamless_v3_talking talking 32 checkpoints/latent_extractor_ft_lia_hdtf_ravdess_hallo3_vfhq_realtalk_amplifymehub_psychologyis.pth LIA_v3 Seamless_v3_talking_video_paths.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 1 RAVDESS talking 32 /mnt/667A81BA54BECACE/models/LIA/lia_v4.pth LIA_v4 videoe_list/RAVDESS_talking.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 1 HDTF talking 32 /mnt/667A81BA54BECACE/models/LIA/lia_v4.pth LIA_v4 video_list/HDTF_talking.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 0,1 Hallo3 talking 32 /mnt/667A81BA54BECACE/models/LIA/lia_v4.pth LIA_v4 video_list/Hallo3_talking.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 0,1 PsychologyIs listening 32 /mnt/667A81BA54BECACE/models/LIA/lia_v4.pth LIA_v4 video_list/PsychologyIs_listening.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 0,1 AmplifyMeHub listening 32 /mnt/667A81BA54BECACE/models/LIA/lia_v4.pth LIA_v4 video_list/AmplifyMeHub_listening.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 0,1 TheSkinDeep listening 32 /mnt/667A81BA54BECACE/models/LIA/lia_v4.pth LIA_v4 video_list/TheSkinDeep_listening.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 2,3 SeamlessV2 listening 32 /mnt/667A81BA54BECACE/models/LIA/lia_v4.pth LIA_v4 video_list/SeamlessV2_listening.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 2,3 RealTalk listening 32 /mnt/667A81BA54BECACE/models/LIA/lia_v4.pth LIA_v4 video_list/RealTalk_listening.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 0,1,2,3 Seamless_v3 listening 32 /mnt/667A81BA54BECACE/models/LIA/lia_v4.pth LIA_v4 video_list/Seamless_v3_listening.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 2,3 Interview_v2 listening 32 data/checkpoints/lia_v4.pth LIA_v4 video_list/Interview_v2_listening.txt
### motion transfer
# Example: bash ./scripts/parallel_preprocess_video.sh 0,1,2,3 Seamless_v3 listening 32 checkpoints/lia-x.pt LIA_X video_list/Seamless_v3_listening.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 0,1,2,3 phil_hellmuth listening 32 checkpoints/lia-x.pt LIA_X video_list/PhilHellmuth_listening_video_paths.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 0,1,2,3 all_no_smile listening 32 checkpoints/lia-x.pt LIA_X video_list/AllNoSmile_listening_video_paths.txt
# Example: bash ./scripts/parallel_preprocess_video.sh 0,1,2,3 SeamlessV3SmallToSamAltman listening 32 checkpoints/float.pth highres video_list/SeamlessV3SmallToSamAltman_listening.txt

# Example: bash ./scripts/parallel_preprocess_video.sh 0,1 Interview_v3 talking 32 checkpoints/float.pth highres video_list/Interview_v3_talking.txt

# Default values
GPU_LIST=${1:-"0,1,2,3"}
DATASET_NAME=${2:-"PsychologyIs"}
MODE=${3:-"listening"}
BATCH_SIZE=${4:-64}
LIA_PATH=${5:-"checkpoints/float.pth"}
LIA_VERSION=${6:-"highres"}
RELATIVE_VIDEO_LIST_FILE=${7:-"video_list/${DATASET_NAME}_${MODE}.txt"}

# Function to convert PascalCase to kebab-case
# pascal_to_kebab() {
#     echo "$1" | sed 's/\([A-Z]\)/-\1/g' | sed 's/^-//' | tr '[:upper:]' '[:lower:]'
# }
pascal_to_folder_name() {
    echo "$1" | sed 's/\([A-Z]\)/-\1/g' | sed 's/^-//' | tr '[:upper:]' '[:lower:]' | sed 's/-/_/g'
}

### A1
# if [ "$DATASET_NAME" == "PsychologyIs" ] || [ "$DATASET_NAME" == "AmplifyMeHub" ] || [ "$DATASET_NAME" == "TheSkinDeep" ] || [ "$DATASET_NAME" == "TheWellnessTheory" ]; then
#     DATASET_FOLDER_NAME=$(pascal_to_folder_name "$DATASET_NAME")
#     echo "High resolution version of $DATASET_NAME is not available yet"
#     exit 1
#     # DATASET_ROOT_DIR="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/${DATASET_FOLDER_NAME}"
# elif [ "$DATASET_NAME" == "HDTF" ]; then
#     DATASET_ROOT_DIR="/mnt/disk/video_data/HDTF/clipped_segments_cropped_highres"
# elif [ "$DATASET_NAME" == "RealTalk" ]; then
#     DATASET_ROOT_DIR="/mnt/disk/video_data/RealTalk/cropped_highres_2.5_cropagain"
# elif [ "$DATASET_NAME" == "Hallo3" ]; then
#     DATASET_ROOT_DIR="/mnt/disk/video_data/Hallo3/cropped_highres"
# elif [ "$DATASET_NAME" == "PhilHellmuth" ]; then
#     # DATASET_ROOT_DIR="/mnt/ext-hdd/video_data/clean_influencer_data/phil_interview_2_clean/"
#     DATASET_ROOT_DIR="/mnt/disk/video_data/influencers/PhilHellmuth/cropped_highres"
# elif [ "$DATASET_NAME" == "CatherineMccord" ]; then
#     DATASET_ROOT_DIR="/mnt/disk/video_data/influencers/CatherineMccord/cropped_highres"
# elif [ "$DATASET_NAME" == "ChloeTing" ]; then
#     DATASET_ROOT_DIR="/mnt/disk/video_data/influencers/ChloeTing/cropped_highres"
# elif [ "$DATASET_NAME" == "ChristiLukasiak" ]; then
#     DATASET_ROOT_DIR="/mnt/disk/video_data/influencers/ChristiLukasiak/cropped_highres"
# elif [ "$DATASET_NAME" == "GeorgiaHassarati" ]; then
#     DATASET_ROOT_DIR="/mnt/disk/video_data/influencers/GeorgiaHassarati/cropped_highres"
# elif [ "$DATASET_NAME" == "IsabelTimerman" ]; then
#     DATASET_ROOT_DIR="/mnt/disk/video_data/influencers/IsabelTimerman/cropped_highres"
# elif [ "$DATASET_NAME" == "JamieHess" ]; then
#     DATASET_ROOT_DIR="/mnt/disk/video_data/influencers/JamieHess/cropped_highres"
# elif [ "$DATASET_NAME" == "JessicaWeiss" ]; then
#     DATASET_ROOT_DIR="/mnt/disk/video_data/influencers/JessicaWeiss/cropped_highres"
# elif [ "$DATASET_NAME" == "phil_hellmuth" ]; then
#     DATASET_ROOT_DIR="/mnt/ext-hdd/video_data/clean_influencer_data/phil_interview_2_clean"
# elif [ "$DATASET_NAME" == "all_no_smile" ]; then
#     DATASET_ROOT_DIR="/mnt/ext-hdd/video_data/clean_influencer_data"
# elif [ "$DATASET_NAME" == "SeamlessV3SmallToSamAltman" ]; then
#     DATASET_ROOT_DIR="/home/ysuh/code/float/data/motion_transfer/SeamlessV3SmallListening/v1/SamAltman/"
# elif [ "$DATASET_NAME" == "Interview_v2" ]; then
#     DATASET_ROOT_DIR="/mnt/ext-hdd/video_data/preprocessed_data/"
# elif [ "$DATASET_NAME" == "Interview_v3" ]; then
#     DATASET_ROOT_DIR="/mnt/ext-hdd/video_data/preprocessed_data/"
# else
#     echo "Dataset $DATASET_NAME not available in A1"
# fi
### A2
# if [ "$DATASET_NAME" == "PsychologyIs" ] || [ "$DATASET_NAME" == "AmplifyMeHub" ] || [ "$DATASET_NAME" == "TheSkinDeep" ] || [ "$DATASET_NAME" == "TheWellnessTheory" ]; then
#     DATASET_ROOT_DIR="/data/$DATASET_NAME/cropped_highres"
# elif [ "$DATASET_NAME" == "RAVDESS" ]; then
#     DATASET_ROOT_DIR="/data/RAVDESS/cropped_highres_new"
# elif [ "$DATASET_NAME" == "RealTalk" ]; then
#     DATASET_ROOT_DIR="/mnt/wwn-0x5002538f34a0a7de/data/RealTalk/cropped_highres_2.5_cropagain/"
# elif [ "$DATASET_NAME" == "Seamless_v1" ]; then
#     DATASET_ROOT_DIR="/mnt/wwn-0x5002538f34a0a7de/data/Seamless/videos/"
# elif [ "$DATASET_NAME" == "Seamless_v3" ]; then
#     DATASET_ROOT_DIR="/data/Seamless/v3/"
# elif [ "$DATASET_NAME" == "Seamless_v3_talking" ]; then
#     DATASET_ROOT_DIR="/data/Seamless/v3_talking/"
# elif [ "$DATASET_NAME" == "phil_hellmuth" ]; then
#     DATASET_ROOT_DIR="/data/clean_influencer_data/phil_interview_2_clean/"
# elif [ "$DATASET_NAME" == "all_no_smile" ]; then
#     DATASET_ROOT_DIR="/data/clean_influencer_data"
# else
#     echo "Dataset $DATASET_NAME not available in A2"
# fi
### A4
if [ "$DATASET_NAME" == "PsychologyIs" ] || [ "$DATASET_NAME" == "AmplifyMeHub" ] || [ "$DATASET_NAME" == "TheSkinDeep" ] || [ "$DATASET_NAME" == "TheWellnessTheory" ]; then
    DATASET_ROOT_DIR="/mnt/667A81BA54BECACE/data/${DATASET_NAME}/cropped_highres/"
elif [ "$DATASET_NAME" == "Hallo3" ]; then
    DATASET_ROOT_DIR="/mnt/667A81BA54BECACE/data/Hallo3/cropped_highres/"
elif [ "$DATASET_NAME" == "RAVDESS" ]; then
    DATASET_ROOT_DIR="/mnt/667A81BA54BECACE/data/RAVDESS/cropped_highres_new/"
elif [ "$DATASET_NAME" == "HDTF" ]; then
    DATASET_ROOT_DIR="/mnt/667A81BA54BECACE/data/HDTF/clipped_segments_cropped_highres/"
elif [ "$DATASET_NAME" == "RealTalk" ]; then
    DATASET_ROOT_DIR="/mnt/667A81BA54BECACE/data/RealTalk/RealTalk/"
elif [ "$DATASET_NAME" == "SeamlessV2" ]; then
    DATASET_ROOT_DIR="/mnt/667A81BA54BECACE/data/Seamless/v2/segments/"
else
    echo "Dataset $DATASET_NAME not available in A2"
fi

mkdir -p "./data/latents_${LIA_VERSION}"
mkdir -p "./data/hdf5_${LIA_VERSION}"

LATENTS_PATH="./data/latents_${LIA_VERSION}/${DATASET_NAME}_${MODE}_latents.pth"
H5_PATH="./data/hdf5_${LIA_VERSION}/${DATASET_NAME}_${MODE}_preprocessed.h5"

# Parse GPU list into array
IFS=',' read -ra GPU_ARRAY <<< "$GPU_LIST"
NUM_GPUS=${#GPU_ARRAY[@]}

echo "Starting parallel preprocessing with $NUM_GPUS GPUs: ${GPU_ARRAY[*]}"
echo "Root directory: $DATASET_ROOT_DIR"
echo "Latents path: $LATENTS_PATH"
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
    --num_gpus $NUM_GPUS \
    --no_cleanup

echo "Parallel preprocessing and concatenation completed!"
echo "Final output saved to: $LATENTS_PATH"

### Need to copy scores files from the original dataset
# rsync -avR  cropped_highres_2.5/./*/scores/ cropped_highres_2.5_cropagain/

# Create final h5py dataset file from concatenated latents
echo "Creating h5py dataset file..."
if [ "$DATASET_NAME" == "RealTalk" ]; then
    python tools/prepare_video-dataset-with-speaking-scores.py \
        --root_dir "$DATASET_ROOT_DIR" \
        --video_list_file "$RELATIVE_VIDEO_LIST_FILE" \
        --r_s_path "$LATENTS_PATH" \
        --h5_path "$H5_PATH" \
        --fps 25 \
        --audio_sample_rate 16000
else
    python tools/prepare_video-dataset.py \
        --root_dir "$DATASET_ROOT_DIR" \
        --video_list_file "$RELATIVE_VIDEO_LIST_FILE" \
        --r_s_path "$LATENTS_PATH" \
        --h5_path "$H5_PATH" \
        --fps 25 \
        --audio_sample_rate 16000
fi

if [ $? -eq 0 ]; then
    echo "H5py dataset file created successfully"
else
    echo "Failed to create h5py dataset file"
    exit 1
fi
