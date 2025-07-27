#!/bin/bash

GPU_IDS="1 2 3"
N_FRAMES=5

# Define datasets configuration
declare -A DATASETS
DATASETS["theskindeepnew"]="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/the_skin_deep/ TheSkinDeep ./detections_json_theskindeep_for_filtering"
DATASETS["psychology-is"]="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/psychology_is PsychologyIs ./detections_json_psychology-is_for_filtering"
DATASETS["amplify-me-hub"]="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/amplify_me_hub AmplifyMeHub ./detections_json_amplify-me-hub_for_filtering"
DATASETS["thewellnesstheory"]="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/youtube/the_wellness_theory TheWellnessTheory ./detections_json_the-wellness-theory_for_filtering"
DATASETS["phil-hellmuth"]="/mnt/ad6b38c5-ac65-46ee-a3e5-b50cb369797d/data/influencer/phil_hellmuth/processed/clean_cropped/phil_hellmuth_clean/ PhilHellmuth ./detections_json_phil-hellmuth_for_filtering"

# DATASETS["theskindeepnew"]="/mnt/wd1/data/youtube_zikai_relink/the_skin_deep TheSkinDeep ./detections_json_the-skin-deep_for_filtering"
# DATASETS["psychology-is"]="/mnt/wd1/data/youtube_zikai_relink/psychology_is PsychologyIs ./detections_json_psychology-is_for_filtering"
# DATASETS["amplify-me-hub"]="/mnt/wd1/data/youtube_zikai_relink/amplify_me_hub AmplifyMeHub ./detections_json_amplify-me-hub_for_filtering"
# DATASETS["thewellnesstheory"]="/mnt/wd1/data/youtube_zikai_relink/the_wellness_theory TheWellnessTheory ./detections_json_the-wellness-theory_for_filtering"

# Define video types
VIDEO_TYPES=("listening" "talking")

# Loop through all datasets and video types
for dataset_key in "${!DATASETS[@]}"; do
    # Parse dataset configuration
    read -r VIDEO_DIR PREFIX OUTPUT_DIR <<< "${DATASETS[$dataset_key]}"

    echo "Processing dataset: $dataset_key"
    echo "Video directory: $VIDEO_DIR"
    echo "Output directory: $OUTPUT_DIR"

    for video_type in "${VIDEO_TYPES[@]}"; do
        VIDEO_LIST="${PREFIX}_${video_type}_video_paths.txt"

        echo "Processing $video_type videos with list: $VIDEO_LIST"

        python tools/detect_landmarks_for_filtering_video.py \
            --gpu_ids $GPU_IDS \
            --video_dir $VIDEO_DIR \
            --video_list $VIDEO_LIST \
            --output_dir $OUTPUT_DIR \
            --n_frame_per_video $N_FRAMES

        echo "Completed processing $video_type videos for $dataset_key"
        echo "---"
    done

    echo "Finished dataset: $dataset_key"
    echo "======================================="
done

echo "All datasets processed!"
