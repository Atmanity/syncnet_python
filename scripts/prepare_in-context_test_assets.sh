#!/bin/bash
# 
# Prepare in-context test assets
# Usage: ./scripts/prepare_in-context_test_assets.sh <video_path>
# Example: ./scripts/prepare_in-context_test_assets.sh "data/in-context/test_assets/chloe_puckering_lip.mp4"

if [ $# -ne 1 ]; then
    echo "Error: Exactly one argument required"
    echo "Usage: $0 <video_path>"
    exit 1
fi

video_path=$1

video_root=$(dirname "$video_path")
video_name=$(basename "$video_path" .mp4)

# Write a temporary text file with the video path
echo "${video_name}.mp4" > tmp.txt

# Extract the motion latents
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=./ python tools/extract_motion_latents_video.py \
    --root_dir $video_root \
    --video_list_file tmp.txt \
    --output_path "${video_root}/${video_name}.pth"

mv "${video_root}/${video_name}_rank0.pth" "${video_root}/${video_name}.pth"

echo "Extracted motion latents successfully"
echo "Motion latents saved to: ${video_root}/${video_name}.pth"

# Extract wav file from the video and increase volume
ffmpeg -i "${video_path}" -filter:a "volume=10dB" "${video_root}/${video_name}.wav"

echo "Extracted wav file successfully"
echo "Wav file saved to: ${video_root}/${video_name}.wav"
