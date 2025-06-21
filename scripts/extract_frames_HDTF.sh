#!/bin/bash

# Extract frames from video files while preserving the original directory structure
# Usage: bash ./extract_frames.sh <video_dir> <output_dir>

# Example: bash ./scripts/extract_frames_HDTF.sh /mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments_cropped /mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments_cropped_extracted_new

# Input directory structure:
# root_dir/
# ├── RD/
# │   ├── video1_000.mp4
# │   ├── video2_000.mp4
# │   └── ...
# ├── WDA/
# │   ├── video1_000.mp4
# │   ├── ...
# └── WRA/
# │   └── ...
# └── ...
#
# Output directory structure:
# root_dir/
# ├── RD/
# │   ├── video1_000.wav
# │   ├── video1_000/
# │   │   ├── 00001.jpg
# │   │   ├── 00002.jpg
# │   │   └── ...
# │   ├── video2_000.wav
# │   ├── video2_000/
# │   │   ├── 00001.jpg
# │   │   ├── 00002.jpg
# │   │   └── ...
# ├── WDA/
# │   ├── video1_000.wav
# │   ├── video1_000/
# └── WRA/

# Default arguments (can be overridden by command line)
VIDEO_DIR="${1:-/mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments_cropped}"
OUTPUT_DIR="${2:-/mnt/wwn-0x5002538f34a0a7de/data/HDTF/clipped_segments_cropped_extracted}"

# Parameters
FPS=25
AUDIO_SAMPLE_RATE=16000

echo "Starting frame and audio extraction..."
echo "Input directory: $VIDEO_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "FPS: $FPS"
echo "Audio sample rate: $AUDIO_SAMPLE_RATE Hz"
echo "----------------------------------------"

# Check if input directory exists
if [ ! -d "$VIDEO_DIR" ]; then
    echo "Error: Input directory $VIDEO_DIR does not exist!"
    exit 1
fi

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

# Initialize counters
total_videos=0
processed_videos=0
failed_videos=0

# Find all mp4 files recursively and store in array
echo "Scanning for mp4 files..."
mapfile -t -d '' video_files < <(find "$VIDEO_DIR" -name "*.mp4" -print0)
total_videos=${#video_files[@]}

echo "Found $total_videos mp4 files to process"
echo "----------------------------------------"

# Process each mp4 file
for video_file in "${video_files[@]}"; do
    # Get relative path from VIDEO_DIR
    rel_path="${video_file#$VIDEO_DIR/}"

    # Get directory and filename without extension
    video_dir=$(dirname "$rel_path")
    video_name=$(basename "$rel_path" .mp4)

    # Create corresponding paths in output directory
    output_subdir="$OUTPUT_DIR/$video_dir"
    frame_output_dir="$output_subdir/$video_name"
    audio_output_path="$output_subdir/${video_name}.wav"

    echo "Processing: $rel_path"
    echo "Full video_file path: '$video_file'"
    echo "VIDEO_DIR: '$VIDEO_DIR'"
    echo "rel_path: '$rel_path'"
    echo "video_dir: '$video_dir'"
    echo "video_name: '$video_name'"
    echo "output_subdir: '$output_subdir'"
    echo "frame_output_dir: '$frame_output_dir'"
    echo "audio_output_path: '$audio_output_path'"
    echo "----------------------------------------"

    # Check if file actually exists
    if [ ! -f "$video_file" ]; then
        echo "ERROR: Video file does not exist: '$video_file'"
        failed_videos=$((failed_videos + 1))
        continue
    fi

    # Create output directories
    mkdir -p "$frame_output_dir"
    mkdir -p "$output_subdir"

    # Check if frames already exist (skip if already processed)
    if [ -d "$frame_output_dir" ] && [ "$(ls -A "$frame_output_dir" 2>/dev/null | wc -l)" -gt 0 ]; then
        echo "  Frames already exist, skipping frame extraction..."
    else
        echo "  Extracting frames at ${FPS} fps in best possible resolution..."
        # Extract frames at specified fps with 5-digit zero-padded naming
        # -r: set frame rate, -q:v 1: highest quality JPEG (1-31 scale, 1 is best)
        # No scaling applied to preserve original resolution
        if ffmpeg -i "${video_file}" -vf fps="${FPS}" -vsync 0 -q:v 1 "${frame_output_dir}/%05d.jpg" -loglevel error -y; then
            frame_count=$(ls -1 "$frame_output_dir"/*.jpg 2>/dev/null | wc -l)
            echo "    Extracted $frame_count frames"
        else
            echo "    Error: Failed to extract frames from $video_file"
            failed_videos=$((failed_videos + 1))
            continue
        fi
    fi

    # Check if audio already exists (skip if already processed)
    if [ -f "$audio_output_path" ]; then
        echo "  Audio already exists, skipping audio extraction..."
    else
        echo "  Extracting audio at ${AUDIO_SAMPLE_RATE} Hz..."
        # Extract audio at specified sample rate
        if ffmpeg -i "$video_file" -vn -acodec pcm_s16le -ar "$AUDIO_SAMPLE_RATE" -ac 1 "$audio_output_path" -loglevel error -y; then
            audio_duration=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$audio_output_path" 2>/dev/null)
            echo "    Extracted audio (duration: ${audio_duration}s)"
        else
            echo "    Error: Failed to extract audio from $video_file"
            failed_videos=$((failed_videos + 1))
            continue
        fi
    fi

    processed_videos=$((processed_videos + 1))
    echo "  Completed ($processed_videos/$total_videos)"
    echo ""

done

echo "----------------------------------------"
echo "Extraction completed!"
echo "Total videos: $total_videos"
echo "Successfully processed: $processed_videos"
echo "Failed: $failed_videos"

if [ $failed_videos -eq 0 ]; then
    echo "All videos processed successfully!"
    exit 0
else
    echo "Some videos failed to process. Check the output above for details."
    exit 1
fi
