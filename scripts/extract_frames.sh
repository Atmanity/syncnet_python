#!/bin/bash

# Extract frames from video files while preserving the original directory structure (PARALLEL VERSION)
# Usage: bash ./extract_frames.sh <video_dir> <output_dir> [num_jobs] [quality_mode] [resize]

# Examples:
# bash ./scripts/extract_frames.sh /path/to/videos /path/to/output 8 fast
# bash ./scripts/extract_frames.sh /path/to/videos /path/to/output 16 fastest  # For quick testing
# bash ./scripts/extract_frames.sh /path/to/videos /path/to/output 8 lossless  # Maximum quality
# bash ./scripts/extract_frames.sh /path/to/videos /path/to/output 8 lossless 512x512  # Maximum quality with 512x512 resize

# bash ./scripts/extract_frames.sh /mnt/wwn-0x5002538f34a0a7de/data/RAVDESS /mnt/wwn-0x5002538f34a0a7de/data/RAVDESS/cropped_highres_new_extracted 8 lossless 512x512  # Maximum quality with 512x512 resize

# Quality modes:
# - fastest: JPEG quality 8 (preview/testing) - ~10x faster than PNG
# - fast: JPEG quality 2 (high quality) - ~8x faster than PNG
# - balanced: JPEG quality 1 (maximum JPEG) - ~6x faster than PNG
# - quality: PNG with compression (lossless) - good balance
# - lossless: PNG uncompressed (maximum quality) - slowest

# Resize options:
# - none: Keep original resolution (default)
# - 512x512: Resize to 512x512 with high-quality lanczos scaling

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
# │   │   ├── 00001.png
# │   │   ├── 00002.png
# │   │   └── ...
# │   ├── video2_000.wav
# │   ├── video2_000/
# │   │   ├── 00001.png
# │   │   ├── 00002.png
# │   │   └── ...
# ├── WDA/
# │   ├── video1_000.wav
# │   ├── video1_000/
# └── WRA/

# Default arguments (can be overridden by command line)
VIDEO_DIR="${1:-/mnt/disk/video_data/HDTF/clipped_segments_cropped_highres}"
OUTPUT_DIR="${2:-/mnt/disk/video_data/HDTF/clipped_segments_cropped_highres_extracted}"
NUM_JOBS="${3:-auto}"  # auto, or specify number
QUALITY_MODE="${4:-lossless}"  # Options: fastest, fast, balanced, quality, lossless
RESIZE_OPTION="${5:-none}"  # Options: none, 512x512

# Auto-detect optimal worker count if not specified
if [ "$NUM_JOBS" = "auto" ]; then
    CPU_CORES=$(nproc)
    case "$QUALITY_MODE" in
        "fastest"|"fast")
            # JPEG modes are I/O bound, can use more workers
            NUM_JOBS=$((CPU_CORES * 3 / 2))  # 1.5x cores
            ;;
        "balanced")
            # Balanced mode
            NUM_JOBS=$CPU_CORES
            ;;
        "quality"|"lossless")
            # PNG modes are more CPU intensive
            NUM_JOBS=$((CPU_CORES * 3 / 4))  # 0.75x cores
            ;;
    esac
    echo "Auto-detected optimal workers: $NUM_JOBS (based on $CPU_CORES cores and $QUALITY_MODE mode)"
fi

# Parameters
FPS=25
AUDIO_SAMPLE_RATE=16000

# Resize configuration
case "$RESIZE_OPTION" in
    "none")
        RESIZE_FILTER=""
        echo "Resize: NONE - keeping original resolution"
        ;;
    "512x512")
        # Use lanczos scaling for highest quality resize
        RESIZE_FILTER=",scale=512:512:flags=lanczos"
        echo "Resize: 512x512 - resizing all frames to 512x512 with lanczos scaling"
        ;;
    *)
        echo "Invalid resize option: $RESIZE_OPTION"
        echo "Available options: none, 512x512"
        exit 1
        ;;
esac

# Quality/Speed configurations
case "$QUALITY_MODE" in
    "fastest")
        # Fastest extraction - JPEG with low quality for preview/testing
        FRAME_EXT="jpg"
        FRAME_OPTS="-q:v 8 -pix_fmt yuvj420p"
        echo "Mode: FASTEST - JPEG quality 8 (preview quality)"
        ;;
    "fast")
        # Fast extraction - JPEG with good quality
        FRAME_EXT="jpg"
        FRAME_OPTS="-q:v 2 -pix_fmt yuvj420p"
        echo "Mode: FAST - JPEG quality 2 (high quality)"
        ;;
    "balanced")
        # Balanced - JPEG with highest quality
        FRAME_EXT="jpg"
        FRAME_OPTS="-q:v 1 -pix_fmt yuvj444p"
        echo "Mode: BALANCED - JPEG quality 1 (maximum JPEG quality)"
        ;;
    "quality")
        # High quality - PNG with compression
        FRAME_EXT="png"
        FRAME_OPTS="-compression_level 6 -pix_fmt rgb24"
        echo "Mode: QUALITY - PNG with compression"
        ;;
    "lossless")
        # Maximum quality - PNG without compression (slowest)
        FRAME_EXT="png"
        FRAME_OPTS="-compression_level 0 -pix_fmt rgb24"
        echo "Mode: LOSSLESS - Uncompressed PNG (slowest)"
        ;;
    *)
        echo "Invalid quality mode: $QUALITY_MODE"
        echo "Available modes: fastest, fast, balanced, quality, lossless"
        exit 1
        ;;
esac

# Create temporary files for tracking progress
TEMP_DIR=$(mktemp -d)
PROCESSED_COUNT_FILE="$TEMP_DIR/processed"
FAILED_COUNT_FILE="$TEMP_DIR/failed"
echo "0" > "$PROCESSED_COUNT_FILE"
echo "0" > "$FAILED_COUNT_FILE"

# Cleanup function
cleanup() {
    rm -rf "$TEMP_DIR"
}
trap cleanup EXIT

echo "Starting PARALLEL frame and audio extraction..."
echo "Input directory: $VIDEO_DIR"
echo "Output directory: $OUTPUT_DIR"
echo "Parallel jobs: $NUM_JOBS"
echo "Quality mode: $QUALITY_MODE (${FRAME_EXT} format)"
echo "Resize option: $RESIZE_OPTION"
echo "FPS: $FPS"
echo "Audio sample rate: $AUDIO_SAMPLE_RATE Hz"
echo ""
echo "💡 PERFORMANCE TIPS:"
echo "   - Monitor CPU: htop"
echo "   - Monitor I/O: iostat -x 1"
echo "   - If CPU < 80%: increase workers"
echo "   - If I/O wait high: decrease workers"
echo "   - Your system can likely handle 32-72 workers"
echo "----------------------------------------"

# Check if GNU parallel is available
if ! command -v parallel &> /dev/null; then
    echo "Error: GNU parallel is not installed. Please install it first:"
    echo "  Ubuntu/Debian: sudo apt-get install parallel"
    echo "  CentOS/RHEL: sudo yum install parallel"
    echo "  macOS: brew install parallel"
    exit 1
fi

# Check if input directory exists
if [ ! -d "$VIDEO_DIR" ]; then
    echo "Error: Input directory $VIDEO_DIR does not exist!"
    exit 1
fi

# Create output directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

# Function to process a single video file
process_video() {
    local video_file="$1"
    local video_dir_base="$2"
    local output_dir_base="$3"
    local fps="$4"
    local audio_sample_rate="$5"
    local processed_count_file="$6"
    local failed_count_file="$7"

    # Get relative path from VIDEO_DIR
    local rel_path="${video_file#$video_dir_base/}"

    # Get directory and filename without extension
    local video_dir=$(dirname "$rel_path")
    local video_name=$(basename "$rel_path" .mp4)

    # Create corresponding paths in output directory
    local output_subdir="$output_dir_base/$video_dir"
    local frame_output_dir="$output_subdir/$video_name"
    local audio_output_path="$output_subdir/${video_name}.wav"

    # Progress indicator
    local current_processed=$(flock "$processed_count_file" sh -c 'count=$(cat "$1"); echo $((count + 1)) > "$1"; echo $count' "$processed_count_file")

    echo "[Job $$] Processing: $rel_path ($current_processed/???)"

    # Check if file actually exists
    if [ ! -f "$video_file" ]; then
        echo "[Job $$] ERROR: Video file does not exist: '$video_file'"
        flock "$failed_count_file" sh -c 'count=$(cat "$1"); echo $((count + 1)) > "$1"' "$failed_count_file"
        return 1
    fi

    # Create output directories
    mkdir -p "$frame_output_dir"
    mkdir -p "$output_subdir"

    local frame_success=true
    local audio_success=true

    # Check if frames already exist (skip if already processed)
    if [ -d "$frame_output_dir" ] && [ "$(ls -A "$frame_output_dir" 2>/dev/null | wc -l)" -gt 0 ]; then
        echo "[Job $$]   Frames already exist, skipping frame extraction..."
    else
        echo "[Job $$]   Extracting frames at ${fps} fps..."
        # Extract frames at specified fps with 5-digit zero-padded naming
        # Use dynamic extension and quality settings with highest quality preset
        if ffmpeg -i "${video_file}" -vf "fps=${fps}${RESIZE_FILTER}" -vsync 0 ${FRAME_OPTS} -threads 1 -preset veryslow "${frame_output_dir}/%05d.${FRAME_EXT}" -loglevel error -y; then
            local frame_count=$(ls -1 "$frame_output_dir"/*.${FRAME_EXT} 2>/dev/null | wc -l)
            echo "[Job $$]     Extracted $frame_count frames"
        else
            echo "[Job $$]     Error: Failed to extract frames from $video_file"
            frame_success=false
        fi
    fi

    # Check if audio already exists (skip if already processed)
    if [ -f "$audio_output_path" ]; then
        echo "[Job $$]   Audio already exists, skipping audio extraction..."
    else
        echo "[Job $$]   Extracting audio at ${audio_sample_rate} Hz..."
        # Extract audio at specified sample rate
        if ffmpeg -i "$video_file" -vn -acodec pcm_s16le -ar "$audio_sample_rate" -ac 1 "$audio_output_path" -loglevel error -y; then
            local audio_duration=$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "$audio_output_path" 2>/dev/null)
            echo "[Job $$]     Extracted audio (duration: ${audio_duration}s)"
        else
            echo "[Job $$]     Error: Failed to extract audio from $video_file"
            audio_success=false
        fi
    fi

    if [ "$frame_success" = false ] || [ "$audio_success" = false ]; then
        flock "$failed_count_file" sh -c 'count=$(cat "$1"); echo $((count + 1)) > "$1"' "$failed_count_file"
        echo "[Job $$]   FAILED: $rel_path"
        return 1
    else
        echo "[Job $$]   COMPLETED: $rel_path"
        return 0
    fi
}

# Export the function and variables so parallel can use them
export -f process_video
export VIDEO_DIR OUTPUT_DIR FPS AUDIO_SAMPLE_RATE PROCESSED_COUNT_FILE FAILED_COUNT_FILE FRAME_EXT FRAME_OPTS RESIZE_FILTER

# Find all mp4 files recursively
echo "Scanning for mp4 files..."
mapfile -t -d '' video_files < <(find "$VIDEO_DIR" -name "*.mp4" -print0)
total_videos=${#video_files[@]}

echo "Found $total_videos mp4 files to process"
echo "----------------------------------------"

if [ $total_videos -eq 0 ]; then
    echo "No mp4 files found in $VIDEO_DIR"
    exit 0
fi

# Start timer
start_time=$(date +%s)

# Process videos in parallel using GNU parallel
printf '%s\n' "${video_files[@]}" | \
parallel -j "$NUM_JOBS" --progress --eta process_video {} "$VIDEO_DIR" "$OUTPUT_DIR" "$FPS" "$AUDIO_SAMPLE_RATE" "$PROCESSED_COUNT_FILE" "$FAILED_COUNT_FILE"

# End timer
end_time=$(date +%s)
duration=$((end_time - start_time))

# Read final counts
processed_videos=$(cat "$PROCESSED_COUNT_FILE")
failed_videos=$(cat "$FAILED_COUNT_FILE")

echo "----------------------------------------"
echo "Extraction completed!"
echo "Total videos: $total_videos"
echo "Successfully processed: $processed_videos"
echo "Failed: $failed_videos"
echo "Time taken: ${duration} seconds"
echo "Average time per video: $(( total_videos > 0 ? duration * 1000 / total_videos : 0 )) ms"

if [ $failed_videos -eq 0 ]; then
    echo "All videos processed successfully!"
    exit 0
else
    echo "Some videos failed to process. Check the output above for details."
    exit 1
fi
