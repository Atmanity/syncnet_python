#!/bin/bash
set -e

# Usage: bash scripts/eval/extract_missing_latents_features.sh <data_root> <eval_root> <comb_csv> <gpu_id>
# This script checks for missing latents/features, extracts them, and outputs final paths

DATA_ROOT=$1
EVAL_ROOT=$2
COMB_CSV=$3
GPU_ID=${4:-"0"}

if [ -z "$DATA_ROOT" ] || [ -z "$EVAL_ROOT" ] || [ -z "$COMB_CSV" ]; then
    echo "Usage: bash scripts/eval/extract_missing_latents_features.sh <data_root> <eval_root> <comb_csv> [gpu_id]"
    exit 1
fi

# Path definitions
EXISTING_LATENT_BASE="$DATA_ROOT/latent_feature/latents.pth"
EXISTING_LATENT_INDEX_CSV="$DATA_ROOT/latent_feature/latent_index.csv"
EXISTING_SMIRK_FEATS_ROOT="$DATA_ROOT/latent_feature/smirk_features"

LATENT_BASE="$EVAL_ROOT/latents.pth"
LATENT_INDEX_CSV="$EVAL_ROOT/latent_index.csv"
SMIRK_FEATS_ROOT="$EVAL_ROOT/smirk_features"

# Temporary files
REQUIRED_VIDEOS="$EVAL_ROOT/required_videos.txt"
REQUIRED_VIDEOS_REL="$EVAL_ROOT/required_videos_rel.txt"
VIDEO_ROOT_DIR="$EVAL_ROOT/video_root_dir.txt"
MISSING_LATENTS="$EVAL_ROOT/missing_latents.txt"
MISSING_FEATURES="$EVAL_ROOT/missing_features.txt"

# Output file for final paths
FINAL_PATHS_FILE="$EVAL_ROOT/final_latent_paths.txt"

# Check for missing data and determine video root directory
python3 scripts/eval/check_missing_data.py \
    --csv "$COMB_CSV" \
    --data_root "$DATA_ROOT" \
    --latent_index "$EXISTING_LATENT_INDEX_CSV" \
    --smirk_feats_root "$EXISTING_SMIRK_FEATS_ROOT" \
    --output_required "$REQUIRED_VIDEOS" \
    --output_required_rel "$REQUIRED_VIDEOS_REL" \
    --output_root_dir "$VIDEO_ROOT_DIR" \
    --output_missing_latents "$MISSING_LATENTS" \
    --output_missing_features "$MISSING_FEATURES"

# Read the video root directory
if [ -f "$VIDEO_ROOT_DIR" ]; then
    VIDEO_ROOT=$(cat "$VIDEO_ROOT_DIR" | head -1)
else
    # Fallback to DATA_ROOT if we can't determine common root
    VIDEO_ROOT="$DATA_ROOT"
fi

echo "Using video root directory: $VIDEO_ROOT"

# Extract latents for missing videos if any
if [ -s "$MISSING_LATENTS" ] && [ -d "$VIDEO_ROOT" ]; then
    echo "Extracting latents for missing videos..."
    MISSING_LATENT_BASE="$EVAL_ROOT/latents_missing.pth"
    MISSING_LATENT_INDEX="$EVAL_ROOT/latent_index_missing.csv"

    conda run -n FLOAT_SMIRK --no-capture-output \
        env PYTHONPATH=. CUDA_VISIBLE_DEVICES=$GPU_ID python tools/extract_motion_latents_video.py \
        --root_dir "$VIDEO_ROOT" \
        --video_list_file "$MISSING_LATENTS" \
        --output_path "$MISSING_LATENT_BASE" \
        --index_csv "$MISSING_LATENT_INDEX" \
        --batch_size 32 \
        --rank 0 \
        --world_size 1

    conda run -n FLOAT_SMIRK --no-capture-output \
        env PYTHONPATH=. python tools/concatenate_latents.py \
        --output_name "$MISSING_LATENT_BASE" \
        --num_gpus 1 \
        --index_csv "$MISSING_LATENT_INDEX"

    # Merge with existing latents
    echo "Merging new latents with existing latents..."
    python3 scripts/eval/merge_latents.py \
        --existing_latents "$EXISTING_LATENT_BASE" \
        --new_latents "$MISSING_LATENT_BASE" \
        --existing_index "$EXISTING_LATENT_INDEX_CSV" \
        --new_index "$MISSING_LATENT_INDEX" \
        --output_latents "$LATENT_BASE" \
        --output_index "$LATENT_INDEX_CSV"

    # Cleanup temporary files
    rm -f "$MISSING_LATENT_BASE" "$MISSING_LATENT_INDEX"
    rm -f "${MISSING_LATENT_BASE%.pth}_rank0.pth" "${MISSING_LATENT_INDEX%.csv}_rank0.csv"

    # Use merged latents
    FINAL_LATENT_BASE="$LATENT_BASE"
    FINAL_LATENT_INDEX_CSV="$LATENT_INDEX_CSV"
    echo "Using merged latents from: $FINAL_LATENT_BASE"
else
    echo "No missing latents or video root directory not found. Using existing latents."
    # Use existing latents directly
    FINAL_LATENT_BASE="$EXISTING_LATENT_BASE"
    FINAL_LATENT_INDEX_CSV="$EXISTING_LATENT_INDEX_CSV"
    echo "Using existing latents from: $FINAL_LATENT_BASE"    
fi

# Generate SMIRK features for missing videos if any
if [ -s "$MISSING_FEATURES" ] && [ -d "$VIDEO_ROOT" ]; then
    echo "Generating SMIRK features for missing videos..."
    conda run -n FLOAT_SMIRK --no-capture-output \
        env PYTHONPATH=. CUDA_VISIBLE_DEVICES=$GPU_ID python smirk_code/generate_float_infer_data.py \
        --root_dir "$VIDEO_ROOT" \
        --video_list_file "$MISSING_FEATURES" \
        --output_dir "$SMIRK_FEATS_ROOT"

    # Copy newly generated features to existing feature folder
    if [ -d "$SMIRK_FEATS_ROOT" ] && [ -d "$EXISTING_SMIRK_FEATS_ROOT" ]; then
        echo "Copying new SMIRK features to existing feature folder..."
        find "$SMIRK_FEATS_ROOT" -name "*_smirk_feats.pth" -exec cp {} "$EXISTING_SMIRK_FEATS_ROOT" \;
        echo "Copied features to: $EXISTING_SMIRK_FEATS_ROOT"
    elif [ -d "$SMIRK_FEATS_ROOT" ]; then
        echo "Creating existing feature folder and copying features..."
        mkdir -p "$EXISTING_SMIRK_FEATS_ROOT"
        find "$SMIRK_FEATS_ROOT" -name "*_smirk_feats.pth" -exec cp {} "$EXISTING_SMIRK_FEATS_ROOT" \;
        echo "Copied features to: $EXISTING_SMIRK_FEATS_ROOT"
    fi
else
    echo "No missing features or video root directory not found. Skipping feature generation."
fi

# Write final paths to file for main script to read
cat > "$FINAL_PATHS_FILE" << EOF
FINAL_LATENT_BASE=$FINAL_LATENT_BASE
FINAL_LATENT_INDEX_CSV=$FINAL_LATENT_INDEX_CSV
EOF

# Cleanup temporary files
rm -f "$REQUIRED_VIDEOS" "$REQUIRED_VIDEOS_REL" "$VIDEO_ROOT_DIR"
# rm -f "$MISSING_LATENTS" "$MISSING_FEATURES"

echo "Extraction completed. Final paths written to: $FINAL_PATHS_FILE"