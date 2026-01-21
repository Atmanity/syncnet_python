#!/bin/bash
set -e

# Usage: bash scripts/eval/run_eval_pipeline.sh <eval_root> <ckpt_path>
# Example: bash scripts/eval/run_eval_pipeline.sh eval_data_tmp dummy
# CUDA_VISIBLE_DEVICES=3 bash scripts/eval/run_eval_pipeline.sh eval_data_tmp dummy

CONFIG_YAML=$1
CKPT_PATH=$2
GPU_ID=${3:-"0"}

if [ -z "$CONFIG_YAML" ] || [ -z "$CKPT_PATH" ]; then
    echo "Usage: bash scripts/eval/run_eval_pipeline.sh <eval_root> <ckpt_path>"
    exit 1
fi

DATA_ROOT=$(grep "^data_root:" "$CONFIG_YAML" | sed 's/^data_root:[[:space:]]*"\{0,1\}\([^"]*\)"\{0,1\}[[:space:]]*$/\1/')
EVAL_ROOT=$(grep "^eval_root:" "$CONFIG_YAML" | sed 's/^eval_root:[[:space:]]*"\{0,1\}\([^"]*\)"\{0,1\}[[:space:]]*$/\1/')
mkdir -p "$EVAL_ROOT"

# Result files
RAW_LIST="$EVAL_ROOT/raw_video_list.txt" # relative paths to DATA_ROOT
COMB_CSV="$EVAL_ROOT/test_combinations.csv" # list of ref_img, ref_vid, audio combinations to evaluate
LATENT_BASE="$EVAL_ROOT/latents.pth" # Latent output name base (will produce intermediate _rank0.pth files and a final concatenated .pth file)
LATENT_INDEX_CSV="$EVAL_ROOT/latent_index.csv" # Start and end indices of each video in the latent tensor
SMIRK_FEATS_ROOT="$EVAL_ROOT/smirk_features" # Directory for storing SMIRK features

# Existing latents and features
EXISTING_LATENT_BASE="$DATA_ROOT/latent_feature/latents.pth" # Existing latents
EXISTING_LATENT_INDEX_CSV="$DATA_ROOT/latent_feature/latent_index.csv" # Existing latent index CSV
EXISTING_SMIRK_FEATS_ROOT="$DATA_ROOT/latent_feature/smirk_features" # Existing SMIRK features directory

# Temporary files for checking
REQUIRED_VIDEOS="$EVAL_ROOT/required_videos.txt"
REQUIRED_VIDEOS_REL="$EVAL_ROOT/required_videos_rel.txt"
VIDEO_ROOT_DIR="$EVAL_ROOT/video_root_dir.txt"
MISSING_LATENTS="$EVAL_ROOT/missing_latents.txt"
MISSING_FEATURES="$EVAL_ROOT/missing_features.txt"

echo "=================================================="
echo "Step 1: Preparing CSV and Video List"
echo "=================================================="
conda run -n FLOAT --no-capture-output \
    env PYTHONPATH=. python scripts/eval/prepare_csv_abs.py \
    --config "$CONFIG_YAML" \
    --output_csv "$COMB_CSV" \
    --eval_root "$EVAL_ROOT" \
    --output_video_list "$RAW_LIST"



echo "=================================================="
echo "Step 2: Checking and Extracting Missing Latents/Features"
echo "=================================================="
# Extract missing latents and features
bash scripts/eval/extract_missing_latents_features.sh \
    "$DATA_ROOT" \
    "$EVAL_ROOT" \
    "$COMB_CSV" \
    "$GPU_ID"

# Load final paths from the extraction script
FINAL_PATHS_FILE="$EVAL_ROOT/final_latent_paths.txt"
if [ -f "$FINAL_PATHS_FILE" ]; then
    source "$FINAL_PATHS_FILE"
else
    echo "Error: Final paths file not found: $FINAL_PATHS_FILE"
    exit 1
fi


echo "=================================================="
echo "Step 3: Generating Evaluation Videos"
echo "=================================================="
conda run -n FLOAT --no-capture-output \
    env PYTHONPATH=. python scripts/eval/generate_eval_videos_abs.py \
    --input_csv "$COMB_CSV" \
    --latents_path "$FINAL_LATENT_BASE" \
    --latents_index_csv "$FINAL_LATENT_INDEX_CSV" \
    --smirk_feats_root "$EXISTING_SMIRK_FEATS_ROOT" \
    --ckpt_path "$CKPT_PATH" \
    --wav2vec_sec 3.0 \
    --num_ref_frames 125 \
    --nfe 10 \
    --seed 25 \
    --output_dir "$EVAL_ROOT" \
    --gpu "$GPU_ID" \
    --use_3d_feats "concat" \
    --norm_3d_feats \
    --a_cfg_scale 3.0


echo "=================================================="
echo "Step 4: Running Quantitative Evaluation"
echo "=================================================="
# Extract model name from EVAL_ROOT
MODEL_NAME=${EVAL_ROOT##*/}
EVAL_VIDEO_LIST_CSV="$COMB_CSV"

# Convert paths to absolute paths to avoid issues when changing directory
EVAL_VIDEO_LIST_CSV_ABS=$(cd "$(dirname "$EVAL_VIDEO_LIST_CSV")" && pwd)/$(basename "$EVAL_VIDEO_LIST_CSV")
DATA_ROOT_ABS=$(cd "$DATA_ROOT" && pwd)

echo "Evaluating model: $MODEL_NAME"
echo "Video list CSV: $EVAL_VIDEO_LIST_CSV_ABS"
echo "GT folder: $DATA_ROOT_ABS"

# Run evaluation using avatar_eval conda environment
# Change to evals directory to run the script
(cd evals && \
    conda run -n FLOAT --no-capture-output \
    python eval_folder.py \
        --video_list "$EVAL_VIDEO_LIST_CSV_ABS" \
        --gt_folder "$DATA_ROOT_ABS" \
        --output_dir "$EVAL_ROOT/eval_results" \
        --model_name "$MODEL_NAME") \
    # conda run -n avatar_eval --no-capture-output \

echo "=================================================="
echo "Evaluation Completed!"
echo "Inference results in: $EVAL_ROOT/results/"
echo "Evaluation results in: $EVAL_ROOT/eval_results/"
echo "=================================================="