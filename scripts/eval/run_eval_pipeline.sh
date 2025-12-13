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

DATA_ROOT=$(awk -F'"' '/^data_root:/ {print $2}' "$CONFIG_YAML")
EVAL_ROOT=$(awk -F'"' '/^eval_root:/ {print $2}' "$CONFIG_YAML")
EVAL_ROOT_BASELINE="$EVAL_ROOT/baseline"
CKPT_PATH_BASELINE="checkpoints/float.pth"
mkdir -p "$EVAL_ROOT"
mkdir -p "$EVAL_ROOT_BASELINE"

# Result files
RAW_LIST="$EVAL_ROOT/raw_video_list.txt" # relative paths to DATA_ROOT
COMB_CSV="$EVAL_ROOT/test_combinations.csv" # list of ref_img, ref_vid, audio combinations to evaluate
COMB_CSV_BASELINE="$EVAL_ROOT/test_combinations_baseline.csv" # list of ref_img, ref_vid, audio combinations to evaluate
DETECTIONS_ROOT="$EVAL_ROOT/detections" # Directory for storing detection results
CROPPED_ROOT="$EVAL_ROOT/cropped" # Directory for storing cropped videos
CROPPED_LIST="$EVAL_ROOT/cropped_video_list.txt" # List of cropped videos
LATENT_BASE="$EVAL_ROOT/latents.pth" # Latent output name base (will produce intermediate _rank0.pth files and a final concatenated .pth file)
LATENT_INDEX_CSV="$EVAL_ROOT/latent_index.csv" # Start and end indices of each video in the latent tensor
SMIRK_FEATS_ROOT="$EVAL_ROOT/smirk_features" # Directory for storing SMIRK features

echo "=================================================="
echo "Step 1: Preparing CSV and Video List"
echo "=================================================="
conda run -n FLOAT_detect --no-capture-output \
    env PYTHONPATH=. python scripts/eval/prepare_csv.py \
    --config "$CONFIG_YAML" \
    --output_csv "$COMB_CSV" \
    --eval_root "$EVAL_ROOT" \
    --output_video_list "$RAW_LIST"

### Paths for the baseline evaluation
conda run -n FLOAT_detect --no-capture-output \
    env PYTHONPATH=. python scripts/eval/prepare_csv.py \
    --config "$CONFIG_YAML" \
    --output_csv "$COMB_CSV_BASELINE" \
    --eval_root "$EVAL_ROOT_BASELINE" \
    --baseline

echo "=================================================="
echo "Step 2: Detecting Faces"
echo "=================================================="
conda run -n FLOAT_detect --no-capture-output \
    env PYTHONPATH=. python tools/detect_faces_video.py \
    --video_list "$RAW_LIST" \
    --video_dir "$DATA_ROOT" \
    --output_dir "$DETECTIONS_ROOT" \
    --gpu_ids "$GPU_ID"

echo "=================================================="
echo "Step 3: Cropping Videos"
echo "=================================================="
conda run -n FLOAT_detect --no-capture-output \
    env PYTHONPATH=. python tools/crop_video.py \
    --json_dir "$DETECTIONS_ROOT" \
    --data_root "$DATA_ROOT" \
    --output_dir "$CROPPED_ROOT" \
    --enlargement_factor 1.6 \
    --max_size 512 \
    --num_workers 8

# Get list of cropped videos (relative paths to CROPPED_ROOT)
(cd "$CROPPED_ROOT" && find . -name "*.mp4" -type f | sed 's|^\./||') > "$CROPPED_LIST"

echo "=================================================="
echo "Step 4: Extracting Latents"
echo "=================================================="
conda run -n FLOAT --no-capture-output \
    env PYTHONPATH=. CUDA_VISIBLE_DEVICES=$GPU_ID python tools/extract_motion_latents_video.py \
    --root_dir "$CROPPED_ROOT" \
    --video_list_file "$CROPPED_LIST" \
    --output_path "$LATENT_BASE" \
    --index_csv "$LATENT_INDEX_CSV" \
    --rank 0 \
    --world_size 1

conda run -n FLOAT --no-capture-output \
    env PYTHONPATH=. python tools/concatenate_latents.py \
    --output_name "$LATENT_BASE" \
    --num_gpus 1 \
    --index_csv "$LATENT_INDEX_CSV"

echo "=================================================="
echo "Step 5: Generating SMIRK Features"
echo "=================================================="
conda run -n FLOAT_SMIRK --no-capture-output \
    env PYTHONPATH=. CUDA_VISIBLE_DEVICES=$GPU_ID python smirk_code/generate_float_infer_data.py \
    --root_dir "$CROPPED_ROOT" \
    --video_list_file "$CROPPED_LIST" \
    --output_dir "$SMIRK_FEATS_ROOT"

echo "=================================================="
echo "Step 6: Generating Evaluation Videos"
echo "=================================================="
conda run -n FLOAT --no-capture-output \
    env PYTHONPATH=. python scripts/eval/generate_eval_videos.py \
    --input_csv "$COMB_CSV" \
    --data_root "$DATA_ROOT" \
    --latents_path "$LATENT_BASE" \
    --latents_index_csv "$LATENT_INDEX_CSV" \
    --smirk_feats_root "$SMIRK_FEATS_ROOT" \
    --use_3d_feats "concat" \
    --norm_3d_feats \
    --ckpt_path "$CKPT_PATH" \
    --wav2vec_sec 3.0 \
    --num_ref_frames 125 \
    --nfe 10 \
    --seed 25 \
    --output_dir "$EVAL_ROOT" \
    --gpu "$GPU_ID"

### Generating Evaluation Videos (Baseline)
conda run -n FLOAT --no-capture-output \
    env PYTHONPATH=. python scripts/eval/generate_eval_videos.py \
    --input_csv "$COMB_CSV_BASELINE" \
    --data_root "$DATA_ROOT" \
    --latents_path "$LATENT_BASE" \
    --latents_index_csv "$LATENT_INDEX_CSV" \
    --ckpt_path "$CKPT_PATH_BASELINE" \
    --wav2vec_sec 2.0 \
    --num_ref_frames 0 \
    --nfe 10 \
    --seed 25 \
    --output_dir "$EVAL_ROOT_BASELINE" \
    --gpu "$GPU_ID"

echo "=================================================="
echo "Pipeline Completed!"
echo "Results in: $EVAL_ROOT/results/"
echo "Baseline results in: $EVAL_ROOT_BASELINE/results/"
echo "Run Visualization App: "
echo "PYTHONPATH=./ python tools/vis_app/app.py --result_root $EVAL_ROOT --csv_path $COMB_CSV --baseline_csv_path $COMB_CSV_BASELINE --data_root $DATA_ROOT"
echo "=================================================="
