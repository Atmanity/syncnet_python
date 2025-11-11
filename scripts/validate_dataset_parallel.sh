#!/bin/bash

# Parallel validation script for multiple GPUs
# Usage: bash scripts/validate_dataset_parallel.sh [gpu_ids]
# Example: bash scripts/validate_dataset_parallel.sh 0 1 2 3

# Get GPU IDs from arguments, or use all available GPUs
if [ $# -eq 0 ]; then
    # Auto-detect number of GPUs
    NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
    GPU_IDS=$(seq 0 $((NUM_GPUS-1)))
else
    GPU_IDS="$@"
fi

echo "🚀 Starting parallel validation on GPUs: $GPU_IDS"

# Common arguments (modify as needed)
# DATASET="SeamlessV3TinyListening"
DATASET="SeamlessV3SmallListening"
### Sam Altman
# REF_PATH="./assets/sam_altman_neutral.png"
# OUTPUT="./data/motion_transfer/${DATASET}/v1/SamAltman"
### Eurie Kim
REF_PATH="./assets/Eurie1.png"
OUTPUT="./data/motion_transfer/${DATASET}/v1/Eurie"

mkdir -p logs
mkdir -p $OUTPUT

# Start a process for each GPU
PIDS=()
GPU_ARRAY=($GPU_IDS)
NUM_GPUS=${#GPU_ARRAY[@]}

RANK=0
for GPU_ID in $GPU_IDS; do
    echo "  [GPU $GPU_ID] Starting worker (rank $RANK/$NUM_GPUS)..."
    GPU_RANK=$RANK GPU_WORLD_SIZE=$NUM_GPUS CUDA_VISIBLE_DEVICES=$GPU_ID PYTHONPATH=./ python -u tools/validate_dataset.py \
        $DATASET \
        --lia_version LIA_X \
        --ref_path $REF_PATH \
        --use_relative_latent \
        --output $OUTPUT \
        --selection_method all \
        > logs/validate_gpu_${GPU_ID}.log 2>&1 &

    PIDS+=($!)
    RANK=$((RANK+1))
    sleep 2  # Small delay to avoid race conditions
done

echo "✅ All workers started. PIDs: ${PIDS[@]}"
echo "📊 Monitor logs: tail -f logs/validate_gpu_*.log"
echo ""
echo "⏳ Waiting for all workers to complete..."

# Wait for all background processes
for PID in "${PIDS[@]}"; do
    wait $PID
    EXIT_CODE=$?
    if [ $EXIT_CODE -ne 0 ]; then
        echo "⚠️  Worker (PID $PID) exited with code $EXIT_CODE"
    fi
done

echo ""
echo "🎉 All workers finished!"

