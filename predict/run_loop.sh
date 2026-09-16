#!/bin/bash
# Full pipeline for predictor data collection and training.
#
# Usage: bash run_loop.sh [model_short_name] [metadata_method] [model_path]
#   model_short_name: Llama-3.1-8B-Instruct | Qwen2.5-7B-Instruct
#   metadata_method:  mean | infllm   (quest weights already exist, not retrained here)
#   model_path:       real path/ID for from_pretrained, e.g. meta-llama/Llama-3.1-8B-Instruct
#
# Example: bash run_loop.sh Llama-3.1-8B-Instruct mean meta-llama/Llama-3.1-8B-Instruct

set -euo pipefail


MODEL_NAME="${1:-Llama-3.1-8B-Instruct}"
METADATA_METHOD="${2:-quest}"
MODEL_PATH="${3:-meta-llama/Llama-3.1-8B-Instruct}"

if [ -z "$MODEL_NAME" ] || [ -z "$METADATA_METHOD" ] || [ -z "$MODEL_PATH" ]; then
    echo "Usage: bash run_loop.sh <model_short_name> <metadata_method> <model_path>"
    exit 1
fi

DATA_DIR="data/${MODEL_NAME}"

echo "=== Step 1: Create train/validate indices ==="
python create_idx.py \
    --model_name ${MODEL_NAME} \
    --model_path ${MODEL_PATH} \
    --data_filename ${DATA_DIR} \
    --train_load_num 50 \
    --validate_load_num 1

echo ""
echo "=== Step 2: Collect validation data ==="
python create_data.py \
    --model_name ${MODEL_NAME} \
    --model_path ${MODEL_PATH} \
    --data_filename ${DATA_DIR} \
    --metadata_method ${METADATA_METHOD} \
    --sink_size 64 \
    --window_size 256 \
    --mode validate \
    --rel_error 0.1

echo ""
echo "=== Step 3: Collect training data ==="
python create_data.py \
    --model_name ${MODEL_NAME} \
    --model_path ${MODEL_PATH} \
    --data_filename ${DATA_DIR} \
    --metadata_method ${METADATA_METHOD} \
    --sink_size 64 \
    --window_size 256 \
    --mode train \
    --rel_error 0.1

echo ""
echo "=== Step 4: Train predictor ==="
python train.py \
    --data_filename ${DATA_DIR} \
    --metadata_method ${METADATA_METHOD} \
    --n_epochs 50 \
    --batch_size 8192 \
    --lr 0.01

echo ""
echo "=== Done! ==="
echo "Predictor saved to: ${DATA_DIR}/${METADATA_METHOD}/Net.pth"
