#!/bin/bash
# Full pipeline for GLM-4.5-Air predictor data collection and training.
# Uses Expert Parallelism (EP) for MoE layers across 4 GPUs.
# Non-MoE parts (attention + data collection) stay on GPU 0.
#
# Usage: bash run_glm.sh [model_short_name] [metadata_method] [model_path]
#   model_short_name: GLM-4.5-Air
#   metadata_method:  quest   (the GLM collector produces quest metadata only)
#   model_path:       real path/ID for from_pretrained, e.g. zai-org/GLM-4.5-Air

set -euo pipefail

MODEL_NAME="${1:-GLM-4.5-Air}"
METADATA_METHOD="${2:-quest}"
MODEL_PATH="${3:-zai-org/GLM-4.5-Air}"
DATA_DIR="data/${MODEL_NAME}"

echo "=== Step 1: Create train/validate indices ==="
python create_idx.py \
    --model_name ${MODEL_NAME} \
    --model_path ${MODEL_PATH} \
    --data_filename ${DATA_DIR} \
    --train_load_num 50 \
    --validate_load_num 1

echo ""
echo "=== Step 2: Collect validation data (EP mode) ==="
python create_data_glm.py \
    --data_filename ${DATA_DIR} \
    --sink_size 64 \
    --window_size 256 \
    --model_name ${MODEL_NAME} \
    --model_path ${MODEL_PATH} \
    --metadata_method ${METADATA_METHOD} \
    --mode validate \
    --rel_error 0.1

echo ""
echo "=== Step 3: Collect training data (EP mode) ==="
python create_data_glm.py \
    --data_filename ${DATA_DIR} \
    --sink_size 64 \
    --window_size 256 \
    --model_name ${MODEL_NAME} \
    --model_path ${MODEL_PATH} \
    --metadata_method ${METADATA_METHOD} \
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
echo "Normalization saved to: ${DATA_DIR}/${METADATA_METHOD}/norm.pt"
echo ""
echo "To use the predictor with Mosaic sparse attention, set:"
echo "  model_name = '${MODEL_NAME}'"
echo "  metadata_method = '${METADATA_METHOD}'"
echo "in the mosaic Config."
