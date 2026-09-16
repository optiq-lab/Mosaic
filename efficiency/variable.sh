#!/bin/bash

export OMP_NUM_THREADS=20

# Configuration
MODEL_NAME="Llama-3.1-8B-Instruct"                   # short name (data dir / predictor weights)
MODEL_PATH="meta-llama/Llama-3.1-8B-Instruct"        # real path/ID for from_pretrained
BSZ=8                                          # Batch size
MAX_LENGTH=65536                                # Max length
DATASET="MK3"                                   # Dataset name
DATASET_LENGTH="64K"                            # Dataset length

# Random length parameters for prompt generation
MIN_RANDOM_LENGTH=32768
MAX_RANDOM_LENGTH=131072

# Generate a single random seed for all modes to ensure identical inputs
SEED=42



# # run full
# python variable_length_inference.py \
#     --model_name $MODEL_NAME --model_path $MODEL_PATH \
#     --bsz $BSZ \
#     --max_length $MAX_LENGTH \
#     --sparse full \
#     --mode cpu \
#     --dataset $DATASET \
#     --dataset_length $DATASET_LENGTH \
#     --min_random_length $MIN_RANDOM_LENGTH \
#     --max_random_length $MAX_RANDOM_LENGTH \
#     --seed $SEED

# # run block (quest-style block sparse)
# blk=(16 32)
# bgt=(0.02 0.05)
# for b in ${blk[@]}; do
#   for g in ${bgt[@]}; do
#     python variable_length_inference.py \
#         --model_name $MODEL_NAME --model_path $MODEL_PATH \
#         --bsz $BSZ \
#         --max_length $MAX_LENGTH \
#         --sparse block \
#         --mode cpu \
#         --budget $g \
#         --block_size $b \
#         --dataset $DATASET \
#         --dataset_length $DATASET_LENGTH \
#         --min_random_length $MIN_RANDOM_LENGTH \
#         --max_random_length $MAX_RANDOM_LENGTH \
#         --seed $SEED
#     done
# done


# run mosaic
python variable_length_inference.py \
    --model_name $MODEL_NAME --model_path $MODEL_PATH \
    --bsz $BSZ \
    --max_length $MAX_LENGTH \
    --sparse mosaic \
    --mode Dynamic_allocation \
    --budget 0.05 \
    --block_size 32 \
    --dataset $DATASET \
    --dataset_length $DATASET_LENGTH \
    --min_random_length $MIN_RANDOM_LENGTH \
    --max_random_length $MAX_RANDOM_LENGTH \
    --seed $SEED
