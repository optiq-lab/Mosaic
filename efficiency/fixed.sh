#!/bin/bash
export OMP_NUM_THREADS=20

# Configuration
MODEL_NAME="Llama-3.1-8B-Instruct"                          # short name (data dir / predictor weights)
MODEL_PATH="meta-llama/Llama-3.1-8B-Instruct"               # real path/ID for from_pretrained
# Other shipped configuration:
#   MODEL_NAME="Qwen2.5-7B-Instruct"; MODEL_PATH="Qwen/Qwen2.5-7B-Instruct"

dataset="NS1"
dataset_length="32K"
bsz=4                                         # Batch size
max_length=32768                              # Max length
metadata_method="quest"                       # Metadata method


# run full
python fixed_length_inference.py \
  --model_name "$MODEL_NAME" --model_path "$MODEL_PATH" \
  --bsz "$bsz" \
  --max_length "$max_length" \
  --dataset "$dataset" \
  --dataset_length "$dataset_length" \
  --sparse full \
  --mode cpu \


# run block
blk=(16 32)
bgt=(0.02 0.05)
for b in ${blk[@]}; do
  for g in ${bgt[@]}; do
     python fixed_length_inference.py \
      --model_name "$MODEL_NAME" --model_path "$MODEL_PATH" \
      --bsz "$bsz" \
      --max_length "$max_length" \
      --dataset "$dataset" \
      --dataset_length "$dataset_length" \
      --sparse block \
      --metadata_method "$metadata_method" \
      --budget $g \
      --block_size $b \
      --mode cpu
  done
done


# run mosaic
python fixed_length_inference.py \
  --model_name "$MODEL_NAME" --model_path "$MODEL_PATH" \
  --bsz "$bsz" \
  --max_length "$max_length" \
  --dataset "$dataset" \
  --dataset_length "$dataset_length" \
  --sparse mosaic \
  --metadata_method "$metadata_method" \
  --budget 0.05 \
  --block_size 16 \
  --mode Dynamic_allocation \
  --use_dynamic_block_size True \
  --skip_streaming_head True \
