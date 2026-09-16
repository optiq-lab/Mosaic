#!/bin/bash
export OMP_NUM_THREADS=20

DATASET="synthetic"

MODEL=(
    "meta-llama/Llama-3.1-8B-Instruct"
    "Qwen/Qwen2.5-7B-Instruct"
)
blk=(16 32)
bgt=(0.02 0.05)
metadata_method=(quest infllm mean)

for model_t in "${MODEL[@]}"; do
    for m in "${metadata_method[@]}"; do

        for b in ${blk[@]}; do
            for g in ${bgt[@]}; do

                bash run.sh "$model_t" "$DATASET" "block" "cpu" $b $g True True "$m"
                mv benchmark_root/$model_t \
                    benchmark_root/${model_t}-${m}-${b}-${g}

            done
        done

        bash run.sh "$model_t" "$DATASET" "mosaic" "cpu" 16 0.05 True True "$m"
        mv benchmark_root/$model_t \
            benchmark_root/${model_t}-mosaic-${m}

    done
done
