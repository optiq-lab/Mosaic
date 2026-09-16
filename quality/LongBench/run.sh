#!/bin/bash
export OMP_NUM_THREADS=20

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

            python pred.py \
                --model_name $model_t \
                --sparse block \
                --metadata_method $m \
                --mode cpu \
                --block_size $b \
                --budget $g \
                --e
            python eval.py --model $model_t --e
            mv pred_e/$model_t \
                pred_e/${model_t}-${m}-${b}-${g}

            python pred.py \
                --model_name $model_t \
                --sparse block \
                --metadata_method $m \
                --mode cpu \
                --block_size $b \
                --budget $g
            python eval.py --model $model_t
            mv pred/$model_t \
                pred/${model_t}-${m}-${b}-${g}

            done
        done

        python pred.py \
            --model_name $model_t \
            --sparse mosaic \
            --metadata_method $m \
            --mode cpu \
            --block_size 16 \
            --budget 0.05 \
            --skip_streaming_head True \
            --use_dynamic_block_size True \
            --e

        python eval.py --model $model_t --e
        mv pred_e/$model_t \
            pred_e/${model_t}-mosaic-${m}

        python pred.py \
            --model_name $model_t \
            --sparse mosaic \
            --metadata_method $m \
            --mode cpu \
            --block_size 16 \
            --budget 0.05 \
            --skip_streaming_head True \
            --use_dynamic_block_size True

        python eval.py --model $model_t
        mv pred/$model_t \
            pred/${model_t}-mosaic-${m}
    done
done