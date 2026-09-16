#!/bin/bash
export OMP_NUM_THREADS=20


dataset=("financial_qa" "gov_report_summ" "legal_contract_qa" "meeting_summ" "multidoc_qa" "narrative_qa" "natural_question" "news_summ" "paper_assistant" "patent_summ" "review_summ" "scientific_qa" "tv_show_summ")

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

            python Baselines/model.py \
                --metric ngram_eval \
                --model_name $model_t \
                --sparse block \
                --metadata_method $m \
                --mode cpu \
                --block_size $b \
                --budget $g

            for ds in "${dataset[@]}"; do
                python Evaluation/auto_eval.py --pred_file Predictions/ngram_eval/${model_t}/${ds}.pred.jsonl
            done
            mv Predictions/ngram_eval/${model_t} \
                Predictions/ngram_eval/${model_t}-${m}-${b}-${g}

            done
        done

        python Baselines/model.py \
            --metric ngram_eval \
            --model_name $model_t \
            --sparse mosaic \
            --metadata_method $m \
            --mode cpu \
            --block_size 16 \
            --budget 0.05 \
            --skip_streaming_head True \
            --use_dynamic_block_size True

        for ds in "${dataset[@]}"; do
            python Evaluation/auto_eval.py --pred_file Predictions/ngram_eval/${model_t}/${ds}.pred.jsonl
        done
        mv Predictions/ngram_eval/${model_t} \
            Predictions/ngram_eval/${model_t}-mosaic-${m}
    done
done
