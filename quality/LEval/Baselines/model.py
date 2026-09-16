import math
from functools import partial

import torch
from transformers import AutoTokenizer
import transformers
# -*- coding:utf-8 -*-
import argparse
# from llama_flash_attn_monkey_patch import replace_llama_attn_with_flash_attn
from LEval_config import *
from tqdm import tqdm


def main():
    # openai.api_base = "https://api.openai-sb.com/v1"
    start_idx = 0
    for file_name in key_data_pairs:
        fw = open(file_name, "w")
        data = key_data_pairs[file_name]
        sys_prompt = get_sys_prompt(args, file_name)

        for d in tqdm(data):
            document = d['input']
            cnt = 0
            while num_tokens_from_string(document, tokenizer) > args.max_length:
                if "code" not in file_name:
                    document = " ".join(document.split(" ")[:args.max_length - cnt]) # chunk the input len from right
                else:
                    document = " ".join(document.split(" ")[cnt - args.max_length:]) # chunk the input len from left
                cnt += 250

            instructions = d['instructions']
            outputs = d['outputs']

            for inst, out in zip(instructions, outputs):
                save_d = {}
                save_d['query'] = inst
                save_d['gt'] = out

                if  "Llama-3.1" in args.model_name:
                    template = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{sys_prompt}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n{context}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                elif "Qwen2.5" in args.model_name:
                    template = "<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{context}<|im_end|>\n<|im_start|>assistant\n"

                if "gsm" in file_name or "codeU" in file_name:
                    context = document + "\n\n" + inst
                    message = template.format(sys_prompt=sys_prompt, context=context)
                elif "topic" in file_name:
                    context = document + "\n\n" + inst
                    message = template.format(sys_prompt=sys_prompt, context=context)
                elif args.metric == "exam_eval":
                    context = f"Document is as follows. {document} \nQuestion: {inst}.  Please directly give the answer without any additional output or explanation "
                    message = template.format(sys_prompt=sys_prompt, context=context) + "\nAnswer:"
                else:
                    context = f"Document is as follows. {document} Instruction: {inst} " + f"\nAnswer this question with {len(out.split())} words."
                    message = template.format(sys_prompt=sys_prompt, context=context)

                save_d['prompt'] = message

                inputs = tokenizer(message, return_tensors="pt").to(args.device)
                sample = model.generate(inputs.input_ids, max_tokens=max_new_tokens)[0]
                output = tokenizer.decode(sample, skip_special_tokens=True)

                save_d[f'{model_path}_pred'] = output
                save_d['evaluation'] = d['evaluation']

                # test the factuality in scientific fiction
                if "sci_fi" in file_name:
                    message = inst.replace("based on the world described in the document.", "based on the real-world knowledge and facts up until your last training") + "Please directly answer without any additional output or explanation. \nAnswer:"
                    inputs = tokenizer(message, return_tensors="pt").to(args.device)
                    sample = model.generate(inputs.input_ids, max_tokens=max_new_tokens)[0]
                    output = tokenizer.decode(sample, skip_special_tokens=True)
                    save_d[f'{model_path}_pred'] += f" [fact: {output}]"

                if start_idx < 5:
                    print('document len', num_tokens_from_string(document, tokenizer))
                    print("[document]:",message[:100] + "...")
                    print("----------------- [output] vs [ground truth] -----------------")
                    print('[output]:', save_d[f'{model_path}_pred'], "\n\n", '[ground truth]:', save_d['gt'])
                    start_idx += 1
                fw.write(json.dumps(save_d) + '\n')
                # break
        fw.close()
        # break

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--max_context_len", type=int, default=128 * 1024)
    parser.add_argument("--sink_size", type=int, default=64)
    parser.add_argument("--local_size", type=int, default=256)
    parser.add_argument("--sparse", type=str, default="full", choices=["full", "block", "mosaic"])
    parser.add_argument("--metadata_method", type=str, default="quest", choices=["quest", "mean", "infllm"], help="block metadata aggregation: quest (max/min) / mean / infllm (top-2 representative keys)")
    parser.add_argument("--block_size", type=int, default=16)
    parser.add_argument("--budget", type=float, default=0.05)
    parser.add_argument("--mode", type=str, default="cpu")

    parser.add_argument("--skip_streaming_head", type=bool, default=True, help="skip streaming head")
    parser.add_argument("--use_dynamic_block_size", type=bool, default=True, help="use dynamic block size")

    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dtype", type=str, default="bfloat16")



    parser.add_argument('--metric', choices=["llm_turbo_eval", "llm_gpt4_eval", "exam_eval", "ngram_eval", "human_eval"],
                        help='metric name from choices', required=True)
    parser.add_argument('--max_length', type=int, default=128 * 1024, help='max length of the input')
    # set this if you do not want to use data from huggingface
    parser.add_argument('--task_path', type=str, default=None,
                        help='set this if you want test a specific task , example: LEval-data/Closed-ended-tasks/coursera.jsonl or LEval-data/Closed-ended-tasks/ ')
    # set this if you do not want to test a specific task
    parser.add_argument('--task_name', type=str, default=None,
                        help='set this if you want test a specific task from huggingface, example: coursera')
    parser.add_argument('--mc_tasks', action='store_true', help='set this if you want to test all multiple choice tasks')
    args = parser.parse_args()


    model_path = args.model_name
    data_save_path = f"Predictions/{args.metric}/{model_path}"
    # input(f"Your prediction file will be saved to: {data_save_path}  , press enter to confirm...")

    from mosaic import get_model, Config
    config = Config(
        model_name=model_path,
        reqs_num=1,
        max_context_len=args.max_context_len,
        max_gen_len=max_new_tokens,
        sink_size=args.sink_size,
        local_size=args.local_size,
        sparse=args.sparse,
        metadata_method=args.metadata_method,
        block_size=args.block_size,
        budget=args.budget,
        mode=args.mode,
        skip_streaming_head=args.skip_streaming_head,
        use_dynamic_block_size=args.use_dynamic_block_size,
        main_device=args.device
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = get_model(config)
    model = model.eval()

    key_data_pairs = {}
    build_key_data_pairs(args, key_data_pairs, data_save_path)
    sys.exit(main())
