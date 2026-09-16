import os
from datasets import load_dataset
import torch
import json
from transformers import AutoTokenizer, LlamaTokenizer, LlamaForCausalLM, AutoModelForCausalLM
from tqdm import tqdm
import numpy as np
import random
import argparse
import torch.distributed as dist
import torch.multiprocessing as mp


def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default=None)
    parser.add_argument('--e', action='store_true', help="Evaluate on LongBench-E")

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

    return parser.parse_args(args)

# This is the customized building prompt for chat models
def build_chat(tokenizer, prompt, model_name):
    if  "Llama-3.1" in model_name:
        prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    elif "Qwen2.5" in model_name:
        prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    return prompt



def post_process(response, model_name):
    if "xgen" in model_name:
        response = response.strip().replace("Assistant:", "")
    elif "internlm" in model_name:
        response = response.split("<eoa>")[0]
    return response

def get_pred(rank, world_size, data, max_length, max_gen, prompt_format, dataset, device, model_name, model2path, out_path, args):
    device = torch.device(f'cuda:{rank}')
    model, tokenizer = load_model_and_tokenizer(model2path[model_name], model_name, args)
    for json_obj in tqdm(data):
        
        #  we only evaluate on samples with length greater than 8k in LongBench-E
        if json_obj["length"] < 8000:
            continue
        prompt = prompt_format.format(**json_obj)
        # truncate to fit max_length (we suggest truncate in the middle, since the left and right side may contain crucial instructions)
        tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt").input_ids[0]
        if "chatglm3" in model_name:
            tokenized_prompt = tokenizer(prompt, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids[0]
        if len(tokenized_prompt) > max_length:
            half = int(max_length/2)
            prompt = tokenizer.decode(tokenized_prompt[:half], skip_special_tokens=True)+tokenizer.decode(tokenized_prompt[-half:], skip_special_tokens=True)
        if dataset not in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]: # chat models are better off without build prompts on these tasks
            prompt = build_chat(tokenizer, prompt, model_name)
        if "chatglm3" in model_name:
            if dataset in ["trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"]:
                input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
            else:
                input = prompt.to(device)
        else:
            input = tokenizer(prompt, truncation=False, return_tensors="pt").to(device)
        context_length = input.input_ids.shape[-1]

        output = model.generate(
            input.input_ids,
            max_tokens=max_gen,
            verbose=False
        )[0]
        pred = tokenizer.decode(output, skip_special_tokens=True)

        pred = post_process(pred, model_name)
        with open(out_path, "a", encoding="utf-8") as f:
            json.dump({"pred": pred, "answers": json_obj["answers"], "all_classes": json_obj["all_classes"], "length": json_obj["length"]}, f, ensure_ascii=False)
            f.write('\n')
    # dist.destroy_process_group()

def seed_everything(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)

def load_model_and_tokenizer(path, model_name, args):
    from mosaic import get_model, Config
    config = Config(
        model_name=path,
        reqs_num=1,
        max_context_len=args.max_context_len,
        max_gen_len=512,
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
    model = get_model(config)
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    model = model.eval()
    return model, tokenizer

if __name__ == '__main__':
    seed_everything(42)
    args = parse_args()
    world_size = torch.cuda.device_count()
    mp.set_start_method('spawn', force=True)

    model2path = json.load(open("config/model2path.json", "r"))
    model2maxlen = json.load(open("config/model2maxlen.json", "r"))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_name = args.model_name
    # define your model
    max_length = model2maxlen[model_name]
    if args.e:
        # datasets = ["qasper", "multifieldqa_en", "repobench-p", "samsum", "hotpotqa", "2wikimqa", "gov_report", "multi_news", \
        #     "trec", "triviaqa", "passage_count", "passage_retrieval_en", "lcc"]
        datasets = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "multi_news", "triviaqa", "samsum", \
                    "passage_count", "passage_retrieval_en", "lcc"]
    else:
        # datasets = ["narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh", "hotpotqa", "2wikimqa", "musique", \
        #             "dureader", "gov_report", "qmsum", "multi_news", "vcsum", "trec", "triviaqa", "samsum", "lsht", \
        #             "passage_count", "passage_retrieval_en", "passage_retrieval_zh", "lcc", "repobench-p"]
        datasets = ["musique", "dureader", "qmsum", "vcsum"]


    # we design specific prompt format and max generation length for each task, feel free to modify them to optimize model output
    dataset2prompt = json.load(open("config/dataset2prompt.json", "r"))
    dataset2maxlen = json.load(open("config/dataset2maxlen.json", "r"))
    # predict on each dataset
    if not os.path.exists("pred"):
        os.makedirs("pred")
    if not os.path.exists("pred_e"):
        os.makedirs("pred_e")
    for dataset in datasets:
        if args.e:
            data = load_dataset('THUDM/LongBench', f"{dataset}_e", split='test')
            if not os.path.exists(f"pred_e/{model_name}"):
                os.makedirs(f"pred_e/{model_name}")
            out_path = f"pred_e/{model_name}/{dataset}.jsonl"
        else:
            data = load_dataset('THUDM/LongBench', dataset, split='test')
            if not os.path.exists(f"pred/{model_name}"):
                os.makedirs(f"pred/{model_name}")
            out_path = f"pred/{model_name}/{dataset}.jsonl"
        prompt_format = dataset2prompt[dataset]
        max_gen = dataset2maxlen[dataset]
        data_all = [data_sample for data_sample in data]
        get_pred(0, world_size, data_all, max_length, max_gen, prompt_format, dataset, device, model_name, model2path, out_path, args)

        # prompt_format = dataset2prompt[dataset]
        # max_gen = dataset2maxlen[dataset]
        # data_all = [data_sample for data_sample in data]
        # data_subsets = [data_all[i::world_size] for i in range(world_size)]
        # processes = []
        # for rank in range(world_size):
        #     p = mp.Process(target=get_pred, args=(rank, world_size, data_subsets[rank], max_length, \
        #                 max_gen, prompt_format, dataset, device, model_name, model2path, out_path, args))
        #     p.start()
        #     processes.append(p)
        # for p in processes:
        #     p.join()
