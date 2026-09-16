import torch
import json
from mosaic import get_model, Config
from transformers import AutoTokenizer
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--model_name", type=str, required=True, help="short model name (data dir / predictor weights)")
parser.add_argument("--model_path", type=str, default=None, help="real model path/ID for from_pretrained (default: --model_name)")
parser.add_argument("--bsz", type=int, required=True, help="batch size")
parser.add_argument("--max_length", type=int, required=True, help="sequence length")


parser.add_argument("--sparse", type=str, default="block", choices=["full", "block", "mosaic"], help="sparse strategy: full / block / mosaic")
parser.add_argument("--metadata_method", type=str, default="quest", choices=["quest", "mean", "infllm"], help="block metadata aggregation: quest (max/min) / mean / infllm (top-2 representative keys)")
parser.add_argument("--mode", type=str, default="cpu", help="execution backend: cpu / gpu / Uniform_allocation / Length-based_allocation / Dynamic_allocation")

parser.add_argument("--block_size", type=int, default=16, help="block size")
parser.add_argument("--budget", type=float, default="-1", help="attention budget")
parser.add_argument("--skip_streaming_head", type=bool, default=True, help="skip streaming head")
parser.add_argument("--use_dynamic_block_size", type=bool, default=True, help="use dynamic block size")

parser.add_argument("--dataset", type=str, default="NS1", help="dataset")
parser.add_argument("--dataset_length", type=str, default="128K", help="dataset_length")

args = parser.parse_args()



max_gen_len = 512

config = Config(
    model_name=args.model_name,
    model_path=args.model_path,
    reqs_num=args.bsz,
    max_context_len=args.max_length,
    max_gen_len=max_gen_len,
    sparse=args.sparse,
    metadata_method=args.metadata_method,
    mode=args.mode,

    block_size=args.block_size,
    budget = args.budget,

    use_dynamic_block_size = args.use_dynamic_block_size,
    skip_streaming_head = args.skip_streaming_head,
)


file_path = f"data/{args.model_name}/{args.dataset}/{args.dataset_length}.jsonl"
print(args.model_name, file_path)
with open(file_path, "r", encoding="utf-8") as f:
    for _ in range(1):
        first_line = f.readline()
    data = json.loads(first_line)
    prompt = data.get("input")


model = get_model(config)
tokenizer = AutoTokenizer.from_pretrained(args.model_path or args.model_name)

input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(config.main_device)
inputs = [input_ids for i in range(config.reqs_num)]

res = model.batch_generate(
    inputs,
    max_tokens=64,
    verbose=True
)

decoded = tokenizer.batch_decode(res, skip_special_tokens=True)
for i, text in enumerate(decoded):
    print(f"Output {i}: {text}")
