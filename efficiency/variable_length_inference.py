import torch
import json
import random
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


parser.add_argument("--min_random_length", type=int, default=1000, help="min random length")
parser.add_argument("--max_random_length", type=int, default=32768, help="max random length")
parser.add_argument("--max_gen_len", type=int, default=64, help="max generation length")
parser.add_argument("--seed", type=int, default=42, help="random seed for reproducibility")

args = parser.parse_args()

random.seed(args.seed)
max_gen_len = 64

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
data_lines = []
with open(file_path, "r", encoding="utf-8") as f:
    for line in f:
        data_lines.append(json.loads(line))

tokenizer = AutoTokenizer.from_pretrained(args.model_path or args.model_name)

inputs = []

if len(data_lines) == 0:
    raise ValueError(f"No data found in {file_path}")

# Each data file holds a single sample; we always use it and only vary the length.
data = data_lines[0]
prompt = data.get("input", "")
full_input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(config.main_device)

max_valid_length = min(args.max_random_length, full_input_ids.shape[1], args.max_length)
if max_valid_length < 1:
    raise ValueError("Invalid max length computed from input and args")
min_valid_length = min(args.min_random_length, max_valid_length)

for _ in range(config.reqs_num):
    target_length = random.randint(min_valid_length, max_valid_length)
    inputs.append(full_input_ids[:, :target_length])


model = get_model(config)
res = model.batch_generate(
    inputs,
    max_tokens=args.max_gen_len,
    verbose=True
)
