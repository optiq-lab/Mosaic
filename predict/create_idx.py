from datasets import load_dataset
from transformers import AutoTokenizer
import argparse
import os

parser = argparse.ArgumentParser()
parser.add_argument("--data_filename", type=str, default="data/Llama-3.1-8B-Instruct")
parser.add_argument("--model_name", type=str, default="Llama-3.1-8B-Instruct")
parser.add_argument("--model_path", type=str, default=None, help="real model path/ID for the tokenizer (default: --model_name)")
parser.add_argument("--train_load_num", type=int, default=50)
parser.add_argument("--validate_load_num", type=int, default=1)
args = parser.parse_args()
data_filename = args.data_filename

os.makedirs(data_filename, exist_ok=True)

ds = load_dataset('THUDM/LongBench-v2', split='train')

model_name = args.model_name
model_path = args.model_path or model_name
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)

tokenizer.pad_token = tokenizer.eos_token

def tokenize_and_get_length(example):
    enc = tokenizer(example["context"], truncation=False, padding=False)
    return {"length": len(enc["input_ids"])}

ds = ds.map(tokenize_and_get_length, batched=False, num_proc=24)
sorted_indices = sorted(enumerate(ds["length"]), key=lambda x: x[1])


# Collect the shortest samples longer than 128K tokens (sorted_indices is ascending).
train_load_num = args.train_load_num
validate_load_num = args.validate_load_num
total_num = train_load_num + validate_load_num
saved_indices = []

for i, length in sorted_indices:
    if length > 128 * 1024:
        saved_indices.append(i)
        total_num -= 1
    if total_num == 0:
        break

with open(f"{data_filename}/train_indices.txt", "w") as f:
    for i, idx in enumerate(saved_indices[:train_load_num]):
        f.write(f"{idx}\n")

with open(f"{data_filename}/validate_indices.txt", "w") as f:
    for i, idx in enumerate(saved_indices[train_load_num:]):
        f.write(f"{idx}\n")

print(f"Train samples: {len(saved_indices[:train_load_num])}")
print(f"Test samples: {len(saved_indices[train_load_num:])}")
