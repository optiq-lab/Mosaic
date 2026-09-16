from datasets import load_dataset
from transformers import AutoTokenizer
import torch
from tqdm import tqdm
import os
import random
import argparse


def llama3_build_prompt(ds) -> str:
    template = """Please read the following text and answer the question below.

    <text>
    $DOC$
    </text>

    What is the correct answer to this question: $Q$
    Choices:
    (A) $C_A$
    (B) $C_B$
    (C) $C_C$
    (D) $C_D$

    """
    text = template.replace('$DOC$', ds['context'].strip()).replace('$Q$', ds['question'].strip()).replace('$C_A$', ds['choice_A'].strip()).replace('$C_B$', ds['choice_B'].strip()).replace('$C_C$', ds['choice_C'].strip()).replace('$C_D$', ds['choice_D'].strip())

    return f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

def qwen2_build_prompt(ds) -> str:
    template = """Please read the following text and answer the question below.

    <text>
    $DOC$
    </text>

    What is the correct answer to this question: $Q$
    Choices:
    (A) $C_A$
    (B) $C_B$
    (C) $C_C$
    (D) $C_D$

    """
    text = template.replace('$DOC$', ds['context'].strip()).replace('$Q$', ds['question'].strip()).replace('$C_A$', ds['choice_A'].strip()).replace('$C_B$', ds['choice_B'].strip()).replace('$C_C$', ds['choice_C'].strip()).replace('$C_D$', ds['choice_D'].strip())
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"



parser = argparse.ArgumentParser()
parser.add_argument("--data_filename", type=str, default="data/Llama-3.1-8B-Instruct")
parser.add_argument("--window_size", type=int, default=256)
parser.add_argument("--sink_size", type=int, default=16)
parser.add_argument("--model_name", type=str, default="Llama-3.1-8B-Instruct", help="short model name (dispatch / data dirs)")
parser.add_argument("--model_path", type=str, default=None, help="real model path/ID for from_pretrained (default: --model_name)")
parser.add_argument("--metadata_method", type=str, default="quest", choices=["quest", "mean", "infllm"])
parser.add_argument("--mode",  type=str, default="train", choices=["train", "validate"])
parser.add_argument("--rel_error",  type=float, default=0.1)
parser.add_argument("--min_len", type=int, default=127_000, help="min sampled sequence length")
parser.add_argument("--max_len", type=int, default=128_000, help="max sampled sequence length")
args = parser.parse_args()


data_filename = args.data_filename
window_size = args.window_size
sink_size = args.sink_size
device = "cuda:0"
model_name = args.model_name
model_path = args.model_path or model_name
metadata_method = args.metadata_method
mode = args.mode
rel_error = args.rel_error
min_len = args.min_len
max_len = args.max_len
os.makedirs(data_filename, exist_ok=True)


if "Llama-3" in model_name:
    from llama3 import LlamaForCausalLM
    model = LlamaForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        # flash_attention_2 is required for 128K prefill: sdpa's causal mask is [L, L] (~30 GB).
        attn_implementation="flash_attention_2"
    ).to(device)
    build_prompt = llama3_build_prompt
elif "Qwen2" in model_name:
    from qwen2 import Qwen2ForCausalLM
    model = Qwen2ForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        # see Llama branch above for why flash_attention_2 is required
        attn_implementation="flash_attention_2"
    ).to(device)
    build_prompt = qwen2_build_prompt

model.eval()
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)


data_file = f"{data_filename}/{metadata_method}/data_{mode}.txt"
os.makedirs(f"{data_filename}/{metadata_method}", exist_ok=True)
# Truncate so "append" cannot mix in rows from an earlier method or sampling.
if os.path.exists(data_file):
    os.remove(data_file)

for name, module in model.named_modules():
    if hasattr(module, "q_proj") and hasattr(module, "k_proj") and hasattr(module, "v_proj"):
        module.data_filename = data_file
        module.window_size = window_size
        module.sink_size = sink_size
        module.rel_error = rel_error
        module.metadata_method = metadata_method

ds = load_dataset('THUDM/LongBench-v2', split='train')
indices = []
with open(f"{data_filename}/{mode}_indices.txt", "r") as f:
    indices = [int(line.strip()) for line in f]

for idx in tqdm(indices):
    input_ids = tokenizer(build_prompt(ds[idx]), return_tensors="pt")["input_ids"].to(device)
    with torch.no_grad():
        length = random.randint(min_len, max_len)
        outputs = model(input_ids=input_ids[:, :length + sink_size + window_size], use_cache=False, return_dict=True, logits_to_keep=1)
