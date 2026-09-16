from datasets import load_dataset
from transformers import AutoTokenizer, Glm4MoeForCausalLM
import torch
from tqdm import tqdm
import os
import random
import argparse
import gc


def glm4_5_build_prompt(ds) -> str:
    """Build a GLM-4.5 formatted prompt for LongBench-v2."""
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
    text = (
        template.replace('$DOC$', ds['context'].strip())
        .replace('$Q$', ds['question'].strip())
        .replace('$C_A$', ds['choice_A'].strip())
        .replace('$C_B$', ds['choice_B'].strip())
        .replace('$C_C$', ds['choice_C'].strip())
        .replace('$C_D$', ds['choice_D'].strip())
    )
    # GLM-4.5 chat format: [gMASK]<sop><|user|>...<|assistant|>...
    return f"[gMASK]<sop><|user|>\n{text}/nothink<|assistant|>\n<think></think>"


parser = argparse.ArgumentParser()
parser.add_argument("--data_filename", type=str, default="data/GLM-4.5-Air")
parser.add_argument("--window_size", type=int, default=256)
parser.add_argument("--sink_size", type=int, default=64)
parser.add_argument("--model_name", type=str, default="GLM-4.5-Air", help="short model name (dispatch / data dirs)")
parser.add_argument("--model_path", type=str, default=None, help="real model path/ID for from_pretrained (default: --model_name)")
parser.add_argument("--metadata_method", type=str, default="quest", choices=["quest"])  # glm4_5.py collects quest features only
parser.add_argument("--mode", type=str, default="train", choices=["train", "validate"])
parser.add_argument("--rel_error", type=float, default=0.1)
parser.add_argument("--min_len", type=int, default=127_000, help="min sampled sequence length")
parser.add_argument("--max_len", type=int, default=128_000, help="max sampled sequence length")
args = parser.parse_args()

data_filename = args.data_filename
window_size = args.window_size
sink_size = args.sink_size
model_name = args.model_name
model_path = args.model_path or model_name
metadata_method = args.metadata_method
mode = args.mode
rel_error = args.rel_error
min_len = args.min_len
max_len = args.max_len
os.makedirs(data_filename, exist_ok=True)

# ~200GB in bf16 — device_map="auto" spreads the decoder layers across GPUs.
print(f"[INFO] Loading model with device_map='auto' (model is ~200GB, {torch.cuda.device_count()} GPUs)")
model = Glm4MoeForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    trust_remote_code=True,
    attn_implementation="flash_attention_2",
    device_map="auto",
)

model.eval()
gc.collect()
torch.cuda.empty_cache()

# Setup: patch attention for data collection (no EP — layers already distributed)
from glm4_5 import patch_model_for_collection

data_file = f"{data_filename}/{metadata_method}/data_{mode}.txt"
os.makedirs(f"{data_filename}/{metadata_method}", exist_ok=True)
if os.path.exists(data_file):
    os.remove(data_file)

patch_model_for_collection(
    model,
    data_filename=data_file,
    window_size=window_size,
    sink_size=sink_size,
    rel_error=rel_error,
)

for i in range(torch.cuda.device_count()):
    mem_alloc = torch.cuda.memory_allocated(i) / (1024**3)
    mem_total = torch.cuda.get_device_properties(i).total_memory / (1024**3)
    print(f"[INFO] GPU {i}: {mem_alloc:.1f} GB allocated / {mem_total:.0f} GB total")

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True, trust_remote_code=True)
ds = load_dataset('THUDM/LongBench-v2', split='train')

index_file = f"{data_filename}/{mode}_indices.txt"
if not os.path.exists(index_file):
    raise FileNotFoundError(
        f"Index file not found: {index_file}. "
        f"Run create_idx.py first:\n"
        f"  python create_idx.py --model_name {model_name} --model_path {model_path} "
        f"--data_filename {data_filename} --train_load_num 50 --validate_load_num 1"
    )

indices = []
with open(index_file, "r") as f:
    indices = [int(line.strip()) for line in f]

print(f"[INFO] Collecting data for '{mode}' set ({len(indices)} samples) ...")

main_device = torch.device("cuda:0")

for idx in tqdm(indices):
    prompt = glm4_5_build_prompt(ds[idx])
    input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to(main_device)
    with torch.no_grad():
        length = random.randint(min_len, max_len)
        outputs = model(
            input_ids=input_ids[:, :length + sink_size + window_size],
            use_cache=False,
            return_dict=True,
            logits_to_keep=1,
        )

print(f"[INFO] Done. Data saved to {data_file}")
