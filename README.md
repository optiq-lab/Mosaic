# Mosaic: Efficient CPU–GPU Coordinated Block-Sparse Attention for Long-Context Decoding

Mosaic is built on three key insights: **output-aware KV budgeting**, **head-specific and granularity-aware sparse configuration**, and **cross-device coordinated execution** for sparse attention over CPU-resident KV caches. Guided by these insights, Mosaic combines a lightweight head-property predictor, a granularity-budget selector, and a priority-based scheduler to jointly optimize budget allocation, sparse configuration, and CPU-GPU execution overlap. This co-design enables hybrid sparse attention to achieve both **accuracy** and **system efficiency** in long-context inference.

## Overview

![Figure](./figure/overview.png)

At each decoding step, after the query vector is generated, the GPU-side predictor first estimates the key sparse properties of each head:

1. **For streaming heads**, Mosaic directly computes attention outputs from the small default KV subset retained on the GPU as the final output.
2. **For retrieval heads**, the predicted properties are transferred to the CPU over PCIe, where the selector determines the optimal top-k selection granularity, KV budget, and priority score ( V ).
3. The **CPU-side scheduler** then orders tasks by priority, and the CPU and GPU, as independent compute units, fetch tasks from a unified queue for parallel execution.
4. Each retrieval head performs top-k selection and sparse attention using the chosen granularity and budget, and its result is fused with the attention output from the default retained KV to produce the final output.

## Environment

**Python** 3.10, **CUDA** 12.8. Two conda environments are used: `mosaic` for the library and the efficiency benchmarks, and
`mosaic-quality` for L-Eval / LongBench / RULER. Both start from `install.sh`; the second adds
`quality/install.sh`.

| Path | Contents |
| --- | --- |
| `mosaic/` | the library: the CPU/GPU attention kernels, block metadata (`quest` / `mean` / `infllm`), the KV cache, the scheduler, and the models for Llama 3, Qwen2.5 and GLM-4.5-Air |
| `efficiency/` | fixed- and variable-length throughput benchmarks |
| `predict/` | predictor data collection and training, plus the shipped weights under `predict/data/` |
| `quality/` | the vendored L-Eval, LongBench and RULER harnesses |
| `figure/` | the overview figure |

## Configuration

Unified configuration for model, attention, and sparse execution:

- **Base Model/Runtime Settings:**
  - `model_name` (str): Short model name.
  - `model_path` (str): Model path or Hugging Face id passed to `from_pretrained`.
  - `reqs_num` (int): Number of requests (batch size).
  - `max_context_len` (int): Maximum input context length, aligned to a multiple of 32.
  - `max_gen_len` (int): Effective generation length used by runtime logic.
  - `sink_size` (int): Sink token count for attention.
  - `local_size` (int): Local attention window size.
  - `sparse` (str): Sparse strategy, one of `"full"`, `"block"`, or `"mosaic"`.
- **Block Sparse Settings:**
  - `metadata_method` (str): Per-block metadata aggregation for block-sparse selection: `"quest"`, `"mean"` or `"infllm"`. Only used when `sparse` is `"block"` or `"mosaic"`.
  - `block_size` (int): Block size used by block-based sparse selection.
  - `budget` (float): Sparse budget ratio — the constant fraction of blocks per head that block mode attends to.
- **Mosaic Sparse Settings:**
  - `blk_list` (sequence[int]): Candidate block sizes whose metadata tables are allocated at prefill.
  - `use_dynamic_block_size` (bool): Enables dynamic block size in mosaic mode.
  - `skip_streaming_head` (bool): Whether to skip streaming heads in mosaic mode.
  - `mode` (str): Attention mode, e.g., `"cpu"`, `"gpu"`, `"Uniform_allocation"`, `"Length-based_allocation"`, `"Dynamic_allocation"`.
  - `rel_error` (float): Relative error tolerance for budget allocation.
- **Device:**
  - `main_device` (str or torch.device): Primary device for the cache, embeddings, and outputs.
  - `parallel_devices` (sequence): Devices used for tensor-parallel work. Defaults to every visible CUDA device.

The compute dtype is fixed to `torch.bfloat16`.

## Predictor

For each target model we train a dedicated predictor. The full pipeline —
collecting statistics over the target model, then training — is dominated by
data collection, which is slow: it is estimated to take up to 8 hours, while
the training loop itself needs only 2–4 minutes.
You can directly use the pre-trained predictor with weights and normalization
parameters stored in the `predict/data` directory.

To train a predictor for another metadata method or model, run:

```bash
cd predict
bash run_loop.sh Llama-3.1-8B-Instruct mean meta-llama/Llama-3.1-8B-Instruct
bash run_loop.sh Qwen2.5-7B-Instruct infllm Qwen/Qwen2.5-7B-Instruct
```

## Quick Start

```bash
git clone https://github.com/Heappp/Mosaic.git
cd Mosaic

conda create -yn mosaic python=3.10
conda activate mosaic
conda install -y -c conda-forge cuda-nvcc=12.8 cuda-cudart-dev=12.8

bash install.sh
```

## Efficiency Evaluation

All experiments are conducted on a cloud server equipped with an **AMD EPYC 7V13 CPU**, 24 CPU cores, 220 GB of host memory, and an estimated memory bandwidth of 57 GB/s, along with an **NVIDIA A100 GPU** with 80 GB of memory. The CPU and GPU communicate over PCIe 4.0 with a theoretical peak bandwidth of 32 GB/s. We dedicate 20 CPU cores to sparse attention computation.

```bash
cd efficiency
bash fixed.sh      # fixed sequence length
bash variable.sh   # variable sequence length
```

## Quality Evaluation

### 1. Install Dependencies

```bash
cd quality && bash install.sh
```

### 2. L-eval [[Link]](https://github.com/OpenLMLab/LEval)

On L-Eval, we use all 13 open-ended tasks.

```bash
cd LEval
bash run.sh
```

### 3. LongBench [[Link]](https://github.com/THUDM/LongBench/tree/main/LongBench)

On LongBench, we exclude tasks overlapping with L-Eval and retain 14 tasks(9 English,4 Chinese,and 1 code), using only samples longer than 8K tokens.

```bash
cd LongBench
bash run.sh
```

### 4. RULER [[Link]](https://github.com/NVIDIA/RULER)

On RULER, we use all 13 tasks and sample 100 instances per task. We synthesize
datasets with target lengths of 8K, 16K, 32K, 64K and 128K tokens.

- Download data:

  ```bash
  cd RULER/scripts/data/synthetic/json/
  python download_paulgraham_essay.py
  bash download_qa_dataset.sh
  ```

- Run:

  ```bash
  cd RULER/scripts
  bash loop.sh
  ```

## Acknowledgements

We thank the FBGEMM, L-Eval, LongBench and RULER authors for releasing their
work openly; L-Eval, LongBench and RULER provide the evaluation harnesses this
project builds on, and FBGEMM supplies the bfloat16 conversion kernels used by
the attention operator.
