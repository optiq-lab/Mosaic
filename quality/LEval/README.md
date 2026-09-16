# L-Eval (vendored)

This directory is a copy of [OpenLMLab/LEval](https://github.com/OpenLMLab/LEval),
the long-context evaluation suite by the L-Eval authors.

**License: GPL-3.0.** See [`LICENSE`](LICENSE) for the full text. This is the
only GPL-licensed component in this repository — everything else is either
original to Mosaic, MIT (LongBench), Apache-2.0 (RULER), or BSD-3 (FBGEMM).
Anyone redistributing this repository must comply with GPL-3.0 for this
directory, including making its source available.

## What Mosaic changed

Only two files differ from upstream:

- **`Baselines/model.py`** — switched from the upstream Hugging Face baseline
  loop to Mosaic. The Mosaic-specific arguments (`--sparse`, `--metadata_method`,
  `--block_size`, `--budget`, `--mode`, `--skip_streaming_head`,
  `--use_dynamic_block_size`) were added to the argparse block, and the model is
  now built via `from mosaic import get_model, Config` instead of
  `AutoModelForCausalLM`.
- **`run.sh`** — rewritten to sweep Mosaic's `block` and `mosaic` configurations
  over the 13 open-ended tasks and to call `Evaluation/auto_eval.py` on the
  resulting prediction files.

Everything else (`Evaluation/`, `Tools/`, `Baselines-lightllm/`, the remaining
`Baselines/*.py`) is unmodified upstream code, kept so that the harness runs
as-is.

## Datasets

The L-Eval dataset itself is **not** bundled. The harness pulls it from the
Hugging Face hub at run time (`load_dataset("L4NLP/LEval", <task>)` — see
`Baselines/LEval_config.py`), so `run.sh` needs network access on first run.
