import torch
from pathlib import Path
from typing import Optional, Sequence, Union


class Config:
    """
    Unified configuration for model, attention, and sparse execution.

    Attributes:
        Base model/runtime settings:
            model_name (str): Short model name (the last path segment of the
                given name, e.g. "Llama-3.1-8B-Instruct"). Used for model
                dispatch and to derive the predictor weight directory:
                <repo>/predict/data/<model_name>/<metadata_method>.
            model_path (str): Real model path/ID used for from_pretrained.
                Defaults to the original ``model_name`` argument, so old
                callers that pass a full HF id keep loading the same model.
            reqs_num (int): Number of requests (batch size).
            max_context_len (int): Maximum input context length, aligned to a multiple of 32.
            max_gen_len (int): Effective generation length used by runtime logic.
            sink_size (int): Sink token count for attention.
            local_size (int): Local attention window size.
            sparse (str): Sparse strategy, e.g., "full", "block", or "mosaic".

        Block sparse settings (block mode only):
            metadata_method (str): Per-block metadata aggregation for
                block-sparse selection: "quest", "mean" or "infllm".
            block_size (int): Block size used by block-based sparse selection.
                Block mode decodes with this one size, so it drives a single
                metadata table (see blk_list below).
            budget (float): Sparse budget ratio -- the constant fraction of
                blocks per head that block mode attends to. Unused in mosaic
                mode, where the NN supplies the per-layer budget.

        Mosaic sparse settings:
            blk_list (sequence[int]): Candidate block sizes whose metadata
                tables are allocated at prefill (cache.py offload_kv / C++
                init_tables); the decode block size is chosen among them.
                Mosaic-mode only -- block mode derives its single table from
                block_size and ignores this. Default covers the standard set;
                each extra granularity costs host pinned memory.
            use_dynamic_block_size (bool): Enables dynamic block size in mosaic mode.
            skip_streaming_head (bool): Whether to skip streaming heads in mosaic mode.
            mode (str): Attention mode, e.g., "cpu", "gpu", "Uniform_allocation",
                "Length-based_allocation", "Dynamic_allocation".
            rel_error (float): Relative error tolerance for budget allocation.

        Device:
            main_device (torch.device): Primary device for cache, embeddings, and outputs.
            parallel_devices (list[torch.device]): Devices used for tensor parallel work.
    """

    def __init__(
        self,
        model_name: str,
        model_path: Optional[str] = None,
        reqs_num: int = 1,
        max_context_len: int = 128 * 1024,
        max_gen_len: int = 256,
        sink_size: int = 64,
        local_size: int = 256,
        sparse: str = "full",
        metadata_method: str = "quest",

        block_size: int = 16,
        budget: float = 0.05,
        blk_list: Optional[Sequence[int]] = None,

        mode: str = "cpu",
        rel_error: float = 0.1,
        use_dynamic_block_size: bool = True,
        skip_streaming_head: bool = True,

        main_device: Union[str, torch.device] = "cuda:0",
        parallel_devices: Optional[
            Union[str, torch.device, Sequence[Union[str, torch.device]]]
        ] = None,
    ):

        self.model_name = Path(model_name).name if "/" in model_name else model_name
        self.model_path = model_path if model_path is not None else model_name
        self.reqs_num = reqs_num
        self.max_context_len = ((max_context_len + 31) // 32) * 32
        self.max_gen_len = max_gen_len + local_size + 128
        self.sink_size = sink_size
        self.local_size = local_size
        self.sparse = sparse
        self.metadata_method = metadata_method

        # Block sparse settings
        self.block_size = block_size
        self.budget = budget

        self.mode = mode
        self.rel_error = rel_error
        self.use_dynamic_block_size = use_dynamic_block_size
        self.skip_streaming_head = skip_streaming_head

        normalized_parallel_devices = self._normalize_devices(parallel_devices)
        self.main_device = torch.device(main_device)
        self.parallel_devices = normalized_parallel_devices or [self.main_device]
        if self.main_device not in self.parallel_devices:
            self.parallel_devices.insert(0, self.main_device)

        # Only bf16 is supported for now
        self.dtype = torch.bfloat16

        self.predict_net_path = (
            Path(__file__).resolve().parent.parent.parent
            / "predict" / "data" / self.model_name / self.metadata_method
        )

        self.blk_list = torch.tensor(
            blk_list if blk_list is not None else [16, 32, 64, 128],
            dtype=torch.int32,
        )
        self.offload_flag = torch.ones_like(self.blk_list, dtype=torch.bool)

        if self.sparse not in ("full", "block", "mosaic"):
            raise ValueError(
                f"Unknown sparse strategy: {self.sparse!r} "
                "(expected 'full', 'block', or 'mosaic')"
            )
        if self.metadata_method not in ("quest", "mean", "infllm"):
            raise ValueError(
                f"Unknown metadata method: {self.metadata_method!r} "
                "(expected 'quest', 'mean', or 'infllm')"
            )

    @staticmethod
    def _normalize_devices(
        devices: Optional[Union[str, torch.device, Sequence[Union[str, torch.device]]]],
    ) -> Optional[list[torch.device]]:
        if devices is None:
            if torch.cuda.is_available():
                return [
                    torch.device(f"cuda:{idx}")
                    for idx in range(torch.cuda.device_count())
                ]
            return None
        if isinstance(devices, (str, torch.device)):
            devices = [devices]
        normalized = [torch.device(device) for device in devices]
        if not normalized:
            raise ValueError("parallel_devices must contain at least one device.")
        return normalized

    def display(self):
        """Print all configuration attributes in sorted order."""
        print("Current Config:")
        for k, v in sorted(vars(self).items()):
            print(f"  {k}: {v}")
