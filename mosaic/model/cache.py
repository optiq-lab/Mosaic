import torch
import torch.nn as nn
import flashinfer
from flashinfer.cascade import get_cascade_module
from mosaic.utils.cogfig import Config
from mosaic.model.predictor import predictor
from mosaic.model.metadata import build_metadata
from mosaic.attention._attention import attention, Block_attention, Mosaic_attention


class FullCache(torch.nn.Module):
    """Full attention cache: every KV token is attended to with exact (non-sparse)
    attention. The sink and local windows live on the GPU (flashinfer paged KV),
    the offloaded prefix lives on the CPU. This is the 'full' sparse strategy."""

    def __init__(self, config, my_config: Config):
        super().__init__()
        self.config = config
        self.my_config = my_config
        self.main_device = self.my_config.main_device
        self.kv_dtype = self.my_config.dtype

        self.layers_num = self.config.num_hidden_layers
        self.head_dim = getattr(self.config, "head_dim", self.config.hidden_size // self.config.num_attention_heads)
        self.kv_head_num = self.config.num_key_value_heads
        self.query_head_num = self.config.num_attention_heads

        self.curr_reqs = 0
        self.offload_length = torch.zeros(self.my_config.reqs_num, dtype=torch.int32, device=self.main_device)
        self.seen_tokens = torch.zeros(self.my_config.reqs_num, dtype=torch.int32, device=self.main_device)

        # flashinfer for sink kv cache
        self.kv_cache_sink = [torch.zeros(self.my_config.reqs_num, 2, self.kv_head_num, self.my_config.sink_size, self.head_dim, device=self.main_device, dtype=self.kv_dtype) for _ in range(self.layers_num)]
        self.kv_page_indices_sink = torch.arange(self.my_config.reqs_num, dtype=torch.int32, device=self.main_device)
        self.kv_page_indptr_sink = torch.arange(self.my_config.reqs_num + 1, dtype=torch.int32, device=self.main_device)
        self.kv_last_page_len_sink = torch.zeros(self.my_config.reqs_num, dtype=torch.int32, device=self.main_device)
        self.workspace_buffer_sink = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=self.main_device)
        self.flash_infer_sink = flashinfer.BatchDecodeWithPagedKVCacheWrapper(self.workspace_buffer_sink, "HND", use_tensor_cores=True)

        # flashinfer for local kv cache
        self.kv_cache_local = [torch.zeros(self.my_config.reqs_num, 2, self.kv_head_num, self.my_config.max_gen_len, self.head_dim, device=self.main_device, dtype=self.kv_dtype) for _ in range(self.layers_num)]
        self.kv_page_indices_local = torch.arange(self.my_config.reqs_num, dtype=torch.int32, device=self.main_device)
        self.kv_page_indptr_local = torch.arange(self.my_config.reqs_num + 1, dtype=torch.int32, device=self.main_device)
        self.kv_last_page_len_local = torch.zeros(self.my_config.reqs_num, dtype=torch.int32, device=self.main_device)
        self.workspace_buffer_local = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=self.main_device)
        self.flash_infer_local = flashinfer.BatchDecodeWithPagedKVCacheWrapper(self.workspace_buffer_local, "HND", use_tensor_cores=True)

        # output buffers
        self.offload_output = torch.zeros(self.my_config.reqs_num, self.query_head_num, self.head_dim, dtype=self.kv_dtype, device=self.main_device)
        self.offload_lse = torch.zeros(self.my_config.reqs_num, self.query_head_num, dtype=torch.float32, device=self.main_device)
        self.gpu_output = torch.zeros(self.my_config.reqs_num, self.query_head_num, self.head_dim, dtype=self.kv_dtype, device=self.main_device)
        self.gpu_lse = torch.zeros(self.my_config.reqs_num, self.query_head_num, dtype=torch.float32, device=self.main_device)
        self.gpu_output_sink = torch.zeros(self.my_config.reqs_num, self.query_head_num, self.head_dim, dtype=self.kv_dtype, device=self.main_device)
        self.gpu_lse_sink = torch.zeros(self.my_config.reqs_num, self.query_head_num, dtype=torch.float32, device=self.main_device)
        self.gpu_output_local = torch.zeros(self.my_config.reqs_num, self.query_head_num, self.head_dim, dtype=self.kv_dtype, device=self.main_device)
        self.gpu_lse_local = torch.zeros(self.my_config.reqs_num, self.query_head_num, dtype=torch.float32, device=self.main_device)

        self.offload_attention = None
        self.init_attention()


    def init_attention(self):
        self.offload_attention = attention(
            num_layers=self.layers_num,
            num_reqs=self.my_config.reqs_num,
            q_head=self.query_head_num,
            kv_head=self.kv_head_num,
            max_length=self.my_config.max_context_len,
            head_dim=self.head_dim
        )
        self.offload_attention.init()


    def update(self, update_length, req_id):
        # update once (Prefill: if req_id >= 0 and decode: if req_id == -1)
        if req_id >= 0:
            self.offload_length[req_id] = (update_length - self.my_config.sink_size - self.my_config.local_size) // 128 * 128
            self.seen_tokens[req_id] += update_length
            self.kv_last_page_len_sink[req_id] = self.my_config.sink_size
            self.kv_last_page_len_local[req_id] = update_length - self.offload_length[req_id] - self.my_config.sink_size
            self.curr_reqs += 1
        elif req_id == -1:
            assert(update_length == 1)
            self.seen_tokens[:self.curr_reqs] += update_length

            # for sink kv flashinfer
            self.flash_infer_sink.plan(
                self.kv_page_indptr_sink[:self.curr_reqs + 1],
                self.kv_page_indices_sink[:self.curr_reqs],
                self.kv_last_page_len_sink[:self.curr_reqs],
                self.query_head_num,
                self.kv_head_num,
                self.head_dim,
                self.my_config.sink_size,
                data_type=self.kv_dtype,
                q_data_type=self.kv_dtype
            )

            # for local kv flashinfer
            self.kv_last_page_len_local[:self.curr_reqs] += update_length
            self.flash_infer_local.plan(
                self.kv_page_indptr_local[:self.curr_reqs + 1],
                self.kv_page_indices_local[:self.curr_reqs],
                self.kv_last_page_len_local[:self.curr_reqs],
                self.query_head_num,
                self.kv_head_num,
                self.head_dim,
                self.my_config.max_gen_len,
                data_type=self.kv_dtype,
                q_data_type=self.kv_dtype
            )

    def offload_kv(self, query, key, value, req_id, layer_idx):
        # For prefill

        # 1) prepare gpu kv
        start = self.my_config.sink_size
        end = self.my_config.sink_size + self.offload_length[req_id]

        self.kv_cache_sink[layer_idx][req_id:req_id+1, 0, :, :start, :].copy_(key[:, :, 0:start, :])
        self.kv_cache_sink[layer_idx][req_id:req_id+1, 1, :, :start, :].copy_(value[:, :, 0:start, :])

        num_local = self.kv_last_page_len_local[req_id]
        self.kv_cache_local[layer_idx][req_id:req_id+1, 0, :, :num_local, :].copy_(key[:, :, end:, :])
        self.kv_cache_local[layer_idx][req_id:req_id+1, 1, :, :num_local, :].copy_(value[:, :, end:, :])

        # 2) prepare cpu kv
        key_cpu = key[:, :, start:end, :].contiguous()
        value_cpu = value[:, :, start:end, :].contiguous()
        self.offload_attention.fill_kv(layer_idx, req_id, key_cpu, value_cpu)


    def append_kv(self, query, key, value, layer_idx):
        # For decode
        flashinfer.append_paged_kv_cache(
            key.view(self.curr_reqs, self.kv_head_num, self.head_dim),
            value.view(self.curr_reqs, self.kv_head_num, self.head_dim),
            self.kv_page_indices_local[:self.curr_reqs],
            self.kv_last_page_len_local[:self.curr_reqs] - 1,
            self.kv_cache_local[layer_idx],
            self.kv_page_indices_local[:self.curr_reqs],
            self.kv_page_indptr_local[:self.curr_reqs + 1],
            self.kv_last_page_len_local[:self.curr_reqs],
            kv_layout="HND"
        )

    def prefill(self, query, key, value, req_id, layer_idx):
        # prefill: batch_size = 1
        assert(query.size(0) == 1)
        self.offload_kv(query, key, value, req_id, layer_idx)

        # attention
        q_len, kv_len = query.size(-2), key.size(-2)
        query = query.permute(2, 0, 1, 3).reshape(q_len, self.query_head_num, self.head_dim)
        key = key.view(self.kv_head_num, kv_len, self.head_dim)
        value = value.view(self.kv_head_num, kv_len, self.head_dim)
        output = flashinfer.prefill.single_prefill_with_kv_cache(
                q=query,
                k=key,
                v=value,
                causal=True,
                use_fp16_qk_reduction=(self.kv_dtype == torch.bfloat16),
                kv_layout="HND"
            )
        return output.view(1, q_len, self.query_head_num * self.head_dim)


    def decode(self, query, key, value, layer_idx):
        # decode: batch_size = self.curr_reqs and input length == 1
        assert(query.size(0) == self.curr_reqs and query.size(-2) == 1 and key.size(-2) == 1 and value.size(-2) == 1)

        # offload decode KV for reqs
        self.append_kv(query, key, value, layer_idx)

        # full attention for kv on gpu
        self.flash_infer_sink.run(query.squeeze(-2), self.kv_cache_sink[layer_idx], out=self.gpu_output_sink[:self.curr_reqs], lse=self.gpu_lse_sink[:self.curr_reqs], return_lse=True)
        self.flash_infer_local.run(query.squeeze(-2), self.kv_cache_local[layer_idx], out=self.gpu_output_local[:self.curr_reqs], lse=self.gpu_lse_local[:self.curr_reqs], return_lse=True)
        get_cascade_module().merge_state(self.gpu_output_sink, self.gpu_lse_sink, self.gpu_output_local, self.gpu_lse_local, self.gpu_output, self.gpu_lse)

        # full attention for kv on cpu
        if self.my_config.mode == "cpu":
            self.offload_attention.full_cpu_attention(layer_idx, query, self.offload_output, self.offload_lse)
        elif self.my_config.mode == "gpu":
            self.offload_attention.full_gpu_attention(layer_idx, query, self.offload_output, self.offload_lse)
        else:
            raise NotImplementedError(f"Full attention Unsupported mode: {self.my_config.mode}")
        # merge attention
        hidden_states, _ = flashinfer.merge_state(self.gpu_output[:self.curr_reqs], self.gpu_lse[:self.curr_reqs], self.offload_output[:self.curr_reqs], self.offload_lse[:self.curr_reqs])
        return hidden_states.view(self.curr_reqs, 1, self.query_head_num * self.head_dim).contiguous()


    def get_seq_length(self):
        return self.seen_tokens[:self.curr_reqs]


    def clear(self):
        self.seen_tokens.zero_()
        self.offload_length.zero_()
        self.offload_attention.clear()
        self.kv_last_page_len_sink.zero_()
        self.kv_last_page_len_local.zero_()

        self.curr_reqs = 0


class BlockCache(FullCache):
    """Block-sparse cache: the offloaded prefix is split into fixed-size
    blocks; each block keeps aggregated key metadata (one slot per block) and
    only the top-k blocks are attended to at decode time. The metadata
    aggregation method ('quest' max/min, 'mean', or 'infllm') is selected by
    `my_config.metadata_method`.

    This cache owns the block-mode knobs and nothing else: `block_size` fixes
    the one metadata table it allocates, and `budget` is a constant written
    into `budget_buffer`. It never builds a predictor -- `blk_list` and the NN
    budget are mosaic-only (see MosaicCache)."""

    def __init__(self, config, my_config: Config):
        super().__init__(config, my_config)

    def init_attention(self):

        self.blk_list = torch.tensor([self.my_config.block_size], dtype=torch.int32)
        self.offload_flag_list = torch.ones_like(self.blk_list, dtype=torch.bool)

        self.budget_buffer = torch.full(
            (self.my_config.reqs_num, self.query_head_num),
            self.my_config.budget, dtype=torch.float32, device=self.main_device,
        )
        self.offload_attention = Block_attention(
            num_layers=self.layers_num,
            num_reqs=self.my_config.reqs_num,
            q_head=self.query_head_num,
            kv_head=self.kv_head_num,
            max_length=self.my_config.max_context_len,
            head_dim=self.head_dim,
            block_size=self.my_config.block_size,
            blk_list=self.blk_list,
            offload_flag_list=self.offload_flag_list,
            budget_buffer=self.budget_buffer,
            metadata_method=self.my_config.metadata_method,
            devices=[d.index for d in self.my_config.parallel_devices],
        )
        self.offload_attention.init()

    def offload_kv(self, query, key, value, req_id, layer_idx):
        # For prefill

        # 1) prepare gpu kv
        start = self.my_config.sink_size
        end = self.my_config.sink_size + self.offload_length[req_id]

        self.kv_cache_sink[layer_idx][req_id:req_id+1, 0, :, :start, :].copy_(key[:, :, 0:start, :])
        self.kv_cache_sink[layer_idx][req_id:req_id+1, 1, :, :start, :].copy_(value[:, :, 0:start, :])

        num_local = self.kv_last_page_len_local[req_id]
        self.kv_cache_local[layer_idx][req_id:req_id+1, 0, :, :num_local, :].copy_(key[:, :, end:, :])
        self.kv_cache_local[layer_idx][req_id:req_id+1, 1, :, :num_local, :].copy_(value[:, :, end:, :])

        # 2) prepare cpu kv
        key_cpu = key[:, :, start:end, :].contiguous()
        value_cpu = value[:, :, start:end, :].contiguous()
        self.offload_attention.fill_kv(layer_idx, req_id, key_cpu, value_cpu)

        # 3) prepare metadata: one table, for the fixed block size this cache
        # decodes with. The second element of each tuple is an empty tensor for
        # the "mean" method (see build_metadata).
        meta = build_metadata(
            query, key, start, end, self.blk_list.tolist(),
            self.my_config.metadata_method, self.my_config.local_size,
        )
        for blk in self.blk_list.tolist():
            key1, key2 = meta[blk]
            self.offload_attention.fill_metadata(layer_idx, req_id, blk, key1, key2)


    def decode(self, query, key, value, layer_idx):
        # decode: batch_size = self.curr_reqs and input length == 1
        assert(query.size(0) == self.curr_reqs and query.size(-2) == 1 and key.size(-2) == 1 and value.size(-2) == 1)

        # offload decode KV for reqs
        self.append_kv(query, key, value, layer_idx)


        # full attention for kv on gpu
        self.flash_infer_sink.run(query.squeeze(-2), self.kv_cache_sink[layer_idx], out=self.gpu_output_sink[:self.curr_reqs], lse=self.gpu_lse_sink[:self.curr_reqs], return_lse=True)
        self.flash_infer_local.run(query.squeeze(-2), self.kv_cache_local[layer_idx], out=self.gpu_output_local[:self.curr_reqs], lse=self.gpu_lse_local[:self.curr_reqs], return_lse=True)
        get_cascade_module().merge_state(self.gpu_output_sink, self.gpu_lse_sink, self.gpu_output_local, self.gpu_lse_local, self.gpu_output, self.gpu_lse)

        if self.my_config.mode == "cpu":
            self.offload_attention.sparse_cpu_attention(layer_idx, query, self.offload_output, self.offload_lse)
        elif self.my_config.mode == "gpu":
            self.offload_attention.sparse_gpu_attention(layer_idx, query, self.offload_output, self.offload_lse)
        elif self.my_config.mode == "Uniform_allocation":
            self.offload_attention.sparse_half_parallel_attention(layer_idx, query, self.offload_output, self.offload_lse)
        else:
            raise NotImplementedError(f"Block attention Unsupported mode: {self.my_config.mode}")

        # merge attention
        hidden_states, _ = flashinfer.merge_state(self.gpu_output[:self.curr_reqs], self.gpu_lse[:self.curr_reqs], self.offload_output[:self.curr_reqs], self.offload_lse[:self.curr_reqs])

        return hidden_states.view(self.curr_reqs, 1, self.query_head_num * self.head_dim).contiguous()


class MosaicCache(BlockCache):
    """Mosaic cache: block-sparse attention with per-layer, per-request dynamic
    block sizes. The block size for each request is chosen at decode time by the
    `get_blk` cost model (the cost formula depends on the metadata method via
    `block_cost_factor`), so several block sizes are filled at prefill time.

    This is the only cache that owns a predictor and a multi-granularity
    `blk_list`: the NN supplies the per-layer budget/k/stream planes, and
    `budget` from the config is unused here."""

    def __init__(self, config, my_config: Config):
        super().__init__(config, my_config)


    def init_attention(self):
        self.predictor = predictor(
            self.my_config,
            self.my_config.reqs_num,
            self.layers_num,
            self.query_head_num,
            self.kv_head_num,
            self.head_dim,
            self.kv_last_page_len_local,
            self.gpu_lse_sink,
            self.gpu_output_sink,
            self.gpu_lse_local,
            self.gpu_output_local,
            self.gpu_lse,
            self.gpu_output
        )
        self.offload_attention = Mosaic_attention(
            num_layers=self.layers_num,
            num_reqs=self.my_config.reqs_num,
            q_head=self.query_head_num,
            kv_head=self.kv_head_num,
            max_length=self.my_config.max_context_len,
            head_dim=self.head_dim,
            block_size=self.my_config.block_size,
            blk_list=self.my_config.blk_list,
            offload_flag_list=self.my_config.offload_flag,
            budget_buffer=self.predictor.static_output,
            use_dynamic_block_size=self.my_config.use_dynamic_block_size,
            skip_streaming_head=self.my_config.skip_streaming_head,
            metadata_method=self.my_config.metadata_method,
            devices=[d.index for d in self.my_config.parallel_devices],
        )
        self.offload_attention.init()


    def offload_kv(self, query, key, value, req_id, layer_idx):
        # For prefill

        # 1) prepare gpu kv
        start = self.my_config.sink_size
        end = self.my_config.sink_size + self.offload_length[req_id]

        self.kv_cache_sink[layer_idx][req_id:req_id+1, 0, :, :start, :].copy_(key[:, :, 0:start, :])
        self.kv_cache_sink[layer_idx][req_id:req_id+1, 1, :, :start, :].copy_(value[:, :, 0:start, :])

        num_local = self.kv_last_page_len_local[req_id]
        self.kv_cache_local[layer_idx][req_id:req_id+1, 0, :, :num_local, :].copy_(key[:, :, end:, :])
        self.kv_cache_local[layer_idx][req_id:req_id+1, 1, :, :num_local, :].copy_(value[:, :, end:, :])

        # 2) prepare cpu kv
        key_cpu = key[:, :, start:end, :].contiguous()
        value_cpu = value[:, :, start:end, :].contiguous()
        self.offload_attention.fill_kv(layer_idx, req_id, key_cpu, value_cpu)

        # 3) prepare metadata: one table per dynamic block-size candidate. The
        # second element of each tuple is an empty tensor for the "mean" method
        # (see build_metadata).
        meta = build_metadata(
            query, key, start, end, self.my_config.blk_list.tolist(),
            self.my_config.metadata_method, self.my_config.local_size,
        )
        for blk in self.my_config.blk_list.tolist():
            key1, key2 = meta[blk]
            self.offload_attention.fill_metadata(layer_idx, req_id, blk, key1, key2)
        # The predictor's pre_y features are derived from the same metadata
        # (score_blocks), so the dict is reused instead of extracted twice.
        self.predictor.update_features(query, key, value, start, end, req_id, layer_idx, meta)

    def decode(self, query, key, value, layer_idx):
        # decode: batch_size = self.curr_reqs and input length == 1
        assert(query.size(0) == self.curr_reqs and query.size(-2) == 1 and key.size(-2) == 1 and value.size(-2) == 1)

        # offload decode KV for reqs
        self.append_kv(query, key, value, layer_idx)

        # full attention for kv on gpu
        self.flash_infer_sink.run(query.squeeze(-2), self.kv_cache_sink[layer_idx], out=self.gpu_output_sink[:self.curr_reqs], lse=self.gpu_lse_sink[:self.curr_reqs], return_lse=True)
        self.flash_infer_local.run(query.squeeze(-2), self.kv_cache_local[layer_idx], out=self.gpu_output_local[:self.curr_reqs], lse=self.gpu_lse_local[:self.curr_reqs], return_lse=True)
        get_cascade_module().merge_state(self.gpu_output_sink, self.gpu_lse_sink, self.gpu_output_local, self.gpu_lse_local, self.gpu_output, self.gpu_lse)

        # predict budget
        self.predictor.predict(layer_idx, self.curr_reqs, query)

        # full attention for kv on cpu
        if self.my_config.mode == "cpu":
            self.offload_attention.sparse_cpu_attention(layer_idx, query, self.offload_output, self.offload_lse)
        elif self.my_config.mode == "gpu":
            self.offload_attention.sparse_gpu_attention(layer_idx, query, self.offload_output, self.offload_lse)
        elif self.my_config.mode == "Uniform_allocation":
            self.offload_attention.sparse_half_parallel_attention(layer_idx, query, self.offload_output, self.offload_lse)
        elif self.my_config.mode == "Length-based_allocation":
            self.offload_attention.sparse_static_parallel_attention(layer_idx, query, self.offload_output, self.offload_lse)
        elif self.my_config.mode == "Dynamic_allocation":
            self.offload_attention.sparse_auto_parallel_attention(layer_idx, query, self.offload_output, self.offload_lse)
        else:
            raise NotImplementedError(f"Mosaic attention Unsupported mode: {self.my_config.mode}")
        # merge attention
        hidden_states, _ = flashinfer.merge_state(self.gpu_output[:self.curr_reqs], self.gpu_lse[:self.curr_reqs], self.offload_output[:self.curr_reqs], self.offload_lse[:self.curr_reqs])
        return hidden_states.view(self.curr_reqs, 1, self.query_head_num * self.head_dim).contiguous()
