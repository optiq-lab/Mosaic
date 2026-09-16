# This file is a modified copy of transformers' Qwen2 modelling file
# (src/transformers/models/qwen2/modeling_qwen2.py, Apache-2.0), kept in-tree
# because the predictor's data collection patches the attention and MLP blocks.
from typing import Callable, Optional, Union
import math
import torch
from torch import nn
import random
import numpy as np
import sys

from transformers.activations import ACT2FN
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.integrations import use_kernel_forward_from_hub
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_flash_attention_utils import FlashAttentionKwargs
from transformers.modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, auto_docstring, can_return_tuple
from transformers.utils.generic import check_model_inputs
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config


class Qwen2MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)



def calc_num_p_meta(
    qk: torch.Tensor,               # [H, 1, L]
    attn: torch.Tensor,             # [H, 1, L]
    idx: torch.Tensor,              # [H, block_num]
    value: torch.Tensor,            # [H, L, D]
    o: torch.Tensor,                # [H, 1, D]
    start_idx,
    end_idx,
    blk=16,
    v_err=0.1,
):
    H, L, D = value.size()
    m_tmp = torch.amax(qk, dim=-1, keepdim=True) # [H, 1, 1]
    qk_exp = torch.exp(qk - m_tmp).view(H, L, 1) # [H, L, 1]
    o_tmp = attn.reshape(H, L, 1) * value # [H, L, D]
    o_curr = torch.sum(o_tmp[:, :start_idx, :], dim=-2, keepdim=True) + torch.sum(o_tmp[:, end_idx:, :], dim=-2, keepdim=True) # [H, 1, D]
    exp_curr = torch.sum(qk_exp[:, :start_idx, :], dim=-2, keepdim=True) + torch.sum(qk_exp[:, end_idx:, :], dim=-2, keepdim=True)    # [H, 1, 1]

    o_block = o_tmp[:, start_idx:end_idx, :].reshape(H, -1, blk, D).sum(dim=-2) # [H, block_num, D]
    exp_block = qk_exp[:, start_idx:end_idx, :].reshape(H, -1, blk, 1).sum(dim=-2) # [H, block_num, 1]

    sorted_o_block = torch.gather(o_block, dim=-2, index=idx.unsqueeze(-1).expand(-1, -1, D)) # [H, block_num, D]
    sorted_exp_block = torch.gather(exp_block, dim=-2, index=idx.unsqueeze(-1)) # [H, block_num, 1]

    o_block = torch.cumsum(sorted_o_block, dim=-2) + o_curr # [H, block_num, D]
    exp_block = torch.cumsum(sorted_exp_block, dim=-2) + exp_curr # [H, block_num, 1]

    total_exp = torch.sum(qk_exp, dim=-2, keepdim=True) # [H, 1, 1]
    o_max = torch.amax(torch.norm(o, dim=-1), dim=0, keepdim=True) # [1, 1]
    err = torch.norm(o_block * total_exp / exp_block - o, dim=-1) / o_max # [H, block_num]
    stream_err = torch.norm(o_curr * total_exp / exp_curr - o, dim=-1) / o_max # [H, 1]

    mask = (err <= v_err) # [H, block_num]
    block_num = mask.int().argmax(dim=-1) + 1 # [H]

    return block_num.view(-1), (stream_err <= v_err).view(-1)

def moments(x):
    m1 = torch.mean(x, dim=-1, keepdim=True)
    m2 = torch.var(x, dim=-1, keepdim=True, unbiased=False)
    m3 = torch.mean((x - m1)**3, dim=-1, keepdim=True)
    m4 = torch.mean((x - m1)**4, dim=-1, keepdim=True)
    return m1.squeeze(-1), m2.squeeze(-1), m3.squeeze(-1), m4.squeeze(-1)


# Must match KREPR_TOPK in mosaic/model/metadata.py and kReprTopk in mosaic/attention/blockmetatable.h.
KREPR_TOPK = 2


def infllm_significance(
    module: nn.Module,
    query_full: torch.Tensor,   # [H, L, D] fp32 (repeat_kv-expanded query, materialized in forward)
    key: torch.Tensor,          # [H, L, D] fp32 (repeat_kv-expanded key)
    kv_head: int,
    head_groups: int,
    scaling: float,
    start_idx: int,
    end_idx: int,
) -> torch.Tensor:  # sig [kv_head, L]
    """InfLLM significance, line-by-line port of infllm_significance in
    mosaic/model/metadata.py (the banded-softmax pass over the local window).

    The window band is fixed to ``module.window_size`` (256, the runtime
    ``config.local_size``), NOT the per-iteration sampled window_size, so the
    collected features match the runtime exactly.
    """
    local_size = module.window_size
    L = key.shape[1]
    sig_end = min(L, end_idx + local_size)
    sig = torch.zeros(kv_head, L, device=key.device, dtype=torch.float32) # [kv_head, L]
    sig_chunk = 256
    q0 = query_full.contiguous().view(kv_head, head_groups, -1, module.head_dim) # [kv_head, G, L, D]
    key_t = key.view(kv_head, head_groups, L, module.head_dim) # [kv_head, G, L, D]
    # chunk list: the partial-window chunk first, then full-window chunks.
    chunks = []
    if start_idx < local_size:
        chunks.append((start_idx, min(sig_end, local_size)))
    chunks.extend((st, min(st + sig_chunk, sig_end)) for st in range(max(start_idx, local_size), sig_end, sig_chunk))
    j_rel = torch.arange(local_size, local_size + sig_chunk, device=key.device)[:, None] # [C, 1]
    i_rel = torch.arange(sig_chunk + local_size, device=key.device)[None, :] # [1, n_band]
    rel_mask = ((i_rel >= j_rel) | (i_rel < j_rel - local_size)).unsqueeze(0).unsqueeze(0) # [1, 1, C, n_band]
    for st, ed in chunks:
        C = ed - st
        k_lo = max(0, st - local_size) # 0 only for the partial-window chunk
        k_band = key_t[:, :, k_lo:ed, :] # [kv_head, G, n_band, D]
        q_chunk = q0[:, :, st:ed, :] # [kv_head, G, C, D]
        logits = torch.matmul(q_chunk, k_band.transpose(-1, -2)).float() * scaling # [kv_head, G, C, n_band]
        if C == sig_chunk:
            mask = rel_mask
        else:
            abs_idx = torch.arange(k_lo, ed, device=logits.device) # [n_band]
            q_pos = torch.arange(st, ed, device=logits.device) # [C]
            mask = ((abs_idx.unsqueeze(0) >= q_pos.unsqueeze(-1)) |
                    (abs_idx.unsqueeze(0) < (q_pos - local_size).unsqueeze(-1))).unsqueeze(0).unsqueeze(0) # [1, 1, C, n_band]
        logits = logits.masked_fill(mask, float("-inf"))
        p = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32) # [kv_head, G, C, n_band]
        sig[:, k_lo:ed] += p.sum(dim=(1, 2)) # sum over head groups and query positions
    return sig


def func(
    module: nn.Module,
    pre_q: torch.Tensor,        # [H, 1, D]
    curr_q: torch.Tensor,       # [H, 1, D]
    key: torch.Tensor,          # [H, L, D]
    value: torch.Tensor,        # [H, L, D]
    scaling: float,
    query_full: torch.Tensor,   # [H, L_full, D] fp32, for the infllm significance pass
):
    H, Length, D = key.size()
    curr_qk = torch.matmul(curr_q, key.transpose(-1, -2)) * scaling # [H, 1, Length]
    curr_attn_weights = nn.functional.softmax(curr_qk, dim=-1, dtype=torch.float32) # [H, 1, Length]
    curr_attn_output = torch.matmul(curr_attn_weights, value) # [H, 1, D]

    pre_qk = torch.matmul(pre_q, key[:, :-1, :].transpose(-1, -2)) * scaling # [H, 1, Length - 1]
    pre_attn_weights = nn.functional.softmax(pre_qk, dim=-1, dtype=torch.float32) # [H, 1, Length - 1]
    pre_attn_output = torch.matmul(pre_attn_weights, value[:, :-1, :]) # [H, 1, D]

    for i, ws in enumerate(range(module.window_size, 1024, 128)):

        # 1) l_cpu and l_gpu
        r = (Length - module.sink_size - ws) % 128
        r = min(r, 128 - r)
        window_size = ws + random.randint(r, 128 - r)
        l_cpu = (Length - module.sink_size - window_size) // 128 * 128
        l_gpu = Length - l_cpu

        module.data_buffer[:, i, 2] = l_cpu
        module.data_buffer[:, i, 3] = l_gpu / (l_gpu + l_cpu)

        # 2) kv norm
        start_idx, end_idx = module.sink_size, module.sink_size + l_cpu
        key_sink = key[:, :start_idx, :] # [H, sink_size, D]
        key_cpu = key[:, start_idx:end_idx :] # [H, L_cpu, D]
        key_local = key[:, end_idx:, :] # [H, local_size, D]
        value_sink = value[:, :start_idx, :] # [H, sink_size, D]
        value_cpu = value[:, start_idx:end_idx :] # [H, L_cpu, D]
        value_local = value[:, end_idx:, :] # [H, local_size, D]


        k_sink_norm = torch.norm(key_sink[:, 0], dim=-1) # [H]
        v_sink_norm = torch.norm(value_sink[:, 0], dim=-1) # [H]
        k_mean_norm = torch.norm(key_cpu.mean(dim=-2), dim=-1) # [H]
        v_mean_norm = torch.norm(value_cpu.mean(dim=-2), dim=-1) # [H]
        k_norm_m = moments(torch.norm(key_cpu, dim=-1)) # ([H], [H], [H], [H])
        v_norm_m = moments(torch.norm(value_cpu, dim=-1)) # ([H], [H], [H], [H])

        t = [k_sink_norm, v_sink_norm, k_mean_norm, v_mean_norm] + list(k_norm_m) + list(v_norm_m)
        module.data_buffer[:, i, 4:16] = torch.stack(t, dim=-1)

        # 3) pre_q
        pre_q_norm = pre_q.norm(dim=-1) # [H, 1]

        pre_qk_sink = torch.matmul(pre_q, key_sink.transpose(-1, -2)).squeeze() * scaling # [H, sink_size]
        pre_lse_sink = torch.logsumexp(pre_qk_sink, dim=-1)
        pre_w_sink = torch.nn.functional.softmax(pre_qk_sink, dim=-1, dtype=torch.float32).unsqueeze(1) # [H, 1, sink_size]
        pre_o_sink = torch.matmul(pre_w_sink, value_sink) # [H, 1, D]
        pre_o_sink_norm = torch.norm(pre_o_sink, dim=-1).view(-1) # [H]

        pre_qk_local = torch.matmul(pre_q, key_local[:, :-1, :].transpose(-1, -2)).squeeze() * scaling # [H, l_local - 1]
        pre_lse_local = torch.logsumexp(pre_qk_local, dim=-1)
        pre_w_local = torch.nn.functional.softmax(pre_qk_local, dim=-1, dtype=torch.float32).unsqueeze(1) # [H, 1, l_local - 1]
        pre_o_local = torch.matmul(pre_w_local, value_local[:, :-1, :]) # [H, 1, D]
        pre_o_local_norm = torch.norm(pre_o_local, dim=-1).view(-1) # [H]

        pre_qk_cpu = torch.matmul(pre_q, key_cpu.transpose(-1, -2)).squeeze() * scaling # [H, l_cpu]
        pre_lse_cpu = torch.logsumexp(pre_qk_cpu, dim=-1)
        pre_w_cpu = torch.nn.functional.softmax(pre_qk_cpu, dim=-1, dtype=torch.float32).unsqueeze(1) # [H, 1, l_cpu]
        pre_o_cpu = torch.matmul(pre_w_cpu, value_cpu) # [H, 1, D]
        pre_o_cpu_norm = torch.norm(pre_o_cpu, dim=-1).view(-1) # [H]


        m_tmp = torch.maximum(pre_lse_sink, pre_lse_local)  # [H]
        pre_exp_sink  = torch.exp(pre_lse_sink  - m_tmp).view(-1, 1, 1) # [H, 1, 1]
        pre_exp_local = torch.exp(pre_lse_local - m_tmp).view(-1, 1, 1) # [H, 1, 1]
        pre_o_stream = (pre_o_sink * pre_exp_sink + pre_o_local * pre_exp_local) / (pre_exp_sink + pre_exp_local) # [H, 1, D]
        pre_o_stream_norm = torch.norm(pre_o_stream, dim=-1).view(-1) # [H]
        pre_o_stream_norm_max = torch.amax(pre_o_stream_norm, dim=-1).expand(H) # [H]

        pre_qk_norm = pre_qk_cpu / pre_q_norm # [H, l_cpu]
        pre_m = moments(pre_qk_norm) # ([H], [H], [H], [H])

        t = [pre_q_norm.view(-1), pre_lse_sink, pre_lse_local, pre_lse_cpu, pre_o_sink_norm, pre_o_local_norm, pre_o_cpu_norm, pre_o_stream_norm_max] + list(pre_m)
        module.data_buffer[:, i, 16:28] = torch.stack(t, dim=-1)

        # 4) curr_q
        curr_q_norm = curr_q.norm(dim=-1) # [H, 1]

        curr_qk_sink = torch.matmul(curr_q, key_sink.transpose(-1, -2)).squeeze() * scaling # [H, sink_size]
        curr_lse_sink = torch.logsumexp(curr_qk_sink, dim=-1)
        curr_w_sink = torch.nn.functional.softmax(curr_qk_sink, dim=-1, dtype=torch.float32).unsqueeze(1) # [H, 1, sink_size]
        curr_o_sink = torch.matmul(curr_w_sink, value_sink) # [H, 1, D]
        curr_o_sink_norm = torch.norm(curr_o_sink, dim=-1).view(-1) # [H]


        curr_qk_local = torch.matmul(curr_q, key_local.transpose(-1, -2)).squeeze() * scaling # [H, l_local]
        curr_lse_local = torch.logsumexp(curr_qk_local, dim=-1)
        curr_w_local = torch.nn.functional.softmax(curr_qk_local, dim=-1, dtype=torch.float32).unsqueeze(1) # [H, 1, l_local]
        curr_o_local = torch.matmul(curr_w_local, value_local) # [H, 1, D]
        curr_o_local_norm = torch.norm(curr_o_local, dim=-1).view(-1) # [H]


        curr_qk_cpu = torch.matmul(curr_q, key_cpu.transpose(-1, -2)).squeeze() * scaling # [H, l_cpu]
        curr_qk_norm = curr_qk_cpu / curr_q_norm # [H, l_cpu]
        curr_m1 = torch.mean(curr_qk_norm, dim=-1) # [H]
        curr_lse_cpu = math.log(l_cpu) + curr_q_norm.view(-1) * curr_m1 + 0.5 * (curr_q_norm.view(-1)**2) * pre_m[1]


        m_tmp = torch.maximum(curr_lse_sink, curr_lse_local)  # [H]
        curr_exp_sink  = torch.exp(curr_lse_sink  - m_tmp).view(-1, 1, 1) # [H]
        curr_exp_local = torch.exp(curr_lse_local - m_tmp).view(-1, 1, 1) # [H]
        curr_o_stream = (curr_o_sink * curr_exp_sink + curr_o_local * curr_exp_local) / (curr_exp_sink + curr_exp_local) # [H, 1, D]
        curr_o_stream_norm = torch.norm(curr_o_stream, dim=-1).view(-1) # [H]
        curr_o_stream_norm_max = torch.amax(curr_o_stream_norm, dim=-1).expand(H) # [H]

        t = [curr_q_norm.view(-1), curr_lse_sink, curr_lse_cpu, curr_lse_local, curr_o_sink_norm, curr_o_local_norm, curr_m1, curr_o_stream_norm_max]
        module.data_buffer[:, i, 28:36] = torch.stack(t, dim=-1)


        # 5) cosine pre_q and curr_q
        cosine_q = torch.nn.functional.cosine_similarity(pre_q, curr_q, dim=-1) # [H, 1]
        module.data_buffer[:, i, 36:37] = cosine_q


        # 6) metadata block: the per-block key drives both the curr (labels) and the
        # pre (pre_y) scores; branches mirror build_metadata in mosaic/model/metadata.py.
        Y1, Y2, Y3 = None, [], None
        pre_y = []
        kv_head = H // module.num_key_value_groups
        if module.metadata_method == "infllm":
            sig = infllm_significance(module, query_full, key, kv_head, module.num_key_value_groups, scaling, start_idx, end_idx)
        for blk in [16, 32, 64, 128]:
            block_num = l_cpu // blk
            key_tmp = key_cpu.reshape(H, block_num, blk, D)
            if module.metadata_method == "mean":
                mean_key = torch.mean(key_tmp, dim=-2) # [H, block_num, D]
                curr_meta_qk = torch.sum(curr_q * mean_key, dim=-1) # [H, block_num]
                pre_meta_qk = torch.sum(pre_q * mean_key, dim=-1) # [H, block_num]
            elif module.metadata_method == "infllm":
                sig_blocks = sig[:, start_idx:end_idx].view(kv_head, block_num, blk) # [kv_head, block_num, blk]
                top_idx = torch.topk(sig_blocks, KREPR_TOPK, dim=-1).indices # [kv_head, block_num, 2]
                key_selected = torch.gather(key_tmp.view(kv_head, module.num_key_value_groups, block_num, blk, D)[:, 0], -2, top_idx.unsqueeze(-1).expand(-1, -1, -1, D)) # [kv_head, block_num, 2, D]
                repr_key1 = key_selected[:, :, 0, :] # [kv_head, block_num, D]
                repr_key2 = key_selected[:, :, 1, :] # [kv_head, block_num, D]
                repr1_expanded = repr_key1.unsqueeze(1).expand(-1, module.num_key_value_groups, -1, -1) # [kv_head, G, block_num, D]
                repr2_expanded = repr_key2.unsqueeze(1).expand(-1, module.num_key_value_groups, -1, -1) # [kv_head, G, block_num, D]
                pre_q_kv = pre_q.view(kv_head, module.num_key_value_groups, 1, D) # [kv_head, G, 1, D]
                curr_q_kv = curr_q.view(kv_head, module.num_key_value_groups, 1, D) # [kv_head, G, 1, D]
                curr_meta_qk = torch.sum(curr_q_kv * repr1_expanded + curr_q_kv * repr2_expanded, dim=-1).reshape(H, block_num) # [H, block_num]
                pre_meta_qk = torch.sum(pre_q_kv * repr1_expanded + pre_q_kv * repr2_expanded, dim=-1).reshape(H, block_num) # [H, block_num]
            else:  # quest
                max_key = torch.amax(key_tmp, dim=-2) # [H, block_num, D]
                min_key = torch.amin(key_tmp, dim=-2) # [H, block_num, D]
                curr_meta_qk = torch.sum(torch.max(curr_q * max_key, curr_q * min_key), dim=-1) # [H, block_num]
                pre_meta_qk = torch.sum(torch.max(pre_q * max_key, pre_q * min_key), dim=-1) # [H, block_num]

            curr_meta_idx = torch.sort(curr_meta_qk, dim=-1, descending=True)[1] # [H, block_num]
            curr_va, curr_stream = calc_num_p_meta(
                curr_qk,
                curr_attn_weights, # [H, 1, Length]
                curr_meta_idx,  # [H, L_cpu // blk]
                value, # [H, Length, D]
                curr_attn_output,  # [H, 1, D]
                start_idx,
                end_idx,
                blk,
                module.rel_error
            ) # [H]
            curr_va = (curr_va * blk) / l_cpu
            if blk == 16:
                Y1 = curr_va
                Y3 = curr_stream.float()
            Y2.append(curr_va)

            pre_meta_idx = torch.sort(pre_meta_qk, dim=-1, descending=True)[1] # [H, block_num]
            pre_va, _ = calc_num_p_meta(
                pre_qk,
                pre_attn_weights, # [H, 1, Length - 1]
                pre_meta_idx,  # [H, L_cpu // blk]
                value[:, :-1, :], # [H, Length - 1, D]
                pre_attn_output,  # [H, 1, D]
                start_idx,
                end_idx,
                blk,
                module.rel_error
            ) # [H]

            pre_va = (pre_va * blk) / l_cpu
            pre_y.append(pre_va)

        Y2 = torch.stack(Y2, dim=1) # [H, 4]
        X2 = torch.tensor([4., 5., 6., 7.], device=Y2.device, dtype=Y2.dtype) # [4]
        Xc = X2 - X2.mean() # [4]
        Yc = Y2 - Y2.mean(dim=-1, keepdim=True) # [H, 4]
        K = (Yc * Xc).sum(dim=-1) / (Xc * Xc).sum()   # [H]

        t = list(pre_y) + [Y1, K, Y3]
        module.data_buffer[:, i, 37:44] = torch.stack(t, dim=-1)

    data_np = module.data_buffer.reshape(-1, 44).cpu().numpy()
    with open(module.data_filename, "a") as f:
        np.savetxt(f, data_np, delimiter=",", fmt="%.6f")



def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class Qwen2Attention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: Qwen2Config, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=False)
        self.sliding_window = config.sliding_window if config.layer_types[layer_idx] == "sliding_attention" else None

        self.data_buffer = torch.empty(
            config.num_attention_heads,
            6,
            44,
            device="cuda:0",
            dtype=torch.float32
        )
        self.data_buffer[:, :, 0] = self.layer_idx
        self.data_buffer[:, :, 1] = torch.arange(0, config.num_attention_heads, 1, device=self.data_buffer.device).view(config.num_attention_heads, 1)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], Optional[tuple[torch.Tensor]]]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        if query_states.size(-2) == 1:
            attn_output, attn_weights = eager_attention_forward(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
        else:
            attn_output, attn_weights = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask,
                dropout=0.0 if not self.training else self.attention_dropout,
                scaling=self.scaling,
                sliding_window=self.sliding_window,
                **kwargs,
            )
            query = query_states.float()
            key = repeat_kv(key_states, self.num_key_value_groups).float()
            value = repeat_kv(value_states, self.num_key_value_groups).float()

            Length = key.size(-2)
            for l in range(Length, 2500, -2048):
                func(self, query[0, :, l - 2:l - 1, :], query[0, :, l - 1:l, :], key[0, :, :l, :], value[0, :, :l, :], self.scaling, query[0])


        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)
        return attn_output, attn_weights


@use_kernel_forward_from_hub("RMSNorm")
class Qwen2RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        Qwen2RMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class Qwen2DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: Qwen2Config, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = Qwen2Attention(config=config, layer_idx=layer_idx)

        self.mlp = Qwen2MLP(config)
        self.input_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.attention_type = config.layer_types[layer_idx]

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor]:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected, chunked along the sequence to bound the MLP's peak activation memory.
        block_size = 8 * 1024
        for block_idx in range(math.ceil(hidden_states.size(-2) / block_size)):
            start = block_size * block_idx
            end = min(hidden_states.size(-2), block_size * (block_idx + 1))
            residual = self.post_attention_layernorm(hidden_states[:, start:end, :])
            residual = self.mlp(residual)
            hidden_states[:, start:end, :].add_(residual)

        return hidden_states


@auto_docstring
class Qwen2PreTrainedModel(PreTrainedModel):
    config: Qwen2Config
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen2DecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": Qwen2DecoderLayer,
        "attentions": Qwen2Attention,
    }


class Qwen2RotaryEmbedding(nn.Module):
    def __init__(self, config: Qwen2Config, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


@auto_docstring
class Qwen2Model(Qwen2PreTrainedModel):
    def __init__(self, config: Qwen2Config):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [Qwen2DecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types

        # Initialize weights and apply final processing
        self.post_init()

    @check_model_inputs
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache()

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        # It may already have been prepared by e.g. `generate`
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "input_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
            }
            # The sliding window alternating layers are not always activated depending on the config
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        hidden_states = inputs_embeds

        # create position embeddings to be shared across the decoder layers
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


@auto_docstring
class Qwen2ForCausalLM(Qwen2PreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen2Model(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, Qwen2ForCausalLM

        >>> model = Qwen2ForCausalLM.from_pretrained("meta-qwen2/Qwen2-2-7b-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-qwen2/Qwen2-2-7b-hf")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


class Qwen2ForSequenceClassification(GenericForSequenceClassification, Qwen2PreTrainedModel):
    pass


class Qwen2ForTokenClassification(GenericForTokenClassification, Qwen2PreTrainedModel):
    pass


class Qwen2ForQuestionAnswering(GenericForQuestionAnswering, Qwen2PreTrainedModel):
    base_model_prefix = "transformer"  # For BC, where `transformer` was used instead of `model`


__all__ = [
    "Qwen2PreTrainedModel",
    "Qwen2Model",
    "Qwen2ForCausalLM",
    "Qwen2ForSequenceClassification",
    "Qwen2ForTokenClassification",
    "Qwen2ForQuestionAnswering",
]
