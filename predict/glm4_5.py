# Predictor data collection for GLM-4.5-Air (MoE): patches HF Glm4MoeAttention.
# calc_num_p_quest slices instead of materializing [H, L, D] (~6.3 GB at 128K).
import math
from typing import Callable, Optional
import torch
from torch import nn
import numpy as np
import random

from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def rotate_half(x):
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]
    q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
    k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
    q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
    k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
    q_embed = torch.cat([q_embed, q_pass], dim=-1)
    k_embed = torch.cat([k_embed, k_pass], dim=-1)
    return q_embed, k_embed


def calc_num_p_quest(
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
    m_tmp = torch.amax(qk, dim=-1, keepdim=True)  # [H, 1, 1]
    qk_exp = torch.exp(qk - m_tmp).view(H, L, 1)  # [H, L, 1]

    # --- Memory-efficient o_curr: sum over sink + local without full [H,L,D] ---
    attn_rs = attn.reshape(H, L, 1)  # [H, L, 1] — view, no copy
    o_curr = (
        torch.sum(attn_rs[:, :start_idx, :] * value[:, :start_idx, :], dim=-2, keepdim=True) +
        torch.sum(attn_rs[:, end_idx:, :] * value[:, end_idx:, :], dim=-2, keepdim=True)
    )  # [H, 1, D]
    exp_curr = (
        torch.sum(qk_exp[:, :start_idx, :], dim=-2, keepdim=True) +
        torch.sum(qk_exp[:, end_idx:, :], dim=-2, keepdim=True)
    )  # [H, 1, 1]

    # --- Memory-efficient o_block: reshape before multiply ---
    l_cpu = end_idx - start_idx
    v_block = value[:, start_idx:end_idx, :].reshape(H, -1, blk, D)       # [H, bn, blk, D]
    a_block = attn_rs[:, start_idx:end_idx, :].reshape(H, -1, blk, 1)     # [H, bn, blk, 1]
    o_block = (a_block * v_block).sum(dim=-2)                              # [H, bn, D]
    exp_block = qk_exp[:, start_idx:end_idx, :].reshape(H, -1, blk, 1).sum(dim=-2)  # [H, bn, 1]

    # --- Rest is identical to llama3.py ---
    sorted_o_block = torch.gather(o_block, dim=-2, index=idx.unsqueeze(-1).expand(-1, -1, D))
    sorted_exp_block = torch.gather(exp_block, dim=-2, index=idx.unsqueeze(-1))

    o_block = torch.cumsum(sorted_o_block, dim=-2) + o_curr  # [H, bn, D]
    exp_block = torch.cumsum(sorted_exp_block, dim=-2) + exp_curr  # [H, bn, 1]

    total_exp = torch.sum(qk_exp, dim=-2, keepdim=True)  # [H, 1, 1]
    o_max = torch.amax(torch.norm(o, dim=-1), dim=0, keepdim=True)  # [1, 1] — max across ALL heads
    err = torch.norm(o_block * total_exp / exp_block - o, dim=-1) / o_max  # [H, bn]
    stream_err = torch.norm(o_curr * total_exp / exp_curr - o, dim=-1) / o_max  # [H, 1]

    mask = (err <= v_err)  # [H, bn]
    block_num = mask.int().argmax(dim=-1) + 1  # [H]

    return block_num.view(-1), (stream_err <= v_err).view(-1)


def moments(x):
    m1 = torch.mean(x, dim=-1, keepdim=True)
    m2 = torch.var(x, dim=-1, keepdim=True, unbiased=False)
    m3 = torch.mean((x - m1) ** 3, dim=-1, keepdim=True)
    m4 = torch.mean((x - m1) ** 4, dim=-1, keepdim=True)
    return m1.squeeze(-1), m2.squeeze(-1), m3.squeeze(-1), m4.squeeze(-1)


def func(
    module: nn.Module,
    pre_q: torch.Tensor,        # [H, 1, D]
    curr_q: torch.Tensor,       # [H, 1, D]
    key: torch.Tensor,          # [H, L, D]
    value: torch.Tensor,        # [H, L, D]
    scaling: float,
):
    H, Length, D = key.size()
    curr_qk = torch.matmul(curr_q, key.transpose(-1, -2)) * scaling  # [H, 1, Length]
    curr_attn_weights = nn.functional.softmax(curr_qk, dim=-1, dtype=torch.float32)  # [H, 1, Length]
    curr_attn_output = torch.matmul(curr_attn_weights, value)  # [H, 1, D]

    pre_qk = torch.matmul(pre_q, key[:, :-1, :].transpose(-1, -2)) * scaling  # [H, 1, Length - 1]
    pre_attn_weights = nn.functional.softmax(pre_qk, dim=-1, dtype=torch.float32)  # [H, 1, Length - 1]
    pre_attn_output = torch.matmul(pre_attn_weights, value[:, :-1, :])  # [H, 1, D]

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
        key_sink = key[:, :start_idx, :]  # [H, sink_size, D]
        key_cpu = key[:, start_idx:end_idx :]  # [H, L_cpu, D]
        key_local = key[:, end_idx:, :]  # [H, local_size, D]
        value_sink = value[:, :start_idx, :]  # [H, sink_size, D]
        value_cpu = value[:, start_idx:end_idx :]  # [H, L_cpu, D]
        value_local = value[:, end_idx:, :]  # [H, local_size, D]

        k_sink_norm = torch.norm(key_sink[:, 0], dim=-1)  # [H]
        v_sink_norm = torch.norm(value_sink[:, 0], dim=-1)  # [H]
        k_mean_norm = torch.norm(key_cpu.mean(dim=-2), dim=-1)  # [H]
        v_mean_norm = torch.norm(value_cpu.mean(dim=-2), dim=-1)  # [H]
        k_norm_m = moments(torch.norm(key_cpu, dim=-1))
        v_norm_m = moments(torch.norm(value_cpu, dim=-1))

        t = [k_sink_norm, v_sink_norm, k_mean_norm, v_mean_norm] + list(k_norm_m) + list(v_norm_m)
        module.data_buffer[:, i, 4:16] = torch.stack(t, dim=-1)

        # 3) pre_q
        pre_q_norm = pre_q.norm(dim=-1)  # [H, 1]

        pre_qk_sink = torch.matmul(pre_q, key_sink.transpose(-1, -2)).squeeze() * scaling  # [H, sink_size]
        pre_lse_sink = torch.logsumexp(pre_qk_sink, dim=-1)  # [H]
        pre_w_sink = torch.nn.functional.softmax(pre_qk_sink, dim=-1, dtype=torch.float32).unsqueeze(1)
        pre_o_sink = torch.matmul(pre_w_sink, value_sink)  # [H, 1, D]
        pre_o_sink_norm = torch.norm(pre_o_sink, dim=-1).view(-1)  # [H]

        pre_qk_local = torch.matmul(pre_q, key_local[:, :-1, :].transpose(-1, -2)).squeeze() * scaling
        pre_lse_local = torch.logsumexp(pre_qk_local, dim=-1)  # [H]
        pre_w_local = torch.nn.functional.softmax(pre_qk_local, dim=-1, dtype=torch.float32).unsqueeze(1)
        pre_o_local = torch.matmul(pre_w_local, value_local[:, :-1, :])  # [H, 1, D]
        pre_o_local_norm = torch.norm(pre_o_local, dim=-1).view(-1)  # [H]

        pre_qk_cpu = torch.matmul(pre_q, key_cpu.transpose(-1, -2)).squeeze() * scaling  # [H, l_cpu]
        pre_lse_cpu = torch.logsumexp(pre_qk_cpu, dim=-1)  # [H]
        pre_w_cpu = torch.nn.functional.softmax(pre_qk_cpu, dim=-1, dtype=torch.float32).unsqueeze(1)
        pre_o_cpu = torch.matmul(pre_w_cpu, value_cpu)  # [H, 1, D]
        pre_o_cpu_norm = torch.norm(pre_o_cpu, dim=-1).view(-1)  # [H]

        m_tmp = torch.maximum(pre_lse_sink, pre_lse_local)  # [H]
        pre_exp_sink = torch.exp(pre_lse_sink - m_tmp).view(-1, 1, 1)
        pre_exp_local = torch.exp(pre_lse_local - m_tmp).view(-1, 1, 1)
        pre_o_stream = (pre_o_sink * pre_exp_sink + pre_o_local * pre_exp_local) / (pre_exp_sink + pre_exp_local)
        pre_o_stream_norm = torch.norm(pre_o_stream, dim=-1).view(-1)  # [H]
        pre_o_stream_norm_max = torch.amax(pre_o_stream_norm, dim=-1).expand(H)  # [H]

        pre_qk_norm = pre_qk_cpu / pre_q_norm  # [H, l_cpu]
        pre_m = moments(pre_qk_norm)

        t = [pre_q_norm.view(-1), pre_lse_sink, pre_lse_local, pre_lse_cpu,
             pre_o_sink_norm, pre_o_local_norm, pre_o_cpu_norm, pre_o_stream_norm_max] + list(pre_m)
        module.data_buffer[:, i, 16:28] = torch.stack(t, dim=-1)

        # 4) curr_q
        curr_q_norm = curr_q.norm(dim=-1)  # [H, 1]

        curr_qk_sink = torch.matmul(curr_q, key_sink.transpose(-1, -2)).squeeze() * scaling  # [H, sink_size]
        curr_lse_sink = torch.logsumexp(curr_qk_sink, dim=-1)
        curr_w_sink = torch.nn.functional.softmax(curr_qk_sink, dim=-1, dtype=torch.float32).unsqueeze(1)
        curr_o_sink = torch.matmul(curr_w_sink, value_sink)  # [H, 1, D]
        curr_o_sink_norm = torch.norm(curr_o_sink, dim=-1).view(-1)  # [H]

        curr_qk_local = torch.matmul(curr_q, key_local.transpose(-1, -2)).squeeze() * scaling  # [H, l_local]
        curr_lse_local = torch.logsumexp(curr_qk_local, dim=-1)
        curr_w_local = torch.nn.functional.softmax(curr_qk_local, dim=-1, dtype=torch.float32).unsqueeze(1)
        curr_o_local = torch.matmul(curr_w_local, value_local)  # [H, 1, D]
        curr_o_local_norm = torch.norm(curr_o_local, dim=-1).view(-1)  # [H]

        curr_qk_cpu = torch.matmul(curr_q, key_cpu.transpose(-1, -2)).squeeze() * scaling  # [H, l_cpu]
        curr_qk_norm = curr_qk_cpu / curr_q_norm  # [H, l_cpu]
        curr_m1 = torch.mean(curr_qk_norm, dim=-1)  # [H]
        curr_lse_cpu = math.log(l_cpu) + curr_q_norm.view(-1) * curr_m1 + 0.5 * (curr_q_norm.view(-1) ** 2) * pre_m[1]

        m_tmp = torch.maximum(curr_lse_sink, curr_lse_local)  # [H]
        curr_exp_sink = torch.exp(curr_lse_sink - m_tmp).view(-1, 1, 1)
        curr_exp_local = torch.exp(curr_lse_local - m_tmp).view(-1, 1, 1)
        curr_o_stream = (curr_o_sink * curr_exp_sink + curr_o_local * curr_exp_local) / (curr_exp_sink + curr_exp_local)
        curr_o_stream_norm = torch.norm(curr_o_stream, dim=-1).view(-1)  # [H]
        curr_o_stream_norm_max = torch.amax(curr_o_stream_norm, dim=-1).expand(H)  # [H]

        t = [curr_q_norm.view(-1), curr_lse_sink, curr_lse_cpu, curr_lse_local,
             curr_o_sink_norm, curr_o_local_norm, curr_m1, curr_o_stream_norm_max]
        module.data_buffer[:, i, 28:36] = torch.stack(t, dim=-1)

        # 5) cosine pre_q and curr_q
        cosine_q = torch.nn.functional.cosine_similarity(pre_q, curr_q, dim=-1)  # [H, 1]
        module.data_buffer[:, i, 36:37] = cosine_q

        # 6) Quest block
        Y1, Y2, Y3 = None, [], None
        pre_y = []
        for blk in [16, 32, 64, 128]:
            block_num = l_cpu // blk
            key_tmp = key_cpu.reshape(H, block_num, blk, D)
            max_key = torch.amax(key_tmp, dim=-2)  # [H, block_num, D]
            min_key = torch.amin(key_tmp, dim=-2)  # [H, block_num, D]
            curr_quest_qk = torch.sum(torch.max(curr_q * max_key, curr_q * min_key), dim=-1)  # [H, block_num]
            curr_quest_idx = torch.sort(curr_quest_qk, dim=-1, descending=True)[1]  # [H, block_num]

            curr_va, curr_stream = calc_num_p_quest(
                curr_qk,
                curr_attn_weights,  # [H, 1, Length]
                curr_quest_idx,     # [H, L_cpu // blk]
                value,              # [H, Length, D]
                curr_attn_output,   # [H, 1, D]
                start_idx,
                end_idx,
                blk,
                module.rel_error
            )  # [H]
            curr_va = (curr_va * blk) / l_cpu
            if blk == 16:
                Y1 = curr_va
                Y3 = curr_stream.float()
            Y2.append(curr_va)

            pre_quest_qk = torch.sum(torch.max(pre_q * max_key, pre_q * min_key), dim=-1)  # [H, block_num]
            pre_quest_idx = torch.sort(pre_quest_qk, dim=-1, descending=True)[1]  # [H, block_num]

            pre_va, _ = calc_num_p_quest(
                pre_qk,
                pre_attn_weights,   # [H, 1, Length - 1]
                pre_quest_idx,      # [H, L_cpu // blk]
                value[:, :-1, :],   # [H, Length - 1, D]
                pre_attn_output,    # [H, 1, D]
                start_idx,
                end_idx,
                blk,
                module.rel_error
            )  # [H]

            pre_va = (pre_va * blk) / (Length - 1)
            pre_y.append(pre_va)

        Y2 = torch.stack(Y2, dim=1)  # [H, 4]
        X2 = torch.tensor([4., 5., 6., 7.], device=Y2.device, dtype=Y2.dtype)  # [4]
        Xc = X2 - X2.mean()  # [4]
        Yc = Y2 - Y2.mean(dim=-1, keepdim=True)  # [H, 4]
        K = (Yc * Xc).sum(dim=-1) / (Xc * Xc).sum()  # [H]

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
    query = query.float()
    key_states = repeat_kv(key, module.num_key_value_groups).float()
    value_states = repeat_kv(value, module.num_key_value_groups).float()

    qk = torch.matmul(query, key_states.transpose(2, 3)) * scaling  # [1, H, 1, Length]
    attn_weights = nn.functional.softmax(qk, dim=-1, dtype=torch.float32)  # [1, H, 1, Length]
    attn_output = torch.matmul(attn_weights, value_states)  # [1, H, 1, D]

    attn_output = attn_output.transpose(1, 2).contiguous().to(value.dtype)
    return attn_output, attn_weights


def _make_collecting_forward(hf_attn, layer_idx: int, num_heads: int, head_dim: int, kv_groups: int, scaling: float):
    device = hf_attn.q_proj.weight.device

    data_buffer = torch.empty(
        num_heads, 6, 44,
        device=device, dtype=torch.float32,
    )
    data_buffer[:, :, 0] = layer_idx
    data_buffer[:, :, 1] = torch.arange(0, num_heads, 1, device=device).view(num_heads, 1)

    hf_attn.data_buffer = data_buffer

    def collecting_forward(
        self_,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_value: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, head_dim)

        query_states = hf_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = hf_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = hf_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        if hf_attn.use_qk_norm:
            query_states = hf_attn.q_norm(query_states)
            key_states = hf_attn.k_norm(key_states)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_value.update(key_states, value_states, hf_attn.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if hf_attn.config._attn_implementation != "eager":
            if ALL_ATTENTION_FUNCTIONS is not None:
                attention_interface = ALL_ATTENTION_FUNCTIONS[hf_attn.config._attn_implementation]

        if query_states.size(-2) == 1:
            attn_output, attn_weights = eager_attention_forward(
                hf_attn, query_states, key_states, value_states,
                attention_mask,
                dropout=0.0 if not hf_attn.training else hf_attn.attention_dropout,
                scaling=scaling, **kwargs,
            )
        else:
            attn_output, attn_weights = attention_interface(
                hf_attn, query_states, key_states, value_states,
                attention_mask,
                dropout=0.0 if not hf_attn.training else hf_attn.attention_dropout,
                scaling=scaling, **kwargs,
            )
            # All heads on one device: o_max in calc_num_p_quest is a cross-head global.
            home_device = query_states.device

            num_devs = torch.cuda.device_count()
            free_per_dev = [
                torch.cuda.get_device_properties(i).total_memory - torch.cuda.memory_allocated(i)
                for i in range(num_devs)
            ]
            target_dev = torch.device(f"cuda:{max(range(num_devs), key=lambda i: free_per_dev[i])}")

            # Move data collection to target device (KV expansion is ~6 GB in float32)
            query = query_states.float().to(target_dev)
            key = repeat_kv(key_states.to(target_dev), kv_groups).float()
            value = repeat_kv(value_states.to(target_dev), kv_groups).float()

            # Move data_buffer to target (tiny: 96×6×44×4 ≈ 100 KB) and swap
            orig_buffer = hf_attn.data_buffer
            hf_attn.data_buffer = orig_buffer.to(target_dev)

            Length = key.size(-2)
            for l in range(Length, 2500, -2048):
                func(hf_attn,
                     query[0, :, l - 2:l - 1, :],
                     query[0, :, l - 1:l, :],
                     key[0, :, :l, :],
                     value[0, :, :l, :],
                     scaling)

            hf_attn.data_buffer = hf_attn.data_buffer.to(home_device)

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = hf_attn.o_proj(attn_output)
        return attn_output, attn_weights

    return collecting_forward


def patch_model_for_collection(
    model,
    data_filename: str,
    window_size: int = 256,
    sink_size: int = 64,
    rel_error: float = 0.1,
):
    """Replace every Glm4MoeAttention forward with a data-collecting version."""
    import types
    from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeAttention as HFGlm4MoeAttention

    config = model.config

    for layer_idx, decoder_layer in enumerate(model.model.layers):
        attn = decoder_layer.self_attn
        if not isinstance(attn, HFGlm4MoeAttention):
            continue

        attn.data_filename = data_filename
        attn.window_size = window_size
        attn.sink_size = sink_size
        attn.rel_error = rel_error

        new_forward = _make_collecting_forward(
            attn,
            layer_idx=layer_idx,
            num_heads=config.num_attention_heads,
            head_dim=getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
            kv_groups=config.num_attention_heads // config.num_key_value_heads,
            scaling=(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)) ** -0.5,
        )

        attn.forward = types.MethodType(new_forward, attn)

    print(f"[INFO] Patched {layer_idx + 1} attention layers for data collection.")
    print(f"[INFO] Output file: {data_filename}")
