import torch
import torch.nn.functional as F
from mosaic.model.fused_moe_triton_kernel import (
    invoke_fused_moe_kernel, get_moe_config, stack_expert_weights,
)


def _build_expert_maps(num_devices, experts_per_device, n_routed_experts):
    """per-device: global expert id → local id (-1 for non-local)."""
    maps = {}
    for di in range(num_devices):
        start = di * experts_per_device
        end = start + experts_per_device
        em = torch.full((n_routed_experts,), -1, dtype=torch.int64)
        for e in range(start, end):
            em[e] = e - start
        maps[di] = em
    return maps


def _stack_and_free(moe_module):
    """Stack expert weights+bias per device, free individual weights."""
    w1s, w2s, b1s, b2s = {}, {}, {}, {}
    for di, dev in enumerate(moe_module.parallel_devices):
        start = di * moe_module.experts_per_device
        end = start + moe_module.experts_per_device
        experts = [moe_module.experts[i] for i in range(start, end)]
        w1s[di], w2s[di], b1s[di], b2s[di] = stack_expert_weights(
            experts, device=dev)
        for exp in experts:
            exp.gate_proj = None
            exp.up_proj = None
            exp.down_proj = None
    return w1s, w2s, b1s, b2s


def decode_forward(
    hidden_states, topk_ids, topk_weights,
    w1_stack, w2_stack, b1_stack, b2_stack, expert_maps,
    parallel_devices, main_device, shared_experts,
):
    """Forward pass for the MoE layer in decode mode."""
    M, top_k = topk_ids.shape
    I_val = w1_stack[0].shape[1] // 2
    has_b1 = b1_stack[0] is not None
    has_b2 = b2_stack[0] is not None

    full_out = torch.zeros(M, top_k, hidden_states.shape[-1],
                           device=main_device, dtype=hidden_states.dtype)

    for di, dev in enumerate(parallel_devices):
        with torch.cuda.device(dev):
            hs_d = hidden_states.to(dev, non_blocking=True)
            wgt_d = topk_weights.to(dev, non_blocking=True)

            remapped = expert_maps[di][topk_ids.view(-1).to(dev)]

            cfg = get_moe_config(
                M, w1_stack[di].shape[0],
                w1_stack[di].shape[1], hidden_states.shape[-1], top_k)

            gate_up = torch.empty(
                M * top_k, w1_stack[di].shape[1],
                device=dev, dtype=hidden_states.dtype)
            num_tokens_post = torch.full(
                (1,), M * top_k * cfg["BLOCK_SIZE_M"],
                device=dev, dtype=torch.int32)
            invoke_fused_moe_kernel(
                hs_d, w1_stack[di], gate_up,
                None, None, remapped, num_tokens_post,
                mul_routed_weight=False, top_k=top_k, config=cfg)

            # Add gate-up bias (before activation)
            if has_b1:
                valid = remapped >= 0
                gate_up[valid] += b1_stack[di][remapped[valid]]

            gate_up_3d = gate_up.view(M, top_k, -1)
            gate, up = gate_up_3d[..., :I_val], gate_up_3d[..., I_val:]
            act = (F.silu(gate) * up).reshape(-1, I_val)

            cfg2 = get_moe_config(
                M, w2_stack[di].shape[0],
                w2_stack[di].shape[1], I_val, top_k)
            down = torch.empty(
                M * top_k, hidden_states.shape[-1],
                device=dev, dtype=hidden_states.dtype)
            invoke_fused_moe_kernel(
                act, w2_stack[di], down,
                wgt_d, None, remapped, num_tokens_post,
                mul_routed_weight=True, top_k=1, config=cfg2)

            # Add down bias (weighted by router weights)
            if has_b2:
                valid = remapped >= 0
                down[valid] += b2_stack[di][remapped[valid]] * wgt_d.view(-1, 1)[valid]

            full_out += down.view(M, top_k, -1).to(main_device)

    return full_out.sum(dim=1)


def prefill_forward(
    hidden_states, topk_ids, topk_weights,
    w1_stack, w2_stack, b1_stack, b2_stack,
    parallel_devices, main_device, shared_experts,
):
    """Per-expert F.linear using stacked weights (cuBLAS, best for prefill)."""
    M, top_k_orig = topk_ids.shape
    E_local = w1_stack[0].shape[0]
    K_hid = hidden_states.shape[-1]

    final = torch.zeros(M, K_hid, device=main_device,
                        dtype=hidden_states.dtype)

    for di, dev in enumerate(parallel_devices):
        es = di * E_local
        hs_dev = hidden_states.to(dev)
        idx_dev = topk_ids.to(dev)
        w_dev = topk_weights.to(dev)
        w1_dev = w1_stack[di]
        w2_dev = w2_stack[di]
        b1_dev = b1_stack[di] if b1_stack[0] is not None else None
        b2_dev = b2_stack[di] if b2_stack[0] is not None else None

        partial = torch.zeros_like(hs_dev, dtype=w_dev.dtype)
        mask = (idx_dev >= es) & (idx_dev < es + E_local)
        t_idx, s_idx = mask.nonzero(as_tuple=True)

        if t_idx.numel() > 0:
            eids = idx_dev[t_idx, s_idx]
            wgt = w_dev[t_idx, s_idx]
            so = eids.argsort()
            t_idx = t_idx[so]; wgt = wgt[so]; eids = eids[so]
            unique_e, counts = eids.unique_consecutive(return_counts=True)
            pos = 0
            for ge_t, cnt in zip(unique_e, counts):
                ge = ge_t.item(); n = cnt.item()
                t = t_idx[pos:pos+n]; w = wgt[pos:pos+n]; x = hs_dev[t]
                local_id = ge - es
                b1 = b1_dev[local_id] if b1_dev is not None else None
                b2 = b2_dev[local_id] if b2_dev is not None else None
                gate_up = F.linear(x, w1_dev[local_id], b1)
                gate, up = gate_up.chunk(2, dim=-1)
                out = F.linear(F.silu(gate) * up, w2_dev[local_id], b2)
                partial.index_add_(0, t, out * w.unsqueeze(-1))
                pos += n

        final += partial.to(main_device)

    return final
