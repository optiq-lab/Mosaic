import torch
import triton
import triton.language as tl
from typing import Tuple



def stack_expert_weights(
    experts: list,
    dtype: torch.dtype = None,
    device: torch.device = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack expert weights+bias into (E,N,K) tensors.

    Returns (w1, w2, b1, b2) where b1/b2 may be None if no bias.
    """
    if device is None:
        device = experts[0].gate_proj.weight.device
    if dtype is None:
        dtype = experts[0].gate_proj.weight.dtype
    E = len(experts)
    I2, H = experts[0].gate_proj.weight.shape   # I2 = 2*intermediate
    I = I2 // 2
    w1 = torch.empty(E, I2, H, dtype=dtype, device=device)
    w2 = torch.empty(E, H, I, dtype=dtype, device=device)
    has_b1 = experts[0].gate_proj.bias is not None
    has_b2 = experts[0].down_proj.bias is not None
    b1 = torch.empty(E, I2, dtype=dtype, device=device) if has_b1 else None
    b2 = torch.empty(E, H, dtype=dtype, device=device) if has_b2 else None
    for i, exp in enumerate(experts):
        w1[i].copy_(exp.gate_proj.weight.data)
        w2[i].copy_(exp.down_proj.weight.data)
        if has_b1:
            b1[i].copy_(exp.gate_proj.bias.data)
        if has_b2:
            b2[i].copy_(exp.down_proj.bias.data)
    return w1, w2, b1, b2



@triton.jit
def _write_zeros(
    c_ptr, stride_cm, stride_cn,
    pid_n, N, offs_token, token_mask,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, compute_type: tl.constexpr,
):
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_cn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)


# ===========================================================================
# Main fused MoE kernel
# ===========================================================================

@triton.jit
def fused_moe_kernel(
    a_ptr, b_ptr, c_ptr,
    topk_weights_ptr, sorted_token_ids_ptr, expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N, K, EM, num_valid_tokens,
    stride_am, stride_ak,
    stride_be, stride_bk, stride_bn,
    stride_cm, stride_cn,
    naive_block_assignment: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = tl.minimum(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return

    if not naive_block_assignment:
        offs_token = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + offs)
    else:
        offs_token = tl.where(offs == 0, pid_m, num_valid_tokens)
    offs_token = offs_token.to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        _write_zeros(c_ptr, stride_cm, stride_cn, pid_n, N,
                     offs_token, token_mask,
                     BLOCK_SIZE_M, BLOCK_SIZE_N, compute_type)
        return

    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)) % N
    offs_k = tl.arange(0, BLOCK_SIZE_K)

    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + off_experts * stride_be + (
        offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        k_rem = K - k * BLOCK_SIZE_K
        a = tl.load(a_ptrs,
                    mask=token_mask[:, None] & (offs_k[None, :] < k_rem),
                    other=0.0)
        b = tl.load(b_ptrs,
                    mask=((k * BLOCK_SIZE_K + offs_k)[:, None] < K) &
                         (offs_bn[None, :] < N),
                    other=0.0)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk

    if MUL_ROUTED_WEIGHT:
        w = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        acc *= w[:, None].to(tl.float32)

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_ptrs = c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :]
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(c_ptrs, acc, mask=c_mask)



def get_moe_config(M: int, E: int, N: int, K: int, topk: int) -> dict:
    """vLLM-style adaptive tile sizes for bf16."""
    if M <= 32:
        block_m = 16; block_n = 64; block_k = 128; warps = 4; stages = 4
    elif M <= 96:
        block_m = 32; block_n = 64; block_k = 128; warps = 4; stages = 4
    elif M <= 512:
        block_m = 64; block_n = 128; block_k = 128; warps = 4; stages = 3
    else:
        block_m = 128; block_n = 128; block_k = 64; warps = 8; stages = 3

    tokens_per_expert = M // max(E, 1)
    group_m = 16 if tokens_per_expert > 128 else 1

    return {
        "BLOCK_SIZE_M": block_m, "BLOCK_SIZE_N": block_n,
        "BLOCK_SIZE_K": block_k, "GROUP_SIZE_M": group_m,
        "num_warps": warps, "num_stages": stages,
    }


def invoke_fused_moe_kernel(
    A: torch.Tensor,           # (M, K) or (M*top_k, K)
    B: torch.Tensor,           # (E, N, K) stacked weights
    C: torch.Tensor,           # (M*top_k, N) output
    topk_weights: torch.Tensor,  # (M, top_k) or None
    sorted_token_ids: torch.Tensor | None,
    expert_ids: torch.Tensor,  # (num_blocks,) or (M*top_k,)
    num_tokens_post_padded: torch.Tensor,
    mul_routed_weight: bool,
    top_k: int,
    config: dict,
    compute_type: tl.dtype = tl.bfloat16,
):
    assert topk_weights is not None or not mul_routed_weight
    assert sorted_token_ids is None or sorted_token_ids.stride(0) == 1

    M = A.size(0)
    num_tokens_s = M * top_k
    if sorted_token_ids is not None:
        EM = sorted_token_ids.size(0)
        if A.size(0) < config["BLOCK_SIZE_M"]:
            EM = min(EM, A.size(0) * top_k * config["BLOCK_SIZE_M"])
    else:
        EM = num_tokens_s * config["BLOCK_SIZE_M"]

    grid = lambda meta: (
        triton.cdiv(EM, meta["BLOCK_SIZE_M"]) *
        triton.cdiv(B.size(1), meta["BLOCK_SIZE_N"]),
    )

    # empty tensors as sentinel for optional args
    _empty_i64 = torch.empty(0, device=A.device, dtype=torch.int64)
    _empty_f32 = torch.empty(0, device=A.device, dtype=torch.float32)

    num_tokens_post_padded = num_tokens_post_padded.to(torch.int32)

    fused_moe_kernel[grid](
        A, B, C,
        topk_weights if mul_routed_weight else _empty_f32,
        sorted_token_ids if sorted_token_ids is not None else _empty_i64,
        expert_ids,
        num_tokens_post_padded,
        B.size(1),  # N
        B.size(2),  # K
        EM,
        num_tokens_s,
        A.stride(0), A.stride(1),
        B.stride(0), B.stride(2), B.stride(1),
        C.stride(0), C.stride(1),
        naive_block_assignment=(sorted_token_ids is None),
        BLOCK_SIZE_M=config["BLOCK_SIZE_M"],
        BLOCK_SIZE_N=config["BLOCK_SIZE_N"],
        BLOCK_SIZE_K=config["BLOCK_SIZE_K"],
        GROUP_SIZE_M=config["GROUP_SIZE_M"],
        MUL_ROUTED_WEIGHT=mul_routed_weight,
        top_k=top_k,
        compute_type=compute_type,
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )
