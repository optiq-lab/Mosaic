import torch

KREPR_TOPK = 2

def infllm_significance(query, key, start, end, local_size):
    """InfLLM significance r_m for every key position, in one pass.

    Args:
        query: [1, q_head, L, D]
        key: [1, kv_head, L, D]
        start, end: the offloaded region [start, end) in token positions
        local_size: local window length

    Returns:
        [kv_head, L] fp32 significance, one row per kv head.
    """
    kv_head = key.shape[1]
    head_dim = key.shape[-1]
    head_groups = query.shape[1] // kv_head
    scaling = head_dim ** (-0.5)

    key_t = key[0].unsqueeze(1).expand(-1, head_groups, -1, -1)  # [kv_head, G, L, D]
    sig_end = min(key_t.shape[2], end + local_size)
    sig = torch.zeros(kv_head, key_t.shape[2], device=query.device, dtype=torch.float32)  # [kv_head, L]
    sig_chunk = 256
    q0 = query[0].contiguous().view(kv_head, head_groups, -1, head_dim)  # [kv_head, G, L, D]
    # chunk list: the partial-window chunk first (queries j < local_size), then
    # full-window chunks from max(start, local_size)
    chunks = []
    if start < local_size:
        chunks.append((start, min(sig_end, local_size)))
    chunks.extend((st, min(st + sig_chunk, sig_end)) for st in range(max(start, local_size), sig_end, sig_chunk))
    # Causal and window masks: query j attends keys (j-local_size, j). In
    # relative coordinates (band index i, query offset j' = j - st) that is
    # j' <= i < j' + local_size; with j_rel = j' + local_size, the killed
    # entries are i >= j_rel or i < j_rel - local_size.
    j_rel = torch.arange(local_size, local_size + sig_chunk, device=query.device)[:, None]  # [C, 1]
    i_rel = torch.arange(sig_chunk + local_size, device=query.device)[None, :]  # [1, n_band]
    rel_mask = ((i_rel >= j_rel) | (i_rel < j_rel - local_size)).unsqueeze(0).unsqueeze(0)  # [1, 1, C, n_band]
    for st, ed in chunks:
        C = ed - st
        k_lo = max(0, st - local_size)  # 0 only for the partial-window chunk
        k_band = key_t[:, :, k_lo:ed, :]  # [kv_head, G, n_band, D]
        q_chunk = q0[:, :, st:ed, :]  # [kv_head, G, C, D]
        logits = torch.matmul(q_chunk, k_band.transpose(-1, -2)).float() * scaling  # [kv_head, G, C, n_band]
        if C == sig_chunk:
            mask = rel_mask
        else:
            abs_idx = torch.arange(k_lo, ed, device=logits.device)  # [n_band]
            q_pos = torch.arange(st, ed, device=logits.device)  # [C]
            mask = ((abs_idx.unsqueeze(0) >= q_pos.unsqueeze(-1)) |
                    (abs_idx.unsqueeze(0) < (q_pos - local_size).unsqueeze(-1))).unsqueeze(0).unsqueeze(0)  # [1, 1, C, n_band]
        logits = logits.masked_fill(mask, float("-inf"))
        p = torch.nn.functional.softmax(logits, dim=-1, dtype=torch.float32)  # [kv_head, G, C, n_band]
        sig[:, k_lo:ed] += p.sum(dim=(1, 2))  # sum over head groups and query positions
    return sig


def build_metadata(query, key, start, end, block_sizes, metadata_method, local_size):
    """Per-block key metadata for each block size in `block_sizes`.

    Args:
        query: [1, q_head, L, D] — only read by the "infllm" method
        key: [1, kv_head, L, D]
        start, end: the offloaded region [start, end) in token positions
        block_sizes: sequence of ints — one metadata table per entry
        metadata_method: "quest" (max/min) | "mean" | "infllm" (top-KREPR_TOPK)
        local_size: local window length — only read by "infllm"

    Returns:
        {blk: (key1, key2)}; "mean" returns an empty second tensor (see below),
        every other method returns two real [1, kv_head, block_num, D] tensors.
    """
    kv_head = key.shape[1]
    head_dim = key.shape[-1]
    l_cpu = end - start

    # The significance pass does not depend on the block size, so it is paid
    # once here rather than once per entry of block_sizes.
    if metadata_method == "infllm":
        sig = infllm_significance(query, key, start, end, local_size)  # [kv_head, L]

    return_res = {}
    for blk in block_sizes:
        block_num = l_cpu // blk
        key_tmp = key[:, :, start:end, :].reshape(1, kv_head, block_num, blk, head_dim)  # [1, kv_head, block_num, blk, D]
        if metadata_method == "mean":
            # mean metadata: one aggregated vector per block (half the
            # memory of quest max/min), scored by the plain inner product.
            # fill_metadata always takes (key1, key2): pass an empty
            # tensor as key2 (pybind cannot default-construct an
            # at::Tensor argument -- a default value serializes to None,
            # which at::Tensor parameters reject).
            mean_key = torch.mean(key_tmp, dim=-2)  # [1, kv_head, block_num, D]
            return_res[blk] = (mean_key, torch.Tensor())
        elif metadata_method == "infllm":
            # Representative keys: the KREPR_TOPK (= 2, matching the C++
            # kReprTopk) keys per block with the highest significance,
            # gathered per kv_head and NOT averaged (the paper's semantics).
            sig_blocks = sig[:, start:end].view(kv_head, block_num, blk)  # [kv_head, block_num, blk]
            top_idx = torch.topk(sig_blocks, KREPR_TOPK, dim=-1).indices  # [kv_head, block_num, 2]
            key_selected = torch.gather(key_tmp[0], -2, top_idx.unsqueeze(-1).expand(-1, -1, -1, head_dim))  # [kv_head, block_num, 2, D]
            repr_key1 = key_selected[:, :, 0, :].unsqueeze(0)  # [1, kv_head, block_num, D]
            repr_key2 = key_selected[:, :, 1, :].unsqueeze(0)  # [1, kv_head, block_num, D]
            return_res[blk] = (repr_key1, repr_key2)
        else:
            max_key = torch.amax(key_tmp, dim=-2)  # [1, kv_head, block_num, D]
            min_key = torch.amin(key_tmp, dim=-2)  # [1, kv_head, block_num, D]
            return_res[blk] = (max_key, min_key)
    return return_res


def score_blocks(pre_q, key1, key2, metadata_method):
    """Score every block of one table against the decode query, per head group.

    This is the score the kernels compute when they load a block's metadata
    vector(s), so a consumer that ranks blocks by it ranks them the way the
    operator will.

    Args:
        pre_q: [kv_head, head_groups, 1, D]
        key1, key2: a metadata tuple from :func:`build_metadata` — key2 is the
            empty tensor for "mean"
        metadata_method: same three values as :func:`build_metadata`

    Returns:
        [kv_head, head_groups, block_num]
    """
    head_groups = pre_q.size(1)
    if metadata_method == "mean":
        mean_key_expanded = key1[0].unsqueeze(1).expand(-1, head_groups, -1, -1)  # [kv_head, head_groups, block_num, D]
        return torch.sum(pre_q * mean_key_expanded, dim=-1)
    elif metadata_method == "infllm":
        repr1_expanded = key1[0].unsqueeze(1).expand(-1, head_groups, -1, -1)  # [kv_head, head_groups, block_num, D]
        repr2_expanded = key2[0].unsqueeze(1).expand(-1, head_groups, -1, -1)  # [kv_head, head_groups, block_num, D]
        return torch.sum(pre_q * repr1_expanded + pre_q * repr2_expanded, dim=-1)
    else:
        max_key_expanded = key1[0].unsqueeze(1).expand(-1, head_groups, -1, -1)  # [kv_head, head_groups, block_num, D]
        min_key_expanded = key2[0].unsqueeze(1).expand(-1, head_groups, -1, -1)  # [kv_head, head_groups, block_num, D]
        return torch.sum(torch.max(pre_q * max_key_expanded, pre_q * min_key_expanded), dim=-1)
