"""Correctness checks for the mosaic.attention operators.

The three classes are built directly -- no model, no Config -- and driven the
way ``mosaic/model/cache.py`` drives them at decode time. Every class
constructs, fills a KV cache and metadata, and runs each of its entry points;
the dense ``full_*`` entry points are compared against an fp32 PyTorch
reference, and the block-sparse ones against a dense reference over exactly the
blocks they select, plus each other.

Single GPU only. Run it directly or through install.sh:

    python -m unittest mosaic.attention.test_attention -v
    python mosaic/attention/test_attention.py
"""

import math
import unittest

import torch

from mosaic.attention import attention, Block_attention, Mosaic_attention
from mosaic.model.metadata import build_metadata


NUM_LAYERS = 2
NUM_REQS = 2
Q_HEAD = 8
KV_HEAD = 2
HEAD_DIM = 128
MAX_LENGTH = 8096
BLOCK_SIZE = 16
BLK_LIST = (16, 32)
GROUP = Q_HEAD // KV_HEAD
METADATA_METHODS = ("quest", "mean", "infllm")

SINK = 64
LOCAL = 64
OFFLOAD_LEN = 8096
FULL_LEN = SINK + OFFLOAD_LEN + LOCAL

# The budget covers the first HOT_TOKENS of the offloaded region: 25 of its 506
# blocks at blk 16, the granularity the numeric checks decode at.
BUDGET = 0.05
HOT_TOKENS = 400


def _inputs(seed=0):
    """Key/value for a prefill plus the decode query.

    Block selection decides which tokens the sparse paths attend, and the two
    implementations cut differently on a tie: the CPU selects blocks scoring
    above the k-th largest (`block_Topk`), the GPU above a threshold found by a
    fixed-iteration search (`TopK`). Ties are the norm for random keys, so the
    scores are made unambiguous instead: only the tokens the budget covers
    score high, by a margin far wider than the spread of the scores themselves.

    The query is dominated by one dimension, which carries that margin, with a
    small random remainder in every other dimension so the q.k dot product is
    still a real sum over the head rather than a single element.
    """
    gen = torch.Generator().manual_seed(seed)

    _device()  # the C++ side adopts whatever device is current at construction
    query = torch.randn(NUM_REQS, Q_HEAD, HEAD_DIM, generator=gen) * 0.2
    query[..., 0] = 1.0

    key = torch.randn(NUM_REQS, KV_HEAD, FULL_LEN, HEAD_DIM, generator=gen)
    key[..., 0] = -30.0
    key[:, :, SINK:SINK + HOT_TOKENS, 0] = 30.0
    key[:, :, SINK:SINK + HOT_TOKENS, 0] += torch.randn(
        NUM_REQS, KV_HEAD, HOT_TOKENS, generator=gen) * 5.0

    value = torch.randn(NUM_REQS, KV_HEAD, FULL_LEN, HEAD_DIM, generator=gen) * 30.0

    # build_metadata's "infllm" branch reads a query of the full prefill length.
    prefill_query = torch.randn(1, Q_HEAD, FULL_LEN, HEAD_DIM, generator=gen)

    return (
        query.to(torch.bfloat16).cuda(),
        prefill_query.to(torch.bfloat16).cuda(),
        key.to(torch.bfloat16).cuda(),
        value.to(torch.bfloat16).cuda(),
    )


def _reference(query, key, value, n_tokens=None):
    """Softmax(q k^T / sqrt(D)) v over the offloaded region.

    Returns (output [R, Q, D], lse [R, Q]) in fp32; lse is in log2, the unit
    the operators merge in (the / log(2) in the merge step of
    attention_cpu.cu and attention_gpu.cu).

    `n_tokens` limits the region to the blocks the sparse paths select.
    """
    length = key.shape[2] if n_tokens is None else n_tokens
    q = query.float().view(NUM_REQS, KV_HEAD, GROUP, HEAD_DIM)
    k = key[:, :, :length, :].float()
    v = value[:, :, :length, :].float()

    logits = torch.einsum("rkgd,rkld->rkgl", q, k) * (HEAD_DIM ** -0.5)
    lse = torch.logsumexp(logits, dim=-1) / math.log(2.0)
    out = torch.einsum("rkgl,rkld->rkgd", torch.softmax(logits, dim=-1), v)
    return out.reshape(NUM_REQS, Q_HEAD, HEAD_DIM), lse.reshape(NUM_REQS, Q_HEAD)


def _offload_slice(tensor):
    return tensor[:, :, SINK:SINK + OFFLOAD_LEN]


def _device():
    if not torch.cuda.is_available():
        raise RuntimeError("the attention operators need a CUDA device")
    torch.cuda.set_device(0)
    return torch.device("cuda:0")


class _Fixture:
    """An operator, the tensors it was fed, and a scratch output buffer."""

    def __init__(self, op, query, key, value, budget):
        self.op = op
        self.query = query
        self.key = key
        self.value = value
        # The operator keeps a bare pointer into the budget tensor, never the
        # tensor itself, so it has to stay referenced here (cache.py holds it
        # on the cache object for the same reason).
        self.budget = budget

    def run(self, method, *args):
        """Calls op.<method>(*args) and returns the synced output/lse pair."""
        out = torch.zeros(NUM_REQS, Q_HEAD, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        lse = torch.zeros(NUM_REQS, Q_HEAD, dtype=torch.float32, device="cuda")
        getattr(self.op, method)(*args, self.query, out, lse)
        torch.cuda.synchronize()
        return out, lse

    def dense(self, n_tokens=None):
        return _reference(self.query, _offload_slice(self.key), _offload_slice(self.value), n_tokens)


def _fill(op, prefill_query, key, value, blk_list, method):
    """Replays the prefill half of cache.py: KV, then one metadata table per blk."""
    for req in range(NUM_REQS):
        for layer in range(NUM_LAYERS):
            op.fill_kv(layer, req, _offload_slice(key)[req:req + 1].contiguous(),
                       _offload_slice(value)[req:req + 1].contiguous())
    for req in range(NUM_REQS):
        if not blk_list:  # the dense operator carries no metadata
            break
        # build_metadata takes one request's keys, as cache.py calls it.
        meta = build_metadata(
            prefill_query, key[req:req + 1], SINK, SINK + OFFLOAD_LEN, list(blk_list), method, LOCAL)
        for layer in range(NUM_LAYERS):
            for blk in blk_list:
                key1, key2 = meta[blk]
                op.fill_metadata(layer, req, blk, key1, key2)
    torch.cuda.synchronize()


def _full_fixture(method):
    query, prefill_query, key, value = _inputs()
    op = attention(NUM_LAYERS, NUM_REQS, Q_HEAD, KV_HEAD, MAX_LENGTH, HEAD_DIM)
    op.init()
    _fill(op, prefill_query, key, value, (), method)
    return _Fixture(op, query, key, value, None)


def _block_fixture(method, budget=BUDGET):
    query, prefill_query, key, value = _inputs()
    blk_list = [BLOCK_SIZE]
    budget_buffer = torch.full((NUM_REQS, Q_HEAD), budget, dtype=torch.float32, device="cuda")
    op = Block_attention(
        NUM_LAYERS, NUM_REQS, Q_HEAD, KV_HEAD, MAX_LENGTH, HEAD_DIM, BLOCK_SIZE,
        torch.tensor(blk_list, dtype=torch.int32),
        torch.ones(len(blk_list), dtype=torch.bool),
        budget_buffer,
        metadata_method=method,
        devices=[0],
    )
    op.init()
    _fill(op, prefill_query, key, value, blk_list, method)
    return _Fixture(op, query, key, value, budget_buffer)


def _mosaic_fixture(method, budget=BUDGET, dynamic=False, skip_streaming=False):
    query, prefill_query, key, value = _inputs()
    blk_list = list(BLK_LIST)
    # Three planes: the budget header get_blk rewrites, then the k and streaming
    # planes it reads (see Mosaic_attention::load_budget).
    budget_buffer = torch.zeros(3, NUM_REQS, Q_HEAD, dtype=torch.float32, device="cuda")
    budget_buffer[0] = budget
    op = Mosaic_attention(
        NUM_LAYERS, NUM_REQS, Q_HEAD, KV_HEAD, MAX_LENGTH, HEAD_DIM, BLOCK_SIZE,
        torch.tensor(blk_list, dtype=torch.int32),
        torch.ones(len(blk_list), dtype=torch.bool),
        budget_buffer,
        int(dynamic),
        int(skip_streaming),
        metadata_method=method,
        devices=[0],
    )
    op.init()
    _fill(op, prefill_query, key, value, blk_list, method)
    return _Fixture(op, query, key, value, budget_buffer)


class AttentionTest(unittest.TestCase):
    """The dense `attention` operator."""

    def check(self, method):
        fx = _full_fixture(method)
        want_out, want_lse = fx.dense()
        for entry in ("full_cpu_attention", "full_gpu_attention"):
            for layer in range(NUM_LAYERS):
                out, lse = fx.run(entry, layer)
                torch.testing.assert_close(
                    out.float(), want_out, rtol=2e-2, atol=2e-2,
                    msg=f"{method}: {entry} layer {layer} output")
                torch.testing.assert_close(
                    lse, want_lse, rtol=2e-2, atol=2e-2,
                    msg=f"{method}: {entry} layer {layer} lse")

    def test_quest(self):
        self.check("quest")

    def test_mean(self):
        self.check("mean")

    def test_infllm(self):
        self.check("infllm")

    def test_cpu_and_gpu_agree(self):
        """The two backends run the same arithmetic; they must not drift apart."""
        for method in METADATA_METHODS:
            fx = _full_fixture(method)
            cpu_out, cpu_lse = fx.run("full_cpu_attention", 0)
            gpu_out, gpu_lse = fx.run("full_gpu_attention", 0)
            torch.testing.assert_close(
                gpu_out.float(), cpu_out.float(), rtol=1e-2, atol=1e-2,
                msg=f"{method}: full_gpu vs full_cpu output")
            torch.testing.assert_close(
                gpu_lse, cpu_lse, rtol=1e-2, atol=1e-2,
                msg=f"{method}: full_gpu vs full_cpu lse")


SPARSE_ENTRIES = (
    "sparse_cpu_attention",
    "sparse_gpu_attention",
    "sparse_half_parallel_attention",
)


class BlockAttentionTest(unittest.TestCase):
    """The block-sparse operator, one fixed block size."""

    def check(self, method):
        fx = _block_fixture(method)
        # The budget's blocks are the hot ones, so the selected tokens are the
        # first HOT_TOKENS of the offloaded region.
        want_out, want_lse = fx.dense(n_tokens=HOT_TOKENS)
        results = {}
        for entry in SPARSE_ENTRIES:
            out, lse = fx.run(entry, 0)
            torch.testing.assert_close(
                out.float(), want_out, rtol=2e-2, atol=2e-2,
                msg=f"{method}: {entry} output over the selected blocks")
            torch.testing.assert_close(
                lse, want_lse, rtol=2e-2, atol=2e-2,
                msg=f"{method}: {entry} lse over the selected blocks")
            results[entry] = out

        for entry, out in results.items():
            torch.testing.assert_close(
                out.float(), results[SPARSE_ENTRIES[0]].float(), rtol=1e-2, atol=1e-2,
                msg=f"{method}: {entry} vs {SPARSE_ENTRIES[0]}")

    def test_quest(self):
        self.check("quest")

    def test_mean(self):
        self.check("mean")

    def test_infllm(self):
        self.check("infllm")

    def test_all_blocks_selected(self):
        """A budget covering every block attends the whole offloaded region."""
        fx = _block_fixture("quest", budget=1.0)
        want_out, _ = fx.dense()
        out, _ = fx.run("sparse_cpu_attention", 0)
        torch.testing.assert_close(
            out.float(), want_out, rtol=2e-2, atol=2e-2,
            msg="budget 1.0 should reduce to dense attention over the region")


class MosaicAttentionTest(unittest.TestCase):
    """The block-sparse operator with a dynamic block size."""

    ENTRIES = SPARSE_ENTRIES + (
        "sparse_static_parallel_attention",
        "sparse_auto_parallel_attention",
    )

    def check(self, method):
        # A fixed block size keeps the selected token range known: BLOCK_SIZE,
        # not whichever size get_blk would pick, drives the decode.
        fx = _mosaic_fixture(method)
        want_out, want_lse = fx.dense(n_tokens=HOT_TOKENS)
        results = {}
        for entry in self.ENTRIES:
            out, lse = fx.run(entry, 0)
            torch.testing.assert_close(
                out.float(), want_out, rtol=2e-2, atol=2e-2,
                msg=f"{method}: {entry} output over the selected blocks")
            torch.testing.assert_close(
                lse, want_lse, rtol=2e-2, atol=2e-2,
                msg=f"{method}: {entry} lse over the selected blocks")
            results[entry] = out

        for entry, out in results.items():
            torch.testing.assert_close(
                out.float(), results[SPARSE_ENTRIES[0]].float(), rtol=1e-2, atol=1e-2,
                msg=f"{method}: {entry} vs {SPARSE_ENTRIES[0]}")

    def test_quest(self):
        self.check("quest")

    def test_mean(self):
        self.check("mean")

    def test_infllm(self):
        self.check("infllm")

    def test_dynamic_block_size(self):
        """get_blk picks among blk_list; every entry point must still run."""
        fx = _mosaic_fixture("quest", dynamic=True, skip_streaming=True)
        for entry in self.ENTRIES:
            out, lse = fx.run(entry, 0)
            self.assertTrue(torch.isfinite(out.float()).all(), f"{entry}: non-finite output")
            self.assertTrue(torch.isfinite(lse).all(), f"{entry}: non-finite lse")


if __name__ == "__main__":
    _device()
    unittest.main(verbosity=2)
