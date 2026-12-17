# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1250 MXFP4 sparse indexer (AITER OPUS) on a block-major paged cache:
dense logits against dequantized MXFP4 and the candidate gather against the
masked dense top-k."""

import pytest
import torch

from vllm.v1.attention.ops.rocm_opus_mxfp4_indexer import (
    OPUS_PAGE_ROWS,
    opus_mxfp4_indexer_supported,
    opus_mxfp4_logits,
)
from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import _remap_compact_topk

pytestmark = pytest.mark.skipif(
    not opus_mxfp4_indexer_supported(),
    reason="needs gfx1250 and AITER's OPUS MXFP4 MQA logits with kv_block_bytes",
)
if opus_mxfp4_indexer_supported():
    from aiter.ops.triton.attention.pa_mqa_logits_mxfp4 import build_candidate_gather

H, D, ROPE = 32, 128, 64
TOPK = 512
DEV = "cuda"
_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def _aiter_ops():
    from aiter.ops.triton.fusions.k_norm_rope_mxfp4_cache import (
        k_norm_rope_mxfp4_cache,
    )
    from aiter.ops.triton.rope.q_rope_mxfp4_quant import q_rope_mxfp4_quant

    return k_norm_rope_mxfp4_cache, q_rope_mxfp4_quant


def _cos_sin(max_pos: int) -> torch.Tensor:
    inv = 1.0 / (10000 ** (torch.arange(0, ROPE, 2, device=DEV) / ROPE))
    f = torch.arange(max_pos, device=DEV)[:, None] * inv[None, :]
    return torch.cat([f.cos(), f.sin()], -1).float()


def _dequant(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """[..., 64] e2m1 (low nibble first) and [..., 4] e8m0 -> [..., 128] fp32."""
    lut = torch.tensor(_E2M1, device=packed.device)
    lut = torch.cat([lut, -lut])
    lo, hi = packed & 0xF, packed >> 4
    vals = torch.stack([lut[lo.long()], lut[hi.long()]], -1).flatten(-2)
    scale = torch.exp2(scales.float() - 127.0)
    return (vals.view(*vals.shape[:-1], 4, 32) * scale[..., None]).flatten(-2)


def _logits(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """sum_h relu(q[r, h] . k[c]) * w[r, h]: q [rows, H, D], k [ctx, D]."""
    return (torch.einsum("rhd,cd->rhc", q, k).relu() * w[..., None]).sum(1)


class _Pool:
    """A block-major pool: each block's index page, then foreign bytes."""

    def __init__(self, ctx: int, page_entries: int, seed: int):
        torch.manual_seed(seed)
        self.B = -(-(page_entries * 68 + 1536) // 512) * 512
        nb_seq = -(-ctx // page_entries)
        nb = nb_seq + 5
        self.raw = torch.randint(0, 256, (nb * self.B,), dtype=torch.uint8, device=DEV)
        self.cache = torch.as_strided(self.raw, (nb, page_entries, 68), (self.B, 68, 1))
        self.table = torch.randperm(nb, device=DEV)[:nb_seq].int()[None, :]
        self.cs = _cos_sin(max(ctx, 4096) + 64)
        k_pre = torch.randn(ctx, D, device=DEV).bfloat16()
        pos = torch.arange(ctx, device=DEV)
        slots = (
            self.table[0].long()[pos // page_entries] * page_entries
            + pos % page_entries
        )
        write, _ = _aiter_ops()
        norm_w = torch.ones(D, device=DEV).bfloat16()
        write(k_pre, pos, self.cs, norm_w, 1e-6, self.cache, slots, 1)
        blk = self.raw.view(nb, self.B)[self.table[0].long()]
        vals = blk[:, : page_entries * 64].reshape(-1, 64)[:ctx]
        scl = blk[:, page_entries * 64 : page_entries * 68].reshape(-1, 4)[:ctx]
        self.k_fp4 = _dequant(vals, scl)

    def queries(self, rows: int, positions: torch.Tensor):
        q = torch.randn(rows, H, D, device=DEV).bfloat16()
        w = torch.randn(rows, H, device=DEV) * 0.1
        _, quant = _aiter_ops()
        qp, qs, wb = quant(q, positions, self.cs, w, 1.0, weights_dtype=torch.bfloat16)
        return qp, qs, wb, _dequant(qp, qs), wb.float()


def _starts(seqs: int, step: int = 1) -> torch.Tensor:
    return torch.arange(0, (seqs + 1) * step, step, dtype=torch.int32, device=DEV)


def _check_dense(out, ends, ref):
    for r in range(ends.numel()):
        e = int(ends[r])
        torch.testing.assert_close(out[r, :e], ref[r, :e], rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize("page_entries", [64, 128])
@pytest.mark.parametrize("next_n", [1, 4])
def test_dense_decode(page_entries: int, next_n: int):
    ctx, seqs = 6000, 3
    pool = _Pool(ctx, page_entries, seed=page_entries + next_n)
    rows = seqs * next_n
    ends = torch.tensor(
        [ctx - 400 * s - (next_n - 1 - j) for s in range(seqs) for j in range(next_n)],
        dtype=torch.int32,
        device=DEV,
    )
    qp, qs, wb, q_fp4, w = pool.queries(rows, ends.long() - 1)
    width = ctx + 100
    out = torch.full((rows, width), float("nan"), device=DEV)
    table = pool.table.expand(seqs, -1).contiguous()
    opus_mxfp4_logits(
        qp, qs, wb, pool.cache, table, _starts(seqs, next_n), ends, width, out, next_n
    )
    _check_dense(out, ends, _logits(q_fp4, pool.k_fp4, w))


def test_dense_prefill_two_requests():
    ctx = 5000
    pool = _Pool(ctx, 128, seed=7)
    ends = torch.cat([torch.arange(3001, 3021), torch.arange(4981, 5001)]).int().to(DEV)
    rows = ends.numel()
    qp, qs, wb, q_fp4, w = pool.queries(rows, ends.long() - 1)
    out = torch.empty((rows, ctx), device=DEV)
    table = pool.table.expand(2, -1).contiguous()
    qsl = torch.tensor([0, 20, 40], dtype=torch.int32, device=DEV)
    opus_mxfp4_logits(qp, qs, wb, pool.cache, table, qsl, ends, ctx, out, rows)
    _check_dense(out, ends, _logits(q_fp4, pool.k_fp4, w))


def test_candidate_gather():
    ctx, rows, k_blocks = 40000, 4, 256
    pool = _Pool(ctx, 128, seed=11)
    ends = torch.tensor([ctx, ctx - 3, ctx - 1000, 1500], dtype=torch.int32, device=DEV)
    qp, qs, wb, q_fp4, w = pool.queries(rows, ends.long() - 1)
    ref = _logits(q_fp4, pool.k_fp4, w)
    cands = torch.full((rows, k_blocks), -1, dtype=torch.int32, device=DEV)
    for r in range(rows):
        nblk = -(-int(ends[r]) // OPUS_PAGE_ROWS)
        n = min(k_blocks - 7, nblk)
        pick = torch.randperm(nblk - 1, device=DEV)[: n - 1]
        pick = torch.cat([torch.tensor([nblk - 1], device=DEV), pick])
        cands[r, :n] = pick[torch.randperm(n, device=DEV)].int()
    gather, slot_ends = build_candidate_gather(
        cands,
        ends,
        pool.table.expand(rows, -1),
        pool.cache,
        H,
        D,
        OPUS_PAGE_ROWS,
        page_rows=OPUS_PAGE_ROWS,
    )
    width = k_blocks * OPUS_PAGE_ROWS
    compact = torch.full((rows, width), float("-inf"), device=DEV)
    opus_mxfp4_logits(
        qp,
        qs,
        wb,
        pool.cache,
        gather["pages"],
        _starts(rows),
        slot_ends,
        width,
        compact,
        1,
        gather=True,
    )
    positions = gather["positions"]
    for r in range(rows):
        se = int(slot_ends[r])
        c = torch.arange(se, device=DEV)
        pos = positions[r, c // OPUS_PAGE_ROWS] + c % OPUS_PAGE_ROWS
        assert int(pos.max()) < int(ends[r])
        torch.testing.assert_close(compact[r, :se], ref[r, pos], rtol=2e-3, atol=2e-3)
    idx = compact.topk(TOPK, -1).indices.int()
    idx[torch.isneginf(compact.gather(1, idx.long()))] = -1
    _remap_compact_topk(idx, positions, OPUS_PAGE_ROWS)
    for r in range(rows):
        allowed = torch.zeros(ctx, dtype=torch.bool, device=DEV)
        cb = cands[r][cands[r] >= 0].long()
        p = cb[:, None] * OPUS_PAGE_ROWS + torch.arange(OPUS_PAGE_ROWS, device=DEV)
        allowed[p.flatten().clamp_max(ctx - 1)] = True
        allowed[int(ends[r]) :] = False
        dense = ref[r].masked_fill(~allowed, float("-inf"))
        want = dense.topk(TOPK).indices
        want = want[~torch.isneginf(dense[want])]
        got = idx[r][idx[r] >= 0]
        assert got.max() < ends[r]
        hits = len(set(got.tolist()) & set(want.tolist()))
        assert hits >= 0.99 * len(want), (r, hits, len(want))
