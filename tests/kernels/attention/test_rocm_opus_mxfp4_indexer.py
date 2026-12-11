# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1250 MXFP4 sparse indexer (AITER OPUS) on a block-major paged cache:
dense logits against dequantized MXFP4, the candidate gather against the masked
dense top-k, and MXFP4 vs FP8 top-k overlap."""

import pytest
import torch

from vllm.v1.attention.ops.rocm_opus_mxfp4_indexer import (
    OPUS_PAGE_ROWS,
    opus_candidate_pool,
    opus_dense_logits,
    opus_gather_logits,
    opus_mxfp4_indexer_supported,
    opus_planes,
    opus_remap_topk,
    seq_starts,
)

pytestmark = pytest.mark.skipif(
    not opus_mxfp4_indexer_supported(),
    reason="needs gfx1250 and AITER's OPUS MXFP4 MQA logits with kv_block_bytes",
)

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


def _rope(x: torch.Tensor, pos: torch.Tensor, cs: torch.Tensor) -> torch.Tensor:
    """GPT-J (interleaved) RoPE on the last ROPE dims, fp32."""
    x = x.float().clone()
    shape = (pos.shape[0],) + (1,) * (x.dim() - 2) + (ROPE // 2,)
    cos = cs[pos, : ROPE // 2].view(shape)
    sin = cs[pos, ROPE // 2 :].view(shape)
    r = x[..., D - ROPE :]
    even, odd = r[..., 0::2].clone(), r[..., 1::2].clone()
    r[..., 0::2] = even * cos - odd * sin
    r[..., 1::2] = odd * cos + even * sin
    return x


def _dequant(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """[..., 64] e2m1 (low nibble first) and [..., 4] e8m0 -> [..., 128] fp32."""
    lut = torch.tensor(_E2M1, device=packed.device)
    lut = torch.cat([lut, -lut])
    lo, hi = packed & 0xF, packed >> 4
    vals = torch.stack([lut[lo.long()], lut[hi.long()]], -1).flatten(-2)
    scale = torch.exp2(scales.float() - 127.0)
    return (vals.view(*vals.shape[:-1], 4, 32) * scale[..., None]).flatten(-2)


def _fp8_rows(x: torch.Tensor) -> torch.Tensor:
    """The FP8 indexer's quantization of the last dim (one power-of-two
    scale a row), dequantized."""
    amax = x.abs().amax(-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / 448.0)))
    q = (x / scale).clamp(-448, 448).to(torch.float8_e4m3fn).float()
    return q * scale


def _logits(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """sum_h relu(q[r, h] . k[c]) * w[r, h]: q [rows, H, D], k [ctx, D]."""
    return (torch.einsum("rhd,cd->rhc", q, k).relu() * w[..., None]).sum(1)


class _Pool:
    """A block-major pool: each block's index page, then foreign bytes."""

    def __init__(self, ctx: int, page_entries: int, seed: int):
        torch.manual_seed(seed)
        self.P = page_entries
        page = page_entries * 68
        self.B = -(-(page + 1536) // 512) * 512
        self.nb_seq = -(-ctx // page_entries)
        nb = self.nb_seq + 5
        self.raw = torch.randint(0, 256, (nb * self.B,), dtype=torch.uint8, device=DEV)
        self.cache = torch.as_strided(self.raw, (nb, page_entries, 68), (self.B, 68, 1))
        self.table = torch.randperm(nb, device=DEV)[: self.nb_seq].int()[None, :]
        self.ctx = ctx
        self.cs = _cos_sin(max(ctx, 4096) + 64)
        k_pre = torch.randn(ctx, D, device=DEV).bfloat16()
        norm_w = torch.ones(D, device=DEV).bfloat16()
        pos = torch.arange(ctx, device=DEV)
        slots = (
            self.table[0].long()[pos // page_entries] * page_entries
            + pos % page_entries
        )
        write, _ = _aiter_ops()
        write(k_pre, pos, self.cs, norm_w, 1e-6, self.cache, slots, 1)
        blk = self.raw.view(nb, self.B)[self.table[0].long()]
        vals = blk[:, : page_entries * 64].reshape(-1, 64)[:ctx]
        scl = blk[:, page_entries * 64 : page_entries * 68].reshape(-1, 4)[:ctx]
        self.k_fp4 = _dequant(vals, scl)
        k = k_pre.float()
        k = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-6)
        self.k_exact = _rope(k.bfloat16().float(), pos, self.cs).bfloat16().float()

    def queries(self, rows: int, positions: torch.Tensor):
        q = torch.randn(rows, H, D, device=DEV).bfloat16()
        w = torch.randn(rows, H, device=DEV) * 0.1
        _, quant = _aiter_ops()
        qp, qs, wb = quant(q, positions, self.cs, w, 1.0, weights_dtype=torch.bfloat16)
        exact = _rope(q, positions, self.cs).bfloat16().float()
        return qp, qs, wb, _dequant(qp, qs), exact, wb.float()


def _overlap(a: torch.Tensor, b: torch.Tensor) -> float:
    hits = sum(len(set(x.tolist()) & set(y.tolist())) for x, y in zip(a, b))
    return hits / a.numel()


@pytest.mark.parametrize("page_entries", [64, 128])
@pytest.mark.parametrize("next_n", [1, 4])
def test_dense_decode(page_entries: int, next_n: int):
    ctx, seqs = 6000, 3
    pool = _Pool(ctx, page_entries, seed=page_entries + next_n)
    planes = opus_planes(pool.cache)
    assert planes.block_bytes == pool.B and planes.block_pages == page_entries // 8
    rows = seqs * next_n
    ends = torch.tensor(
        [ctx - 400 * s - (next_n - 1 - j) for s in range(seqs) for j in range(next_n)],
        dtype=torch.int32,
        device=DEV,
    )
    qp, qs, wb, q_fp4, _, w = pool.queries(rows, ends.long() - 1)
    width = ctx + 100
    out = torch.full((rows, width), float("nan"), device=DEV)
    table = pool.table.expand(seqs, -1).contiguous()
    opus_dense_logits(
        qp,
        qs,
        wb,
        planes,
        table,
        seq_starts(DEV, seqs, next_n),
        ends,
        width,
        out,
        max_qlen=next_n,
    )
    ref = _logits(q_fp4, pool.k_fp4, w)
    for r in range(rows):
        e = int(ends[r])
        torch.testing.assert_close(out[r, :e], ref[r, :e], rtol=2e-3, atol=2e-3)


def test_dense_prefill_two_requests():
    ctx = 5000
    pool = _Pool(ctx, 128, seed=7)
    planes = opus_planes(pool.cache)
    ends = torch.cat([torch.arange(3001, 3021), torch.arange(4981, 5001)]).int().to(DEV)
    rows = ends.numel()
    qp, qs, wb, q_fp4, _, w = pool.queries(rows, ends.long() - 1)
    out = torch.empty((rows, ctx), device=DEV)
    qsl = torch.tensor([0, 20, 40], dtype=torch.int32, device=DEV)
    opus_dense_logits(
        qp,
        qs,
        wb,
        planes,
        pool.table.expand(2, -1).contiguous(),
        qsl,
        ends,
        ctx,
        out,
        max_qlen=rows,
    )
    ref = _logits(q_fp4, pool.k_fp4, w)
    for r in range(rows):
        e = int(ends[r])
        torch.testing.assert_close(out[r, :e], ref[r, :e], rtol=2e-3, atol=2e-3)


def test_candidate_gather():
    ctx, rows, k_blocks = 40000, 4, 256
    pool = _Pool(ctx, 128, seed=11)
    planes = opus_planes(pool.cache)
    ends = torch.tensor([ctx, ctx - 3, ctx - 1000, 1500], dtype=torch.int32, device=DEV)
    qp, qs, wb, q_fp4, _, w = pool.queries(rows, ends.long() - 1)
    ref = _logits(q_fp4, pool.k_fp4, w)
    cands = torch.full((rows, k_blocks), -1, dtype=torch.int32, device=DEV)
    for r in range(rows):
        nblk = -(-int(ends[r]) // OPUS_PAGE_ROWS)
        n = min(k_blocks - 7, nblk)
        pick = torch.randperm(nblk - 1, device=DEV)[: n - 1]
        pick = torch.cat([torch.tensor([nblk - 1], device=DEV), pick])
        cands[r, :n] = pick[torch.randperm(n, device=DEV)].int()
    pool_tabs = opus_candidate_pool(
        cands, pool.table.expand(rows, -1), ends, planes, OPUS_PAGE_ROWS
    )
    compact = torch.empty((rows, k_blocks * OPUS_PAGE_ROWS), device=DEV)
    opus_gather_logits(qp, qs, wb, planes, pool_tabs, compact)
    for r in range(rows):
        se = int(pool_tabs.slot_ends[r])
        c = torch.arange(se, device=DEV)
        start = pool_tabs.positions[r, c // OPUS_PAGE_ROWS]
        pos = start + c % OPUS_PAGE_ROWS
        live = (start >= 0) & (pos < ends[r])
        assert torch.isneginf(compact[r, :se][~live]).all()
        torch.testing.assert_close(
            compact[r, :se][live], ref[r, pos[live]], rtol=2e-3, atol=2e-3
        )
    masked = torch.full_like(compact, float("-inf"))
    for r in range(rows):
        se = int(pool_tabs.slot_ends[r])
        masked[r, :se] = compact[r, :se]
    idx = masked.topk(TOPK, -1).indices.int()
    vals = masked.gather(1, idx.long())
    idx[torch.isneginf(vals)] = -1
    opus_remap_topk(idx, pool_tabs)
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


def test_topk_overlap_fp4_vs_fp8():
    """On random data, how well each indexer cache keeps the exact top-k.
    Printed for the record; asserted only loosely."""
    ctx, rows = 16384, 16
    pool = _Pool(ctx, 128, seed=3)
    planes = opus_planes(pool.cache)
    ends = torch.full((rows,), ctx, dtype=torch.int32, device=DEV)
    qp, qs, wb, _, q_exact, w = pool.queries(rows, ends.long() - 1)
    out = torch.empty((rows, ctx), device=DEV)
    opus_dense_logits(
        qp,
        qs,
        wb,
        planes,
        pool.table.expand(rows, -1).contiguous(),
        seq_starts(DEV, rows, 1),
        ends,
        ctx,
        out,
        max_qlen=1,
    )
    exact = _logits(q_exact, pool.k_exact, w)
    fp8 = _logits(_fp8_rows(q_exact), _fp8_rows(pool.k_exact), w)
    top = {
        n: x.topk(TOPK, -1).indices
        for n, x in (("exact", exact), ("fp8", fp8), ("fp4", out))
    }
    fp4_exact = _overlap(top["fp4"], top["exact"])
    fp8_exact = _overlap(top["fp8"], top["exact"])
    fp4_fp8 = _overlap(top["fp4"], top["fp8"])
    print(
        f"\ntop-{TOPK} overlap over {ctx} keys: fp4/exact {fp4_exact:.3f}  "
        f"fp8/exact {fp8_exact:.3f}  fp4/fp8 {fp4_fp8:.3f}"
    )
    assert fp8_exact > 0.8 and fp4_exact > 0.5 and fp4_fp8 > 0.5
