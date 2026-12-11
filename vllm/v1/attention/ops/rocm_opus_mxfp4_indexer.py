# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1250 scorer of the ROCm MXFP4 sparse indexer: AITER's OPUS MQA-logits
kernels reading vLLM's paged indexer K cache in place.

Each kernel block holds P = block_size // compress_ratio keys, P x 64 B e2m1
values then P x 4 B e8m0 scales; OPUS reads it as P / 8 8-row pages in each
plane, blocks `kv_block_bytes` apart. Candidate consumers score one 8-row page
per candidate block and map the compact top-k back to positions.
"""

import functools
import inspect
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import tl, triton

if TYPE_CHECKING:
    from vllm.config import VllmConfig


OPUS_PAGE_ROWS = 8
OPUS_MIN_PAGE_ENTRIES = 64
_KEY_BYTES = 64
_SCALE_BYTES = 4
_ROW_BYTES = _KEY_BYTES + _SCALE_BYTES
_PLANE_ALIGN = 512
_HEADS = 32


@functools.cache
def _opus():
    from aiter.ops.opus import pa_mqa_logits_mxfp4

    return pa_mqa_logits_mxfp4


@functools.cache
def opus_mxfp4_indexer_supported() -> bool:
    """gfx1250 with an AITER whose OPUS MXFP4 MQA-logits launch reads
    block-strided planes (the `kv_block_bytes` argument)."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1250

    if not on_gfx1250():
        return False
    try:
        launch = _opus().mqa_logits_mxfp4
    except Exception:  # noqa: BLE001
        return False
    return "kv_block_bytes" in inspect.signature(launch).parameters


def opus_page_entries_error(page_entries: int) -> str | None:
    """Why a P-entry indexer page cannot be read by OPUS, or None."""
    bp = page_entries // OPUS_PAGE_ROWS
    if (
        page_entries < OPUS_MIN_PAGE_ENTRIES
        or page_entries % OPUS_PAGE_ROWS
        or bp & (bp - 1)
    ):
        return (
            f"the gfx1250 MXFP4 indexer reads a kernel block as a power-of-two run "
            f"of {OPUS_PAGE_ROWS}-entry pages of at least {OPUS_MIN_PAGE_ENTRIES} "
            f"entries; this cache has {page_entries}-entry blocks (block_size / "
            "compress_ratio). Use --block-size 128 (or larger)."
        )
    return None


def opus_mxfp4_indexer_default(vllm_config: "VllmConfig") -> bool:
    """Whether DeepSeek-V4.1 runs the MXFP4 indexer (and candidate-only
    scoring) on OPUS by default; the platform and model config hooks share it."""
    model_config = vllm_config.model_config
    hf_config = getattr(model_config, "hf_config", None)
    if getattr(hf_config, "model_type", None) != "deepseek_v41":
        return False
    attention_config = vllm_config.attention_config
    parallel_config = vllm_config.parallel_config
    if (
        attention_config.indexer_kv_dtype not in ("auto", "mxfp4")
        or parallel_config.decode_context_parallel_size > 1
        or parallel_config.prefill_context_parallel_size > 1
    ):
        return False
    block_size = vllm_config.cache_config.block_size
    hf_text = model_config.hf_text_config
    ratios = [r for r in getattr(hf_text, "compress_ratios", []) if r > 0]
    if (
        not block_size
        or not ratios
        or getattr(hf_text, "index_n_heads", 0) != _HEADS
        or getattr(hf_text, "index_head_dim", 0) != 2 * _KEY_BYTES
        or any(opus_page_entries_error(block_size // r) for r in set(ratios))
    ):
        return False
    from vllm._aiter_ops import rocm_aiter_ops

    return rocm_aiter_ops.is_enabled() and opus_mxfp4_indexer_supported()


@dataclass(frozen=True, slots=True)
class OpusPlanes:
    """The indexer cache as OPUS's two block-strided planes."""

    kv: torch.Tensor
    """[pages, 8, 64] uint8 view: block 0's key plane, numel over every page."""
    ks: torch.Tensor
    """[pages, 8, 4] uint8 view: block 0's scale plane."""
    block_bytes: int
    block_pages: int
    page_entries: int


_PLANES: dict[tuple, OpusPlanes] = {}


def opus_planes(kv_cache: torch.Tensor) -> OpusPlanes:
    """OPUS's views of the [blocks, P, 68] uint8 indexer cache, cached per
    cache tensor."""
    key = (kv_cache.data_ptr(), tuple(kv_cache.shape), tuple(kv_cache.stride()))
    planes = _PLANES.get(key)
    if planes is not None:
        return planes
    num_blocks, entries, width = kv_cache.shape
    if kv_cache.dtype != torch.uint8 or width != _ROW_BYTES:
        raise ValueError(
            f"expected a uint8 [blocks, entries, {_ROW_BYTES}] MXFP4 indexer cache, "
            f"got {kv_cache.dtype} {tuple(kv_cache.shape)}"
        )
    if (why := opus_page_entries_error(entries)) is not None:
        raise ValueError(why)
    block_bytes = kv_cache.stride(0)
    if kv_cache.stride(1) != width or kv_cache.stride(2) != 1:
        raise ValueError(
            f"the indexer cache must be contiguous within a block, got strides "
            f"{kv_cache.stride()}"
        )
    if block_bytes % _PLANE_ALIGN or kv_cache.data_ptr() % _PLANE_ALIGN:
        raise ValueError(
            f"OPUS reads key planes {_PLANE_ALIGN} B aligned: the indexer cache's "
            f"block stride ({block_bytes} B) and base address must be multiples of "
            f"{_PLANE_ALIGN}"
        )
    block_pages = entries // OPUS_PAGE_ROWS
    pages = num_blocks * block_pages
    base = kv_cache.storage_offset()
    page = OPUS_PAGE_ROWS * _KEY_BYTES
    kv = torch.as_strided(
        kv_cache, (pages, OPUS_PAGE_ROWS, _KEY_BYTES), (page, _KEY_BYTES, 1), base
    )
    ks = torch.as_strided(
        kv_cache,
        (pages, OPUS_PAGE_ROWS, _SCALE_BYTES),
        (OPUS_PAGE_ROWS * _SCALE_BYTES, _SCALE_BYTES, 1),
        base + entries * _KEY_BYTES,
    )
    planes = OpusPlanes(kv, ks, block_bytes, block_pages, entries)
    _PLANES[key] = planes
    return planes


@functools.cache
def seq_starts(device: torch.device, n: int, step: int) -> torch.Tensor:
    """[n + 1] int32 0, step, 2 * step, ...; eager callers only."""
    return torch.arange(0, (n + 1) * step, step, dtype=torch.int32, device=device)


def as_i32(t: torch.Tensor) -> torch.Tensor:
    return t.to(torch.int32).contiguous()


def opus_dense_logits(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    planes: OpusPlanes,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    out: torch.Tensor,
    max_qlen: int,
) -> None:
    """Logits of q's rows over their windows [0, row_ends[r]) of the dense
    context into out[r, :row_ends[r]] (the rest is not written).

    q [rows, H, 64] uint8, q_scale [rows, H, 4] uint8, weights [rows, H] bf16;
    sequence s holds rows query_start_loc[s] .. [s + 1] and reads its keys
    through block_table[s] (physical block ids, unit column stride).
    """
    opus = _opus()
    rows = q.shape[0]
    if rows == 0:
        return
    seqs = query_start_loc.numel() - 1
    cfg = opus.mqa_logits_mxfp4_config(
        q.device,
        heads=q.shape[1],
        page_size=OPUS_PAGE_ROWS,
        pages_per_block=planes.block_pages,
        max_rows=rows,
        max_seqs=seqs,
        max_qlen=max_qlen,
        max_seq_len=max(width, 1),
    )
    if block_table.shape[1] < cfg.block_table_width:
        pad = cfg.block_table_width - block_table.shape[1]
        block_table = torch.nn.functional.pad(block_table, (0, pad))
    opus.mqa_logits_mxfp4(
        q.contiguous(),
        q_scale.reshape(rows, q.shape[1], _SCALE_BYTES),
        planes.kv,
        planes.ks,
        weights,
        block_table,
        query_start_loc,
        row_ends,
        cfg=cfg,
        out=out,
        kv_block_bytes=planes.block_bytes,
        block_pages=planes.block_pages,
    )


@triton.jit
def _candidate_pages_kernel(
    cand_ptr,
    cand_stride,
    bt_ptr,
    bt_stride,
    ends_ptr,
    pages_ptr,
    pos_ptr,
    out_stride,
    slot_ends_ptr,
    K,
    PAGE_ENTRIES: tl.constexpr,
    BLOCK_PAGES: tl.constexpr,
    CAND_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    """Per row: the OPUS page id and first position of each candidate block,
    and the slots worth scoring (through the last live candidate)."""
    row = tl.program_id(0).to(tl.int64)
    end = tl.load(ends_ptr + row)
    last = tl.full((), -1, tl.int32)
    for t in range(0, tl.cdiv(K, TILE)):
        j = t * TILE + tl.arange(0, TILE)
        live = j < K
        cb = tl.load(cand_ptr + row * cand_stride + j, mask=live, other=-1)
        pos = cb * CAND_BLOCK
        ok = live & (cb >= 0) & (pos < end)
        logical = tl.where(ok, pos // PAGE_ENTRIES, 0)
        blk = tl.load(bt_ptr + row * bt_stride + logical, mask=ok, other=0)
        page = blk * BLOCK_PAGES + (pos % PAGE_ENTRIES) // CAND_BLOCK
        tl.store(pages_ptr + row * out_stride + j, tl.where(ok, page, 0), mask=live)
        tl.store(pos_ptr + row * out_stride + j, tl.where(ok, pos, -1), mask=live)
        last = tl.maximum(last, tl.max(tl.where(ok, j, -1), 0))
    tl.store(slot_ends_ptr + row, (last + 1) * CAND_BLOCK)


@triton.jit
def _mask_compact_kernel(
    logits_ptr,
    logits_stride,
    pos_ptr,
    pos_stride,
    ends_ptr,
    slot_ends_ptr,
    CAND_BLOCK: tl.constexpr,
    TILE: tl.constexpr,
):
    """-inf the compact columns no live position stands behind: padding
    candidates and the newest block's keys past the row's window."""
    row = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1) * TILE + tl.arange(0, TILE)
    live = c < tl.load(slot_ends_ptr + row)
    start = tl.load(pos_ptr + row * pos_stride + c // CAND_BLOCK, mask=live, other=0)
    dead = live & ((start < 0) | (start + c % CAND_BLOCK >= tl.load(ends_ptr + row)))
    tl.store(logits_ptr + row * logits_stride + c, float("-inf"), mask=dead)


@triton.jit
def _remap_kernel(
    idx_ptr,
    idx_stride,
    pos_ptr,
    pos_stride,
    ends_ptr,
    K: tl.constexpr,
    PADDED_K: tl.constexpr,
    CAND_BLOCK: tl.constexpr,
):
    """Compact slots to context positions in place; -1 for dead slots."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, PADDED_K)
    live = cols < K
    slot = tl.load(idx_ptr + row * idx_stride + cols, mask=live, other=-1)
    hit = slot >= 0
    start = tl.load(
        pos_ptr + row * pos_stride + tl.where(hit, slot, 0) // CAND_BLOCK,
        mask=live & hit,
        other=-1,
    )
    pos = start + tl.where(hit, slot, 0) % CAND_BLOCK
    ok = hit & (start >= 0) & (pos < tl.load(ends_ptr + row))
    tl.store(idx_ptr + row * idx_stride + cols, tl.where(ok, pos, -1), mask=live)


@dataclass(slots=True)
class OpusCandidatePool:
    """A step's candidate pool as OPUS page tables, built by the first
    consumer layer and reused by the rest."""

    pages: torch.Tensor
    """[rows, K] int32 logical 8-row page ids (0 for padding)."""
    positions: torch.Tensor
    """[rows, K] int32 first context position of each candidate (-1: none)."""
    slot_ends: torch.Tensor
    """[rows] int32 compact columns to score."""
    row_ends: torch.Tensor
    """[rows] int32 exclusive compressed key bound of each row."""


def opus_candidate_pool(
    candidates: torch.Tensor,
    block_table: torch.Tensor,
    row_ends: torch.Tensor,
    planes: OpusPlanes,
    candidate_block_size: int,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> OpusCandidatePool:
    """Resolve each row's candidate blocks to OPUS pages. `block_table` is
    [rows, cols] (a row per query row) or [1, cols] shared by every row."""
    if candidate_block_size != OPUS_PAGE_ROWS:
        raise ValueError(
            f"OPUS gathers {OPUS_PAGE_ROWS}-entry pages; candidate blocks are "
            f"{candidate_block_size}"
        )
    rows, k = candidates.shape
    if out is None:
        pages = torch.empty((rows, k), dtype=torch.int32, device=candidates.device)
        positions = torch.empty_like(pages)
        slot_ends = torch.empty(rows, dtype=torch.int32, device=candidates.device)
    else:
        pages, positions, slot_ends = out
    if rows:
        _candidate_pages_kernel[(rows,)](
            candidates,
            candidates.stride(0),
            block_table,
            block_table.stride(0) if block_table.shape[0] > 1 else 0,
            row_ends,
            pages,
            positions,
            pages.stride(0),
            slot_ends,
            k,
            PAGE_ENTRIES=planes.page_entries,
            BLOCK_PAGES=planes.block_pages,
            CAND_BLOCK=candidate_block_size,
            TILE=512,
            num_warps=4,
        )
    return OpusCandidatePool(pages, positions, slot_ends, row_ends)


def opus_gather_logits(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    planes: OpusPlanes,
    pool: OpusCandidatePool,
    out: torch.Tensor,
    row_starts: torch.Tensor | None = None,
) -> None:
    """Compact logits of q's rows over their candidate pages: column c is
    position pool.positions[r, c // 8] + c % 8; dead columns are -inf.
    `row_starts` is [rows + 1] int32 0, 1, 2, ... (a persistent buffer under
    graph capture); None takes a cached one."""
    opus = _opus()
    rows = q.shape[0]
    if rows == 0:
        return
    width = pool.pages.shape[1] * OPUS_PAGE_ROWS
    cfg = opus.mqa_logits_mxfp4_config(
        q.device,
        heads=q.shape[1],
        page_size=OPUS_PAGE_ROWS,
        pages_per_block=1,
        max_rows=rows,
        max_seqs=rows,
        max_qlen=1,
        max_seq_len=width,
    )
    opus.mqa_logits_mxfp4(
        q.contiguous(),
        q_scale.reshape(rows, q.shape[1], _SCALE_BYTES),
        planes.kv,
        planes.ks,
        weights,
        pool.pages,
        seq_starts(q.device, rows, 1) if row_starts is None else row_starts,
        pool.slot_ends,
        cfg=cfg,
        out=out,
        kv_block_bytes=planes.block_bytes,
        block_pages=planes.block_pages,
    )
    tile = 1024
    _mask_compact_kernel[(rows, triton.cdiv(width, tile))](
        out,
        out.stride(0),
        pool.positions,
        pool.positions.stride(0),
        pool.row_ends,
        pool.slot_ends,
        CAND_BLOCK=OPUS_PAGE_ROWS,
        TILE=tile,
        num_warps=4,
    )


def opus_remap_topk(indices: torch.Tensor, pool: OpusCandidatePool) -> None:
    """Compact top-k slots to context positions, in place."""
    rows, k = indices.shape
    if rows == 0:
        return
    _remap_kernel[(rows,)](
        indices,
        indices.stride(0),
        pool.positions,
        pool.positions.stride(0),
        pool.row_ends,
        K=k,
        PADDED_K=triton.next_power_of_2(k),
        CAND_BLOCK=OPUS_PAGE_ROWS,
        num_warps=4,
    )
