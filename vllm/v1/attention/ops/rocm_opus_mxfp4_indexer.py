# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""gfx1250 scorer of the ROCm MXFP4 sparse indexer: AITER's OPUS MQA-logits
kernels reading the paged indexer K cache in place."""

import functools
import inspect
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from vllm.config import VllmConfig


OPUS_PAGE_ROWS = 8


@functools.cache
def _opus():
    from aiter.ops.opus import pa_mqa_logits_mxfp4

    return pa_mqa_logits_mxfp4


@functools.cache
def opus_mxfp4_indexer_supported() -> bool:
    """gfx1250 with an AITER whose OPUS MXFP4 MQA-logits launch reads the
    block-strided cache and whose candidate table holds page ids."""
    from vllm.platforms import current_platform

    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx1250

    if not on_gfx1250():
        return False
    try:
        from aiter.ops.triton.attention.pa_mqa_logits_mxfp4 import (
            build_candidate_gather,
        )

        launch = _opus().mqa_logits_mxfp4
    except Exception:  # noqa: BLE001
        return False
    return (
        "kv_block_bytes" in inspect.signature(launch).parameters
        and "page_rows" in inspect.signature(build_candidate_gather).parameters
    )


def opus_page_entries_error(page_entries: int) -> str | None:
    """Why OPUS cannot read P-entry indexer blocks, or None."""
    if page_entries < 64 or page_entries & (page_entries - 1):
        return (
            "the gfx1250 MXFP4 indexer needs power-of-two indexer blocks of at "
            f"least 64 entries (block_size / compress_ratio), not {page_entries}. "
            "Use --block-size 128 (or larger)."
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
        or getattr(hf_text, "index_n_heads", 0) != 32
        or getattr(hf_text, "index_head_dim", 0) != 128
        or any(opus_page_entries_error(block_size // r) for r in set(ratios))
    ):
        return False
    from vllm._aiter_ops import rocm_aiter_ops

    return rocm_aiter_ops.is_enabled() and opus_mxfp4_indexer_supported()


def opus_mxfp4_logits(
    q: torch.Tensor,
    q_scale: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    query_start_loc: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    out: torch.Tensor,
    max_qlen: int,
    gather: bool = False,
) -> None:
    """Logits of q's rows over [0, row_ends[r]) into out[r, :row_ends[r]].

    q [rows, H, 64] uint8, q_scale [rows, H, 4] uint8, weights [rows, H] bf16;
    sequence s holds rows query_start_loc[s] .. [s + 1] and reads its keys
    through block_table[s]: kernel block ids, or with `gather` the 8-row page
    ids of AITER's candidate table.
    """
    opus = _opus()
    rows, heads = q.shape[:2]
    if rows == 0:
        return
    cfg = opus.mqa_logits_mxfp4_config(
        q.device,
        heads=heads,
        page_size=OPUS_PAGE_ROWS,
        pages_per_block=1 if gather else kv_cache.shape[1] // OPUS_PAGE_ROWS,
        max_rows=rows,
        max_seqs=query_start_loc.numel() - 1,
        max_qlen=max_qlen,
        max_seq_len=max(width, 1),
    )
    if block_table.shape[1] < cfg.block_table_width:
        pad = cfg.block_table_width - block_table.shape[1]
        block_table = torch.nn.functional.pad(block_table, (0, pad))
    opus.mqa_logits_mxfp4(
        q,
        q_scale,
        kv_cache,
        None,
        weights,
        block_table,
        query_start_loc,
        row_ends,
        cfg=cfg,
        out=out,
    )
