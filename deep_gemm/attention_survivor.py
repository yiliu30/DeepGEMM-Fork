from __future__ import annotations

from typing import Optional, Tuple

import torch

from ._C import (
    fp8_paged_mqa_clustered_split128_page_survivor as _fp8_paged_mqa_clustered_split128_page_survivor,
    fp8_fp4_paged_mqa_logits as _fp8_fp4_paged_mqa_logits,
    fp8_paged_mqa_page_survivor as _fp8_paged_mqa_page_survivor,
    get_num_sms as _get_num_sms,
    get_paged_mqa_clustered_split128_metadata as _get_paged_mqa_clustered_split128_metadata,
    get_paged_mqa_logits_metadata as _get_paged_mqa_logits_metadata,
)


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _normalize_fp8_q(
    q: torch.Tensor | Tuple[torch.Tensor, Optional[torch.Tensor]],
) -> torch.Tensor:
    if isinstance(q, tuple):
        q_fp, q_sf = q
        if q_sf is not None:
            raise NotImplementedError(
                "fp8_paged_mqa_survivor currently supports FP8 Q only."
            )
        return q_fp
    return q


def _pad_chunk_topk(
    values: torch.Tensor,
    indices: torch.Tensor,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if values.size(-1) == topk:
        return values, indices

    pad_width = topk - values.size(-1)
    pad_scores = torch.full(
        (*values.shape[:-1], pad_width),
        float("-inf"),
        device=values.device,
        dtype=values.dtype,
    )
    pad_indices = torch.full(
        (*indices.shape[:-1], pad_width),
        -1,
        device=indices.device,
        dtype=indices.dtype,
    )
    return (
        torch.cat([values, pad_scores], dim=-1),
        torch.cat([indices, pad_indices], dim=-1),
    )


def _flatten_context_lens(context_lens: torch.Tensor) -> torch.Tensor:
    if context_lens.dim() != 2:
        raise ValueError(
            "Expected 2D context_lens for paged survivor helpers, "
            f"got {context_lens.dim()} dims."
        )
    return context_lens.reshape(-1)


def reference_page_survivors_from_logits(
    logits: torch.Tensor,
    context_lens: torch.Tensor,
    *,
    chunk_kv: int = 4096,
    page_kv: int = 64,
    survivors_per_page: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build an exact reference for the page-local survivor contract."""

    if logits.dim() != 2:
        raise ValueError(f"Expected logits with shape [rows, cols], got {tuple(logits.shape)}.")
    if page_kv <= 0 or chunk_kv <= 0 or chunk_kv % page_kv != 0:
        raise ValueError(
            f"Expected positive page/chunk sizes with chunk_kv % page_kv == 0, got "
            f"page_kv={page_kv}, chunk_kv={chunk_kv}."
        )
    if survivors_per_page <= 0:
        raise ValueError(
            f"survivors_per_page must be positive, got {survivors_per_page}."
        )

    row_lens = _flatten_context_lens(context_lens)
    if row_lens.numel() != logits.size(0):
        raise ValueError(
            "context_lens must flatten to one length per logits row: "
            f"expected {logits.size(0)}, got {row_lens.numel()}."
        )

    rows, max_context = logits.shape
    num_chunks = max(1, _ceil_div(max_context, chunk_kv))
    slots_per_chunk = (chunk_kv // page_kv) * survivors_per_page
    survivor_scores = torch.full(
        (rows, num_chunks, slots_per_chunk),
        float("-inf"),
        device=logits.device,
        dtype=logits.dtype,
    )
    survivor_indices = torch.full(
        (rows, num_chunks, slots_per_chunk),
        -1,
        device=logits.device,
        dtype=torch.int32,
    )

    flat_row_lens = row_lens.to(torch.int64)
    for chunk_idx, chunk_start in enumerate(range(0, max_context, chunk_kv)):
        chunk_end = min(chunk_start + chunk_kv, max_context)
        for page_idx, page_start in enumerate(range(chunk_start, chunk_end, page_kv)):
            page_end = min(page_start + page_kv, chunk_end)
            page_logits = logits[:, page_start:page_end]
            local_page_len = page_end - page_start
            valid_page_lens = (flat_row_lens - page_start).clamp(min=0, max=local_page_len)
            valid_mask = (
                torch.arange(local_page_len, device=logits.device).unsqueeze(0)
                < valid_page_lens.unsqueeze(1)
            )
            page_logits = page_logits.masked_fill(~valid_mask, float("-inf"))
            active_k = min(survivors_per_page, local_page_len)
            page_scores, page_indices = torch.topk(
                page_logits,
                k=active_k,
                dim=-1,
                largest=True,
                sorted=True,
            )
            page_indices = page_indices.to(torch.int32) + page_start
            invalid = page_scores == float("-inf")
            page_indices = page_indices.masked_fill(invalid, -1)
            page_scores, page_indices = _pad_chunk_topk(
                page_scores,
                page_indices,
                survivors_per_page,
            )
            slot_base = page_idx * survivors_per_page
            survivor_scores[:, chunk_idx, slot_base : slot_base + survivors_per_page] = page_scores
            survivor_indices[:, chunk_idx, slot_base : slot_base + survivors_per_page] = page_indices

    return survivor_scores, survivor_indices


def fp8_paged_mqa_survivor(
    q: torch.Tensor | Tuple[torch.Tensor, Optional[torch.Tensor]],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: Optional[torch.Tensor] = None,
    max_context_len: Optional[int] = None,
    topk: int = 512,
    chunk_kv: int = 4096,
    indices: Optional[torch.Tensor] = None,
    score_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prototype exact paged survivor path without full `[M, N]` logits.

    This stage-1 helper keeps the paged DeepGEMM contract, streams the KV
    prefix chunk by chunk through the existing paged logits kernel, emits exact
    chunk-local top-k survivors, and leaves the final exact merge to
    ``merge_chunk_survivors_exact``.
    """

    del schedule_meta  # Chunk-local metadata is recomputed for each sweep.

    q_fp = _normalize_fp8_q(q)
    if q_fp.dim() != 4:
        raise ValueError(f"Expected paged Q with 4 dims, got {q_fp.dim()}.")
    if q_fp.dtype != torch.float8_e4m3fn:
        raise NotImplementedError(
            "fp8_paged_mqa_survivor currently supports FP8 Q only."
        )
    if context_lens.dim() != 2:
        raise ValueError(
            "fp8_paged_mqa_survivor currently requires 2D context_lens."
        )
    batch_size, next_n = q_fp.shape[:2]
    if context_lens.shape != (batch_size, next_n):
        raise ValueError(
            "context_lens must match Q batch/next_n dimensions: "
            f"expected {(batch_size, next_n)}, got {tuple(context_lens.shape)}."
        )
    if block_table.dim() != 2 or block_table.size(0) != batch_size:
        raise ValueError(
            "block_table must have one row per Q batch entry: "
            f"expected first dim {batch_size}, got {tuple(block_table.shape)}."
        )
    if topk <= 0:
        raise ValueError(f"topk must be positive, got {topk}.")
    if score_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(
            "score_dtype must be torch.float32 or torch.bfloat16, "
            f"got {score_dtype}."
        )
    if indices is not None and (indices.dim() != 1 or indices.size(0) != batch_size):
        raise ValueError(
            "indices must be a 1D tensor with one entry per Q batch row: "
            f"expected {(batch_size,)}, got {tuple(indices.shape)}."
        )

    block_kv = kv_cache.size(1)
    if chunk_kv <= 0 or chunk_kv % block_kv != 0:
        raise ValueError(
            f"chunk_kv must be a positive multiple of block_kv={block_kv}, "
            f"got {chunk_kv}."
        )

    total_rows = batch_size * next_n
    max_context = (
        int(max_context_len)
        if max_context_len is not None
        else int(context_lens.max().item())
    )
    if max_context < int(context_lens.max().item()):
        raise ValueError(
            "max_context_len must cover the largest row context length: "
            f"got max_context_len={max_context}, "
            f"context max={int(context_lens.max().item())}."
        )
    num_chunks = max(1, _ceil_div(max_context, chunk_kv))

    survivor_scores = torch.full(
        (total_rows, num_chunks, topk),
        float("-inf"),
        device=q_fp.device,
        dtype=score_dtype,
    )
    survivor_indices = torch.full(
        (total_rows, num_chunks, topk),
        -1,
        device=q_fp.device,
        dtype=torch.int32,
    )

    for chunk_idx, chunk_start in enumerate(range(0, max_context, chunk_kv)):
        chunk_end = min(chunk_start + chunk_kv, max_context)
        chunk_len = chunk_end - chunk_start
        block_start = chunk_start // block_kv
        block_end = _ceil_div(chunk_end, block_kv)

        chunk_context_lens = (
            context_lens.clamp(min=chunk_start, max=chunk_end) - chunk_start
        ).contiguous()
        chunk_block_table = block_table[:, block_start:block_end].contiguous()
        chunk_schedule = _get_paged_mqa_logits_metadata(
            chunk_context_lens,
            block_kv,
            _get_num_sms(),
            indices=indices,
        )
        chunk_logits = _fp8_fp4_paged_mqa_logits(
            q=(q_fp, None),
            kv_cache=kv_cache,
            weights=weights,
            context_lens=chunk_context_lens,
            block_table=chunk_block_table,
            schedule_meta=chunk_schedule,
            max_context_len=chunk_len,
            clean_logits=False,
            logits_dtype=score_dtype,
            indices=indices,
        )
        valid_cols = torch.arange(
            chunk_len, device=chunk_logits.device
        ).unsqueeze(0) < chunk_context_lens.view(-1, 1)
        chunk_logits = chunk_logits.masked_fill(~valid_cols, float("-inf"))

        active_k = min(topk, chunk_logits.size(-1))
        chunk_scores, chunk_indices = torch.topk(
            chunk_logits,
            k=active_k,
            dim=-1,
            largest=True,
            sorted=True,
        )
        chunk_indices = chunk_indices.to(torch.int32) + chunk_start
        invalid = chunk_scores == float("-inf")
        chunk_indices = chunk_indices.masked_fill(invalid, -1)
        chunk_scores, chunk_indices = _pad_chunk_topk(
            chunk_scores,
            chunk_indices,
            topk,
        )
        survivor_scores[:, chunk_idx, :] = chunk_scores
        survivor_indices[:, chunk_idx, :] = chunk_indices

    return survivor_scores, survivor_indices


def fp8_paged_mqa_page_survivor(
    q: torch.Tensor | Tuple[torch.Tensor, Optional[torch.Tensor]],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: Optional[torch.Tensor] = None,
    max_context_len: Optional[int] = None,
    indices: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stage-1 fused page-local survivor path.

    This kernel emits exact top-2 survivors per 64-token page inside each
    4096-token chunk. Final top-k exactness is restored by the external merge.
    """

    q_fp = _normalize_fp8_q(q)
    if q_fp.dim() != 4:
        raise ValueError(f"Expected paged Q with 4 dims, got {q_fp.dim()}.")
    if q_fp.dtype != torch.float8_e4m3fn:
        raise NotImplementedError(
            "fp8_paged_mqa_page_survivor currently supports FP8 Q only."
        )
    if context_lens.dim() != 2:
        raise ValueError(
            "fp8_paged_mqa_page_survivor currently requires 2D context_lens."
        )
    batch_size, next_n = q_fp.shape[:2]
    if context_lens.shape != (batch_size, next_n):
        raise ValueError(
            "context_lens must match Q batch/next_n dimensions: "
            f"expected {(batch_size, next_n)}, got {tuple(context_lens.shape)}."
        )
    if block_table.dim() != 2 or block_table.size(0) != batch_size:
        raise ValueError(
            "block_table must have one row per Q batch entry: "
            f"expected first dim {batch_size}, got {tuple(block_table.shape)}."
        )
    if indices is not None and (indices.dim() != 1 or indices.size(0) != batch_size):
        raise ValueError(
            "indices must be a 1D tensor with one entry per Q batch row: "
            f"expected {(batch_size,)}, got {tuple(indices.shape)}."
        )
    if indices is not None:
        raise NotImplementedError(
            "fp8_paged_mqa_page_survivor stage-1 currently supports fixed-grid "
            "page mode only; varlen indices are not implemented yet."
        )

    block_kv = kv_cache.size(1)
    if block_kv != 64:
        raise ValueError(
            "fp8_paged_mqa_page_survivor currently requires page_kv=64, "
            f"got {block_kv}."
        )

    max_context = (
        int(max_context_len)
        if max_context_len is not None
        else int(context_lens.max().item())
    )
    if max_context < int(context_lens.max().item()):
        raise ValueError(
            "max_context_len must cover the largest row context length: "
            f"got max_context_len={max_context}, "
            f"context max={int(context_lens.max().item())}."
        )

    num_sms = _get_num_sms()
    can_use_clustered = (num_sms % 2 == 0)

    if can_use_clustered:
        clustered_rows = num_sms // 2 + 1
        if schedule_meta is None or schedule_meta.size(0) != clustered_rows:
            schedule_meta = _get_paged_mqa_clustered_split128_metadata(
                context_lens,
                block_kv,
                num_sms,
                indices=indices,
            )
        return _fp8_paged_mqa_clustered_split128_page_survivor(
            q=(q_fp, None),
            kv_cache=kv_cache,
            weights=weights,
            context_lens=context_lens,
            block_table=block_table,
            schedule_meta=schedule_meta,
            max_context_len=max_context,
            indices=indices,
        )

    if schedule_meta is None:
        schedule_meta = _get_paged_mqa_logits_metadata(
            context_lens,
            block_kv,
            num_sms,
            indices=indices,
        )

    return _fp8_paged_mqa_page_survivor(
        q=(q_fp, None),
        kv_cache=kv_cache,
        weights=weights,
        context_lens=context_lens,
        block_table=block_table,
        schedule_meta=schedule_meta,
        max_context_len=max_context,
        indices=indices,
    )


def fp8_paged_mqa_clustered_split128_page_survivor(
    q: torch.Tensor | Tuple[torch.Tensor, Optional[torch.Tensor]],
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: Optional[torch.Tensor] = None,
    max_context_len: Optional[int] = None,
    indices: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Experimental clustered split128 page-survivor path.

    This is a stage-2 scaffold: cluster-scoped schedule, `cluster_dim=2`, and
    rank-local page ownership. It is expected to preserve exact page survivors,
    not to be a performance win yet.
    """

    q_fp = _normalize_fp8_q(q)
    if q_fp.dim() != 4:
        raise ValueError(f"Expected paged Q with 4 dims, got {q_fp.dim()}.")
    if q_fp.dtype != torch.float8_e4m3fn:
        raise NotImplementedError(
            "fp8_paged_mqa_clustered_split128_page_survivor currently supports FP8 Q only."
        )
    if context_lens.dim() != 2:
        raise ValueError(
            "fp8_paged_mqa_clustered_split128_page_survivor currently requires 2D context_lens."
        )
    batch_size, next_n = q_fp.shape[:2]
    if context_lens.shape != (batch_size, next_n):
        raise ValueError(
            "context_lens must match Q batch/next_n dimensions: "
            f"expected {(batch_size, next_n)}, got {tuple(context_lens.shape)}."
        )
    if block_table.dim() != 2 or block_table.size(0) != batch_size:
        raise ValueError(
            "block_table must have one row per Q batch entry: "
            f"expected first dim {batch_size}, got {tuple(block_table.shape)}."
        )
    if indices is not None and (indices.dim() != 1 or indices.size(0) != batch_size):
        raise ValueError(
            "indices must be a 1D tensor with one entry per Q batch row: "
            f"expected {(batch_size,)}, got {tuple(indices.shape)}."
        )
    if indices is not None:
        raise NotImplementedError(
            "fp8_paged_mqa_clustered_split128_page_survivor currently supports fixed-grid page mode only."
        )

    block_kv = kv_cache.size(1)
    if block_kv != 64:
        raise ValueError(
            "fp8_paged_mqa_clustered_split128_page_survivor currently requires page_kv=64, "
            f"got {block_kv}."
        )

    max_context = (
        int(max_context_len)
        if max_context_len is not None
        else int(context_lens.max().item())
    )
    if max_context < int(context_lens.max().item()):
        raise ValueError(
            "max_context_len must cover the largest row context length: "
            f"got max_context_len={max_context}, "
            f"context max={int(context_lens.max().item())}."
        )

    if schedule_meta is None:
        schedule_meta = _get_paged_mqa_clustered_split128_metadata(
            context_lens,
            block_kv,
            _get_num_sms(),
            indices=indices,
        )

    return _fp8_paged_mqa_clustered_split128_page_survivor(
        q=(q_fp, None),
        kv_cache=kv_cache,
        weights=weights,
        context_lens=context_lens,
        block_table=block_table,
        schedule_meta=schedule_meta,
        max_context_len=max_context,
        indices=indices,
    )


def merge_chunk_survivors_exact(
    survivor_scores: torch.Tensor,
    survivor_indices: torch.Tensor,
    topk: Optional[int] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merge exact chunk-local survivors into exact final top-k."""

    if survivor_scores.dim() != 3 or survivor_indices.dim() != 3:
        raise ValueError("Expected survivor tensors with shape [rows, chunks, k].")
    if survivor_scores.shape != survivor_indices.shape:
        raise ValueError("Survivor score/index tensors must have matching shapes.")

    rows, _, chunk_topk = survivor_scores.shape
    final_k = chunk_topk if topk is None else topk
    if final_k <= 0:
        raise ValueError(f"topk must be positive, got {final_k}.")

    flat_scores = survivor_scores.reshape(rows, -1)
    flat_indices = survivor_indices.reshape(rows, -1)
    final_scores, flat_topk = torch.topk(
        flat_scores,
        k=min(final_k, flat_scores.size(-1)),
        dim=-1,
        largest=True,
        sorted=True,
    )
    final_indices = torch.gather(flat_indices, 1, flat_topk)
    invalid = final_scores == float("-inf")
    final_indices = final_indices.masked_fill(invalid, -1)
    return _pad_chunk_topk(final_scores, final_indices, final_k)
