from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

import deep_gemm
from deep_gemm.testing import get_arch_major


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _bench(fn, *, iters: int, warmup: int) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1e3 / iters


def _kv_cache_cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
    num_blocks, block_size, num_heads, head_dim = x.shape
    assert num_heads == 1
    x_amax = x.abs().float().amax(dim=3, keepdim=True).clamp(1e-4)
    sf = x_amax / 448.0
    x_scaled = (x * (1.0 / sf)).to(torch.float8_e4m3fn)

    x_fp8 = torch.empty(
        (num_blocks, block_size * (head_dim + 4)),
        device=x.device,
        dtype=torch.uint8,
    )
    x_fp8[:, :block_size * head_dim] = x_scaled.view(
        num_blocks, block_size * head_dim
    ).view(torch.uint8)
    x_fp8[:, block_size * head_dim :] = sf.view(num_blocks, block_size).view(torch.uint8)
    return x_fp8.view(num_blocks, block_size, num_heads, head_dim + 4)


def _masked_dense_logits(
    q_fp8: torch.Tensor,
    kv_fp8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    schedule_meta: torch.Tensor,
    max_context_len: int,
    indices: Optional[torch.Tensor],
) -> torch.Tensor:
    logits = deep_gemm.fp8_fp4_paged_mqa_logits(
        q=(q_fp8, None),
        kv_cache=kv_fp8,
        weights=weights,
        context_lens=context_lens,
        block_table=block_table,
        schedule_meta=schedule_meta,
        max_context_len=max_context_len,
        clean_logits=False,
        logits_dtype=torch.float32,
        indices=indices,
    )
    valid = (
        torch.arange(max_context_len, device=logits.device).unsqueeze(0)
        < context_lens.view(-1, 1)
    )
    return logits.masked_fill(~valid, float("-inf"))


def _recall_and_mass(
    approx_indices: torch.Tensor,
    ref_indices: torch.Tensor,
    ref_scores: torch.Tensor,
) -> tuple[float, float]:
    matched = 0
    total = 0
    matched_mass = 0.0
    total_mass = 0.0
    for row in range(ref_indices.size(0)):
        valid = ref_indices[row] >= 0
        if not valid.any().item():
            continue
        row_ref_indices = ref_indices[row, valid].tolist()
        row_ref_scores = ref_scores[row, valid]
        shift = float(row_ref_scores.max().item())
        row_mass = torch.exp(row_ref_scores - shift)
        ref_set = set(row_ref_indices)
        approx_set = set(approx_indices[row, approx_indices[row] >= 0].tolist())
        matched_set = ref_set & approx_set
        matched += len(matched_set)
        total += len(ref_set)
        total_mass += float(row_mass.sum().item())
        for idx, mass in zip(row_ref_indices, row_mass.tolist()):
            if idx in matched_set:
                matched_mass += mass
    return matched / total if total else 1.0, matched_mass / total_mass if total_mass else 1.0


@dataclass
class Case:
    name: str
    q_fp8: torch.Tensor
    kv_fp8: torch.Tensor
    weights: torch.Tensor
    context_lens: torch.Tensor
    block_table: torch.Tensor
    schedule_meta: torch.Tensor
    max_context_len: int
    topk: int
    indices: Optional[torch.Tensor] = None


def _synthetic_case(
    *,
    name: str,
    batch_size: int,
    next_n: int,
    avg_kv: int,
    topk: int,
    seed: int,
    num_heads: int = 8,
    head_dim: int = 64,
    block_kv: int = 64,
) -> Case:
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)

    q = torch.randn(
        (batch_size, next_n, num_heads, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen,
    )
    weights = torch.randn(
        (batch_size * next_n, num_heads),
        device="cuda",
        dtype=torch.float32,
        generator=gen,
    )
    base_context_lens = torch.randint(
        int(0.8 * avg_kv),
        int(1.2 * avg_kv),
        (batch_size,),
        device="cuda",
        dtype=torch.int32,
        generator=gen,
    )
    context_lens = (
        (base_context_lens.unsqueeze(1) + 1)
        * torch.rand(batch_size, next_n, device="cuda", generator=gen)
    ).int()
    context_lens[:, -1] = base_context_lens

    num_blocks_per_query = torch.div(
        base_context_lens + block_kv - 1, block_kv, rounding_mode="floor"
    )
    max_context_len = int(num_blocks_per_query.max().item() * block_kv)
    num_total_blocks = int(num_blocks_per_query.sum().item())
    kv_cache = torch.randn(
        (num_total_blocks, block_kv, 1, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen,
    )
    block_table = torch.zeros(
        (batch_size, int(num_blocks_per_query.max().item())),
        device="cuda",
        dtype=torch.int32,
    )
    perm = torch.randperm(num_total_blocks, device="cuda", dtype=torch.int32, generator=gen)
    offset = 0
    for row, num_blocks in enumerate(num_blocks_per_query.tolist()):
        block_table[row, :num_blocks] = perm[offset : offset + num_blocks]
        offset += num_blocks

    q_fp8 = q.to(torch.float8_e4m3fn)
    kv_fp8 = _kv_cache_cast_to_fp8(kv_cache)
    schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens,
        block_kv,
        deep_gemm.get_num_sms(),
    )
    return Case(
        name=name,
        q_fp8=q_fp8,
        kv_fp8=kv_fp8,
        weights=weights,
        context_lens=context_lens,
        block_table=block_table,
        schedule_meta=schedule_meta,
        max_context_len=max_context_len,
        topk=topk,
    )


def _trace_cases(trace_path: Path, *, limit: int, topk: int) -> list[Case]:
    payload = torch.load(trace_path, map_location="cpu", weights_only=False)
    out: list[Case] = []
    seed = 1234
    for idx, chunk in enumerate(payload["chunk_records"]):
        if int(chunk["num_reqs"]) != 1:
            continue
        row_starts = chunk["cu_seqlen_ks"]
        if row_starts.numel() == 0 or int(row_starts.max().item()) != 0:
            continue

        num_rows = int(chunk["token_end"]) - int(chunk["token_start"])
        total_seq_lens = int(chunk["total_seq_lens"])
        block_kv = int(chunk["storage_block_size"])
        if block_kv != 64:
            continue

        block_table = chunk["block_table"][:1, : _ceil_div(total_seq_lens, block_kv)].to(torch.int32)
        used_pages = torch.unique(block_table).tolist()
        remap = {int(page): new_idx for new_idx, page in enumerate(used_pages)}
        compact_block_table = block_table.clone()
        for old_page, new_page in remap.items():
            compact_block_table[block_table == old_page] = new_page

        gen = torch.Generator(device="cuda")
        gen.manual_seed(seed + idx)
        q = torch.randn(
            (1, num_rows, 8, 64),
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        weights = torch.randn(
            (num_rows, 8),
            device="cuda",
            dtype=torch.float32,
            generator=gen,
        )
        kv_cache = torch.randn(
            (len(used_pages), block_kv, 1, 64),
            device="cuda",
            dtype=torch.bfloat16,
            generator=gen,
        )
        context_lens = chunk["cu_seqlen_ke"].view(1, -1).to(device="cuda", dtype=torch.int32)
        q_fp8 = q.to(torch.float8_e4m3fn)
        kv_fp8 = _kv_cache_cast_to_fp8(kv_cache)
        schedule_meta = deep_gemm.get_paged_mqa_logits_metadata(
            context_lens,
            block_kv,
            deep_gemm.get_num_sms(),
        )
        out.append(
            Case(
                name=f"trace_single_req_{num_rows}x{total_seq_lens}",
                q_fp8=q_fp8,
                kv_fp8=kv_fp8,
                weights=weights,
                context_lens=context_lens,
                block_table=compact_block_table.to(device="cuda"),
                schedule_meta=schedule_meta,
                max_context_len=_ceil_div(total_seq_lens, block_kv) * block_kv,
                topk=topk,
            )
        )
        if limit > 0 and len(out) >= limit:
            break
    return out


def _run_case(case: Case, *, iters: int, warmup: int) -> None:
    baseline_logits = _masked_dense_logits(
        case.q_fp8,
        case.kv_fp8,
        case.weights,
        case.context_lens,
        case.block_table,
        case.schedule_meta,
        case.max_context_len,
        case.indices,
    )
    ref_scores, ref_indices = torch.topk(
        baseline_logits,
        k=case.topk,
        dim=-1,
        largest=True,
        sorted=True,
    )
    ref_indices = ref_indices.to(torch.int32)
    ref_indices = ref_indices.masked_fill(ref_scores == float("-inf"), -1)

    fused_scores, fused_indices = deep_gemm.fp8_paged_mqa_page_survivor(
        q=case.q_fp8,
        kv_cache=case.kv_fp8,
        weights=case.weights,
        context_lens=case.context_lens,
        block_table=case.block_table,
        schedule_meta=case.schedule_meta,
        max_context_len=case.max_context_len,
        indices=case.indices,
    )
    merged_scores, merged_indices = deep_gemm.merge_chunk_survivors_exact(
        fused_scores,
        fused_indices,
        topk=case.topk,
    )
    del merged_scores

    recall, mass_recall = _recall_and_mass(merged_indices, ref_indices, ref_scores)

    dense_kernel_ms = _bench(
        lambda: deep_gemm.fp8_fp4_paged_mqa_logits(
            q=(case.q_fp8, None),
            kv_cache=case.kv_fp8,
            weights=case.weights,
            context_lens=case.context_lens,
            block_table=case.block_table,
            schedule_meta=case.schedule_meta,
            max_context_len=case.max_context_len,
            clean_logits=False,
            logits_dtype=torch.float32,
            indices=case.indices,
        ),
        iters=iters,
        warmup=warmup,
    )
    survivor_kernel_ms = _bench(
        lambda: deep_gemm.fp8_paged_mqa_page_survivor(
            q=case.q_fp8,
            kv_cache=case.kv_fp8,
            weights=case.weights,
            context_lens=case.context_lens,
            block_table=case.block_table,
            schedule_meta=case.schedule_meta,
            max_context_len=case.max_context_len,
            indices=case.indices,
        ),
        iters=iters,
        warmup=warmup,
    )
    dense_e2e_ms = _bench(
        lambda: torch.topk(
            _masked_dense_logits(
                case.q_fp8,
                case.kv_fp8,
                case.weights,
                case.context_lens,
                case.block_table,
                case.schedule_meta,
                case.max_context_len,
                case.indices,
            ),
            k=case.topk,
            dim=-1,
            largest=True,
            sorted=True,
        ),
        iters=iters,
        warmup=warmup,
    )
    survivor_e2e_ms = _bench(
        lambda: deep_gemm.merge_chunk_survivors_exact(
            *deep_gemm.fp8_paged_mqa_page_survivor(
                q=case.q_fp8,
                kv_cache=case.kv_fp8,
                weights=case.weights,
                context_lens=case.context_lens,
                block_table=case.block_table,
                schedule_meta=case.schedule_meta,
                max_context_len=case.max_context_len,
                indices=case.indices,
            ),
            topk=case.topk,
        ),
        iters=iters,
        warmup=warmup,
    )

    print(
        f"{case.name:24} "
        f"dense_kernel={dense_kernel_ms:7.3f} ms "
        f"survivor_kernel={survivor_kernel_ms:7.3f} ms "
        f"dense_e2e={dense_e2e_ms:7.3f} ms "
        f"survivor_e2e={survivor_e2e_ms:7.3f} ms "
        f"recall@{case.topk}={recall:6.4f} "
        f"mass={mass_recall:6.4f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--topk", type=int, default=128)
    parser.add_argument("--trace-path", type=Path, default=None)
    parser.add_argument("--trace-limit", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")
    if get_arch_major() != 10:
        raise SystemExit("This benchmark requires SM100.")

    torch.manual_seed(0)
    cases = [
        _synthetic_case(
            name="synthetic_4x8_8k",
            batch_size=4,
            next_n=8,
            avg_kv=8192,
            topk=args.topk,
            seed=0,
        ),
        _synthetic_case(
            name="synthetic_1x8192_8k",
            batch_size=1,
            next_n=8192,
            avg_kv=8192,
            topk=args.topk,
            seed=1,
        ),
    ]
    if args.trace_path is not None:
        cases.extend(_trace_cases(args.trace_path, limit=args.trace_limit, topk=args.topk))

    print("Paged MQA page survivor benchmark")
    for case in cases:
        _run_case(case, iters=args.iters, warmup=args.warmup)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
