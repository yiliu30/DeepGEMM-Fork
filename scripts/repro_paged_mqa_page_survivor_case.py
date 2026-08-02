from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

import deep_gemm
from deep_gemm.testing import get_arch_major

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.bench_paged_mqa_page_survivor import Case, _synthetic_case, _trace_cases


def _build_cases(*, topk: int, trace_path: Path | None, trace_limit: int) -> dict[str, Case]:
    cases = [
        _synthetic_case(
            name="synthetic_4x8_8k",
            batch_size=4,
            next_n=8,
            avg_kv=8192,
            topk=topk,
            seed=0,
        ),
        _synthetic_case(
            name="synthetic_1x8192_8k",
            batch_size=1,
            next_n=8192,
            avg_kv=8192,
            topk=topk,
            seed=1,
        ),
    ]
    if trace_path is not None:
        cases.extend(_trace_cases(trace_path, limit=trace_limit, topk=topk))
    return {case.name: case for case in cases}


def _run_dense(case: Case) -> None:
    deep_gemm.fp8_fp4_paged_mqa_logits(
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
    )


def _run_survivor(case: Case) -> None:
    deep_gemm.fp8_paged_mqa_page_survivor(
        q=case.q_fp8,
        kv_cache=case.kv_fp8,
        weights=case.weights,
        context_lens=case.context_lens,
        block_table=case.block_table,
        schedule_meta=case.schedule_meta,
        max_context_len=case.max_context_len,
        indices=case.indices,
    )


def _run_survivor_merge(case: Case) -> None:
    deep_gemm.merge_chunk_survivors_exact(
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
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, help="Case name, e.g. synthetic_1x8192_8k")
    parser.add_argument(
        "--mode",
        choices=("dense", "survivor", "survivor_merge"),
        default="survivor",
        help="Which path to execute.",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=1)
    parser.add_argument("--topk", type=int, default=128)
    parser.add_argument("--trace-path", type=Path, default=None)
    parser.add_argument("--trace-limit", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")
    if get_arch_major() != 10:
        raise SystemExit("This repro requires SM100.")

    torch.manual_seed(0)
    cases = _build_cases(topk=args.topk, trace_path=args.trace_path, trace_limit=args.trace_limit)
    if args.case not in cases:
        available = ", ".join(sorted(cases))
        raise SystemExit(f"Unknown case {args.case!r}. Available cases: {available}")
    case = cases[args.case]

    if args.mode == "dense":
        fn = lambda: _run_dense(case)
    elif args.mode == "survivor":
        fn = lambda: _run_survivor(case)
    else:
        fn = lambda: _run_survivor_merge(case)

    print(
        f"repro case={case.name} mode={args.mode} warmup={args.warmup} iters={args.iters} "
        f"rows={case.context_lens.numel()} max_context_len={case.max_context_len} topk={case.topk}"
    )
    for _ in range(args.warmup):
        fn()
    torch.cuda.synchronize()
    for _ in range(args.iters):
        fn()
    torch.cuda.synchronize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
