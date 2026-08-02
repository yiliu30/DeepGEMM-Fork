from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import deep_gemm
from scripts.bench_paged_mqa_page_survivor import Case, _synthetic_case, _trace_cases


SPLIT_KV = 128
PAGE_KV = 64
CLUSTER_DIM = 2


@dataclass(frozen=True)
class ClusterScheduleSummary:
    schedule_meta: torch.Tensor
    cluster_work_units: list[int]
    total_work_units: int
    max_work_units: int
    min_work_units: int


def _request_infos(context_lens: torch.Tensor) -> list[tuple[int, int]]:
    if context_lens.dim() != 2:
        raise ValueError(f"Expected 2D context_lens, got {tuple(context_lens.shape)}.")
    batch_size, next_n = context_lens.shape
    out: list[tuple[int, int]] = []
    for request_id in range(batch_size):
        q_token_start = request_id * next_n
        context_len = int(context_lens[request_id, next_n - 1].item())
        out.append((q_token_start, context_len))
    return out


def _clustered_split128_schedule(context_lens: torch.Tensor, num_sms: int) -> ClusterScheduleSummary:
    if num_sms % CLUSTER_DIM != 0:
        raise ValueError(f"Expected even num_sms for 2x1 cluster launch, got {num_sms}.")
    num_clusters = num_sms // CLUSTER_DIM
    request_infos = _request_infos(context_lens)
    next_n = context_lens.shape[1]

    request_work: list[int] = []
    for _, context_len in request_infos:
        num_kv_splits = (context_len + SPLIT_KV - 1) // SPLIT_KV
        request_work.append(num_kv_splits * next_n)

    prefix_work: list[int] = []
    running = 0
    for work in request_work:
        running += work
        prefix_work.append(running)
    total_work_units = prefix_work[-1] if prefix_work else 0

    schedule_meta = torch.empty((num_clusters + 1, 2), dtype=torch.int32)
    cluster_work_units: list[int] = []
    q = total_work_units // num_clusters if num_clusters > 0 else 0
    rem = total_work_units % num_clusters if num_clusters > 0 else 0

    for cluster_idx in range(num_clusters + 1):
        w = cluster_idx * q + min(cluster_idx, rem)
        lo = 0
        hi = len(request_infos)
        while lo < hi:
            mid = (lo + hi) // 2
            if prefix_work[mid] <= w:
                lo = mid + 1
            else:
                hi = mid
        request_idx = lo
        if request_idx < len(request_infos):
            work_before = prefix_work[request_idx - 1] if request_idx > 0 else 0
            w_in_request = w - work_before
            q_token_start, _ = request_infos[request_idx]
            kv_split_idx = w_in_request // next_n
            schedule_meta[cluster_idx, 0] = q_token_start
            schedule_meta[cluster_idx, 1] = kv_split_idx
        else:
            schedule_meta[cluster_idx, 0] = context_lens.numel()
            schedule_meta[cluster_idx, 1] = 0

        if cluster_idx < num_clusters:
            next_w = (cluster_idx + 1) * q + min(cluster_idx + 1, rem)
            cluster_work_units.append(next_w - w)

    return ClusterScheduleSummary(
        schedule_meta=schedule_meta,
        cluster_work_units=cluster_work_units,
        total_work_units=total_work_units,
        max_work_units=max(cluster_work_units) if cluster_work_units else 0,
        min_work_units=min(cluster_work_units) if cluster_work_units else 0,
    )


def _format_schedule(case: Case, summary: ClusterScheduleSummary, num_sms: int) -> str:
    lines: list[str] = []
    num_clusters = num_sms // CLUSTER_DIM
    lines.append(
        f"case={case.name} rows={case.context_lens.numel()} next_n={case.context_lens.shape[1]} "
        f"max_context_len={case.max_context_len} num_sms={num_sms} num_clusters={num_clusters}"
    )
    lines.append(
        f"  split_kv={SPLIT_KV} page_kv={PAGE_KV} cluster_dim={CLUSTER_DIM} "
        f"pages_per_split={SPLIT_KV // PAGE_KV} local_pages_per_cta=1"
    )
    lines.append(
        f"  total_work_units={summary.total_work_units} "
        f"min_cluster_work={summary.min_work_units} max_cluster_work={summary.max_work_units}"
    )
    starts = summary.schedule_meta.tolist()
    for cluster_idx, work_units in enumerate(summary.cluster_work_units):
        q_token_idx, kv_split_idx = starts[cluster_idx]
        end_q_token_idx, end_kv_split_idx = starts[cluster_idx + 1]
        lines.append(
            f"  cluster={cluster_idx:3d} "
            f"start=(q={q_token_idx},split={kv_split_idx}) "
            f"end=(q={end_q_token_idx},split={end_kv_split_idx}) "
            f"work_units={work_units} "
            f"cta_pages=(rank0:page0,rank1:page1)"
        )
    return "\n".join(lines)


def _check_device_metadata(case: Case, summary: ClusterScheduleSummary, num_sms: int) -> str:
    device_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
        case.context_lens,
        PAGE_KV,
        num_sms,
        indices=case.indices,
    )
    matches = torch.equal(device_schedule.cpu(), summary.schedule_meta.cpu())
    return f"  device_metadata_match={int(matches)} device_shape={tuple(device_schedule.shape)}"


def _build_cases(*, topk: int, trace_path: Path | None, trace_limit: int) -> list[Case]:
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
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topk", type=int, default=128)
    parser.add_argument("--trace-path", type=Path, default=None)
    parser.add_argument("--trace-limit", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required.")

    num_sms = deep_gemm.get_num_sms()
    if num_sms % CLUSTER_DIM != 0:
        raise SystemExit(f"Expected even num_sms for cluster_dim={CLUSTER_DIM}, got {num_sms}.")

    torch.manual_seed(0)
    for idx, case in enumerate(_build_cases(topk=args.topk, trace_path=args.trace_path, trace_limit=args.trace_limit)):
        if idx:
            print()
        summary = _clustered_split128_schedule(case.context_lens, num_sms)
        print(_format_schedule(case, summary, num_sms))
        print(_check_device_metadata(case, summary, num_sms))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
