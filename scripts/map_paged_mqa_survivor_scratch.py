from __future__ import annotations

from dataclasses import dataclass


PAGE_KV = 64
SPLIT_KV = 256
SURVIVORS_PER_PAGE = 2
NUM_MATH_WARPS = 8
NUM_PAGES_PER_SPLIT = SPLIT_KV // PAGE_KV
HALF_PAGE_KV = PAGE_KV // 2
SCORE_BYTES = 4
INDEX_BYTES = 4
DEFAULT_ROW_TILE = 8


@dataclass(frozen=True)
class SupportCase:
    num_heads: int

    @property
    def block_q(self) -> int:
        return 128 // self.num_heads


def summarize_try38(case: SupportCase, score_base: int, bucket_size: int = 0x400) -> str:
    block_q = case.block_q
    score_region_bytes = block_q * NUM_MATH_WARPS * SURVIVORS_PER_PAGE * SCORE_BYTES
    index_base = score_base + score_region_bytes
    index_region_bytes = block_q * NUM_MATH_WARPS * SURVIVORS_PER_PAGE * INDEX_BYTES
    score_end = score_base + score_region_bytes - 1
    index_end = index_base + index_region_bytes - 1

    lines: list[str] = []
    lines.append(
        f"num_heads={case.num_heads} block_q={block_q} "
        f"score_region=[0x{score_base:05x},0x{score_end:05x}] "
        f"index_region=[0x{index_base:05x},0x{index_end:05x}]"
    )

    row_bytes = NUM_MATH_WARPS * SURVIVORS_PER_PAGE * SCORE_BYTES
    for row_idx in range(block_q):
        row_score_base = score_base + row_idx * row_bytes
        row_index_base = index_base + row_idx * row_bytes
        lines.append(
            f"  row={row_idx:2d} "
            f"scores=[0x{row_score_base:05x},0x{row_score_base + row_bytes - 1:05x}] "
            f"indices=[0x{row_index_base:05x},0x{row_index_base + row_bytes - 1:05x}]"
        )

    buckets: dict[int, int] = {}
    for start, size in ((score_base, score_region_bytes), (index_base, index_region_bytes)):
        end = start + size
        cursor = start
        while cursor < end:
            bucket = (cursor // bucket_size) * bucket_size
            bucket_end = bucket + bucket_size
            chunk = min(end, bucket_end) - cursor
            buckets[bucket] = buckets.get(bucket, 0) + chunk
            cursor += chunk

    lines.append(f"  bucket_size=0x{bucket_size:x}")
    for bucket in sorted(buckets):
        lines.append(
            f"  bucket=[0x{bucket:05x},0x{bucket + bucket_size - 1:05x}] bytes={buckets[bucket]}"
        )
    return "\n".join(lines)


def summarize_page_score_only_full_stage(
    case: SupportCase, score_base: int, bucket_size: int = 0x400
) -> str:
    block_q = case.block_q
    score_region_bytes = block_q * NUM_PAGES_PER_SPLIT * HALF_PAGE_KV * SCORE_BYTES
    score_end = score_base + score_region_bytes - 1

    lines: list[str] = []
    lines.append(
        f"num_heads={case.num_heads} block_q={block_q} "
        f"full_stage_score_region=[0x{score_base:05x},0x{score_end:05x}]"
    )

    page_row_bytes = HALF_PAGE_KV * SCORE_BYTES
    for page_idx in range(NUM_PAGES_PER_SPLIT):
        page_base = score_base + page_idx * block_q * page_row_bytes
        lines.append(
            f"  page={page_idx:2d} region=[0x{page_base:05x},0x{page_base + block_q * page_row_bytes - 1:05x}]"
        )
        for row_idx in range(block_q):
            row_base = page_base + row_idx * page_row_bytes
            lines.append(
                f"    row={row_idx:2d} scores=[0x{row_base:05x},0x{row_base + page_row_bytes - 1:05x}]"
            )

    buckets: dict[int, int] = {}
    end = score_base + score_region_bytes
    cursor = score_base
    while cursor < end:
        bucket = (cursor // bucket_size) * bucket_size
        bucket_end = bucket + bucket_size
        chunk = min(end, bucket_end) - cursor
        buckets[bucket] = buckets.get(bucket, 0) + chunk
        cursor += chunk

    lines.append(f"  bucket_size=0x{bucket_size:x}")
    for bucket in sorted(buckets):
        lines.append(
            f"  bucket=[0x{bucket:05x},0x{bucket + bucket_size - 1:05x}] bytes={buckets[bucket]}"
        )
    return "\n".join(lines)


def summarize_page_serial_score_tile(
    case: SupportCase,
    score_base: int,
    requested_row_tile: int = DEFAULT_ROW_TILE,
    bucket_size: int = 0x400,
) -> str:
    block_q = case.block_q
    row_tile = min(requested_row_tile, block_q)
    score_region_bytes = row_tile * NUM_PAGES_PER_SPLIT * HALF_PAGE_KV * SCORE_BYTES
    score_end = score_base + score_region_bytes - 1

    lines: list[str] = []
    lines.append(
        f"num_heads={case.num_heads} block_q={block_q} row_tile={row_tile} "
        f"page_serial_score_region=[0x{score_base:05x},0x{score_end:05x}]"
    )

    page_tile_bytes = row_tile * HALF_PAGE_KV * SCORE_BYTES
    row_bytes = HALF_PAGE_KV * SCORE_BYTES
    for page_idx in range(NUM_PAGES_PER_SPLIT):
        page_base = score_base + page_idx * page_tile_bytes
        lines.append(
            f"  page={page_idx:2d} tile_region=[0x{page_base:05x},0x{page_base + page_tile_bytes - 1:05x}]"
        )
        for local_row_idx in range(row_tile):
            row_base = page_base + local_row_idx * row_bytes
            lines.append(
                f"    tile_row={local_row_idx:2d} scores=[0x{row_base:05x},0x{row_base + row_bytes - 1:05x}]"
            )

    buckets: dict[int, int] = {}
    end = score_base + score_region_bytes
    cursor = score_base
    while cursor < end:
        bucket = (cursor // bucket_size) * bucket_size
        bucket_end = bucket + bucket_size
        chunk = min(end, bucket_end) - cursor
        buckets[bucket] = buckets.get(bucket, 0) + chunk
        cursor += chunk

    lines.append(f"  bucket_size=0x{bucket_size:x}")
    for bucket in sorted(buckets):
        lines.append(
            f"  bucket=[0x{bucket:05x},0x{bucket + bucket_size - 1:05x}] bytes={buckets[bucket]}"
        )
    return "\n".join(lines)


def summarize_page_owned_online_top2(case: SupportCase) -> str:
    block_q = case.block_q
    lines: list[str] = []
    lines.append(
        f"num_heads={case.num_heads} block_q={block_q} "
        "page_owned_online_top2_scratch_bytes=0"
    )
    lines.append("  reducer_smem=none")
    lines.append("  reducer_barriers_per_split_page=0")
    lines.append("  page_owner_warps=1")
    lines.append("  page_owner_lanes=32")
    lines.append("  tokens_per_lane=2")
    lines.append("  note=requires producer/consumer retile; current try-38 layout does not expose this ownership")
    return "\n".join(lines)


def main() -> int:
    # The current SASS runs place try-38 survivor scratch at 0x1be00 for the h=8 path.
    score_base = 0x1BE00
    for idx, num_heads in enumerate((8, 16, 32, 64)):
        if idx:
            print()
        case = SupportCase(num_heads=num_heads)
        print("[try38]")
        print(summarize_try38(case, score_base))
        print("[full_stage_score_only]")
        print(summarize_page_score_only_full_stage(case, score_base))
        print("[page_serial_score_tile]")
        print(summarize_page_serial_score_tile(case, score_base))
        print("[page_owned_online_top2]")
        print(summarize_page_owned_online_top2(case))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
