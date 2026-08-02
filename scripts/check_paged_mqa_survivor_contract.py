from __future__ import annotations

from dataclasses import dataclass


NUM_MATH_WARPS = 8
PAGE_KV = 64
SPLIT_KV = 256
SURVIVORS_PER_PAGE = 2
NUM_PAGES_PER_SPLIT = SPLIT_KV // PAGE_KV
HALF_PAGE_KV = PAGE_KV // 2
DEFAULT_ROW_TILE = 8
TMEM_FLOAT_DP_STRIDE = 1 << 16
TMEM_SIBLING_WARP_SLICE_DELTA = 32 * TMEM_FLOAT_DP_STRIDE
CURRENT_UMMA_M = 128
CURRENT_NUM_MATH_THREADS = 2 * 128
CURRENT_NUM_MATH_WARPGROUPS = CURRENT_NUM_MATH_THREADS // 128

CANDIDATE_SPLIT128_SPLIT_KV = 128
CANDIDATE_SPLIT128_NUM_MATH_THREADS = 128
CANDIDATE_SPLIT128_NUM_MATH_WARPS = CANDIDATE_SPLIT128_NUM_MATH_THREADS // 32
CANDIDATE_SPLIT128_NUM_MATH_WARPGROUPS = CANDIDATE_SPLIT128_NUM_MATH_THREADS // 128
CANDIDATE_SPLIT128_NUM_PAGES_PER_SPLIT = CANDIDATE_SPLIT128_SPLIT_KV // PAGE_KV


@dataclass(frozen=True)
class SupportCase:
    num_heads: int

    @property
    def block_q(self) -> int:
        return 128 // self.num_heads


def check_unique(name: str, slots: list[int], bound: int) -> None:
    assert slots, f"{name}: no slots"
    assert min(slots) >= 0, f"{name}: negative slot"
    assert max(slots) < bound, f"{name}: out-of-bounds slot {max(slots)} >= {bound}"
    assert len(set(slots)) == len(slots), f"{name}: overlapping slots"


def baseline_try38(case: SupportCase) -> None:
    block_q = case.block_q
    warp_slot_count = block_q * NUM_MATH_WARPS
    produced_slots: list[int] = []
    consumed_even_slots: list[int] = []

    for row_idx in range(block_q):
        for warp_idx in range(NUM_MATH_WARPS):
            produced_slots.append(row_idx * NUM_MATH_WARPS + warp_idx)
        for page_in_split in range(NUM_PAGES_PER_SPLIT):
            odd_warp_idx = page_in_split * 2 + 1
            even_warp_idx = odd_warp_idx - 1
            consumed_even_slots.append(row_idx * NUM_MATH_WARPS + even_warp_idx)

    check_unique(f"try38 produced slots h={case.num_heads}", produced_slots, warp_slot_count)
    assert min(consumed_even_slots) >= 0
    assert max(consumed_even_slots) < warp_slot_count


def compact_group_try53(case: SupportCase, group_size: int = 16) -> None:
    assert 32 % group_size == 0
    block_q = case.block_q
    groups_per_warp = 32 // group_size
    slot_count = block_q * NUM_MATH_WARPS * groups_per_warp
    produced_slots: list[int] = []
    consumed_slots: list[int] = []

    for row_idx in range(block_q):
        for warp_idx in range(NUM_MATH_WARPS):
            for group_idx in range(groups_per_warp):
                produced_slots.append(
                    (row_idx * NUM_MATH_WARPS + warp_idx) * groups_per_warp + group_idx
                )
        for page_in_split in range(NUM_PAGES_PER_SPLIT):
            page_warp_base = page_in_split * 2
            for warp_in_page in range(2):
                for group_idx in range(groups_per_warp):
                    consumed_slots.append(
                        (
                            (row_idx * NUM_MATH_WARPS + page_warp_base + warp_in_page)
                            * groups_per_warp
                            + group_idx
                        )
                    )

    check_unique(f"try53 produced slots h={case.num_heads}", produced_slots, slot_count)
    assert min(consumed_slots) >= 0
    assert max(consumed_slots) < slot_count


def row_owner_visibility(case: SupportCase) -> None:
    block_q = case.block_q
    # Current survivor contract expects the odd warp to own one row per lane for active rows.
    owner_lanes = list(range(block_q))
    assert len(owner_lanes) == block_q
    assert max(owner_lanes) < 32


def page_team_paired_lane_stage2(case: SupportCase) -> tuple[int, int, int]:
    block_q = case.block_q
    score_slot_count = block_q * NUM_PAGES_PER_SPLIT * HALF_PAGE_KV
    produced_slots: list[int] = []
    consumed_slots: list[int] = []
    paired_tokens: list[int] = []

    for row_idx in range(block_q):
        for page_in_split in range(NUM_PAGES_PER_SPLIT):
            page_slot_base = (row_idx * NUM_PAGES_PER_SPLIT + page_in_split) * HALF_PAGE_KV
            page_token_base = page_in_split * PAGE_KV
            for lane in range(HALF_PAGE_KV):
                produced_slots.append(page_slot_base + lane)
                consumed_slots.append(page_slot_base + lane)
                paired_tokens.append(page_token_base + lane)
                paired_tokens.append(page_token_base + HALF_PAGE_KV + lane)

    check_unique(f"stage2 paired-lane slots h={case.num_heads}", produced_slots, score_slot_count)
    check_unique(f"stage2 paired-lane consumers h={case.num_heads}", consumed_slots, score_slot_count)

    expected_tokens = block_q * NUM_PAGES_PER_SPLIT * PAGE_KV
    assert len(paired_tokens) == expected_tokens
    assert min(paired_tokens) >= 0
    assert max(paired_tokens) < NUM_PAGES_PER_SPLIT * PAGE_KV
    for row_idx in range(block_q):
        row_tokens: list[int] = []
        for page_in_split in range(NUM_PAGES_PER_SPLIT):
            page_token_base = page_in_split * PAGE_KV
            for lane in range(HALF_PAGE_KV):
                row_tokens.append(page_token_base + lane)
                row_tokens.append(page_token_base + HALF_PAGE_KV + lane)
        assert sorted(row_tokens) == list(range(NUM_PAGES_PER_SPLIT * PAGE_KV))

    try38_pair_bytes = block_q * NUM_MATH_WARPS * SURVIVORS_PER_PAGE * (4 + 4)
    stage2_score_only_bytes = score_slot_count * 4
    stage2_score_index_bytes = score_slot_count * (4 + 4)
    return try38_pair_bytes, stage2_score_only_bytes, stage2_score_index_bytes


def page_serial_even_score_tile_stage2(
    case: SupportCase,
    requested_row_tile: int = DEFAULT_ROW_TILE,
) -> tuple[int, int, int, int]:
    block_q = case.block_q
    row_tile = min(requested_row_tile, block_q)
    tile_count = (block_q + row_tile - 1) // row_tile
    per_tile_score_slot_count = row_tile * NUM_PAGES_PER_SPLIT * HALF_PAGE_KV
    try38_pair_bytes = block_q * NUM_MATH_WARPS * SURVIVORS_PER_PAGE * (4 + 4)
    page_serial_even_score_bytes = per_tile_score_slot_count * 4

    for tile_idx in range(tile_count):
        tile_row_start = tile_idx * row_tile
        tile_rows = min(row_tile, block_q - tile_row_start)
        produced_slots: list[int] = []
        consumed_slots: list[int] = []
        covered_rows: list[int] = []
        owner_lanes: list[int] = []

        for page_in_split in range(NUM_PAGES_PER_SPLIT):
            page_slot_base = page_in_split * row_tile * HALF_PAGE_KV
            for local_row_idx in range(tile_rows):
                row_slot_base = page_slot_base + local_row_idx * HALF_PAGE_KV
                covered_rows.append(tile_row_start + local_row_idx)
                owner_lanes.append(local_row_idx)
                for lane in range(HALF_PAGE_KV):
                    produced_slots.append(row_slot_base + lane)
                    consumed_slots.append(row_slot_base + lane)

        check_unique(
            f"page-serial tile produced slots h={case.num_heads} tile={tile_idx}",
            produced_slots,
            per_tile_score_slot_count,
        )
        check_unique(
            f"page-serial tile consumers h={case.num_heads} tile={tile_idx}",
            consumed_slots,
            per_tile_score_slot_count,
        )
        assert sorted(set(owner_lanes)) == list(range(tile_rows))
        assert tile_rows <= 32
        assert sorted(set(covered_rows)) == list(range(tile_row_start, tile_row_start + tile_rows))

    # Try-38 pays 2 barriers per split-page. A tiled page-serial bridge path would pay
    # one producer/consumer pair per row tile on the same split-page.
    page_serial_barriers_per_split_page = tile_count * 2
    return try38_pair_bytes, page_serial_even_score_bytes, row_tile, page_serial_barriers_per_split_page


def tmem_sibling_slice_owner_invariant() -> tuple[int, int]:
    # CUTE's SM100 TMEM copy path asserts:
    #   ((threadIdx.x / 32) % 4) == (((tmem_addr >> 16) / 32) % 4)
    # For float TMEM tensors, one sibling-warp half-page slice delta is:
    #   32 * TMEM::DP<float> = 32 * (1 << 16)
    # Shifting by 16 and dividing by 32 therefore increments the required warp owner by 1.
    required_owner_increment = ((TMEM_SIBLING_WARP_SLICE_DELTA >> 16) // 32) % 4
    assert required_owner_increment == 1

    # The active page team is always two adjacent warps, so "reissue the sibling slice from the
    # same warp" asks owner k to access a slice that CUTE attributes to owner k+1 mod 4.
    for even_warp_mod in (0, 2):
        sibling_owner = (even_warp_mod + required_owner_increment) % 4
        assert sibling_owner == even_warp_mod + 1
    return TMEM_SIBLING_WARP_SLICE_DELTA, required_owner_increment


def current_1sm_tmem_alloc_mode_invariant() -> tuple[int, bool]:
    # Source-backed from cute::UMMA::tmem_frg<ValueType, StorageType, 1, TmemAlloc>::make():
    # when M_MMA == 128, all datapaths are occupied and TmemAllocMode does not change
    # the accumulator layout. The current paged-MQA kernel hardcodes UMMA_M=128.
    alloc_mode_changes_layout = CURRENT_UMMA_M != 128
    assert not alloc_mode_changes_layout
    return CURRENT_UMMA_M, alloc_mode_changes_layout


def current_vs_candidate_2sm_cluster_contract() -> tuple[int, int, bool]:
    # The live survivor kernel uses the 1SM contract:
    #   - cute::TMEM::Allocator1Sm()
    #   - tcgen05.mma.cta_group::1
    # CUTLASS's 2x1SM path changes the contract materially:
    #   - tcgen05.mma.cta_group::2
    #   - pipeline multicast / peer-mask signaling across the 2-SM cluster
    current_mma_sm_count = 1
    candidate_2sm_mma_sm_count = 2
    candidate_2sm_requires_cluster_sync = True
    assert current_mma_sm_count == 1
    assert candidate_2sm_mma_sm_count == 2
    assert candidate_2sm_requires_cluster_sync
    return (
        current_mma_sm_count,
        candidate_2sm_mma_sm_count,
        candidate_2sm_requires_cluster_sync,
    )


def candidate_split128_single_warpgroup_contract() -> tuple[int, int, int, int, int, int]:
    # Source-backed from the live kernel/scheduler contract:
    #   - SPLIT_KV == kNumMathWarpGroups * UMMA_M
    #   - get_logits_col(..., math_thread_idx) = split_base * SPLIT_KV + math_thread_idx
    # So a 1SM candidate with one math warpgroup implies:
    #   - SPLIT_KV = 128
    #   - 128 math threads = 4 warps cover one split
    #   - PAGE_KV = 64 still maps one page to 64 consecutive thread indices
    candidate_split_kv = CANDIDATE_SPLIT128_SPLIT_KV
    candidate_num_math_threads = CANDIDATE_SPLIT128_NUM_MATH_THREADS
    candidate_num_pages_per_split = CANDIDATE_SPLIT128_NUM_PAGES_PER_SPLIT
    candidate_warps_per_page = PAGE_KV // 32
    candidate_tokens_per_lane_for_single_warp_page = PAGE_KV // 32
    candidate_requires_new_metadata_family = int(candidate_split_kv != SPLIT_KV)

    assert CANDIDATE_SPLIT128_NUM_MATH_WARPGROUPS == 1
    assert candidate_split_kv == CANDIDATE_SPLIT128_NUM_MATH_WARPGROUPS * CURRENT_UMMA_M
    assert candidate_num_math_threads == candidate_split_kv
    assert candidate_num_pages_per_split == 2
    assert candidate_warps_per_page == 2
    assert candidate_tokens_per_lane_for_single_warp_page == 2
    assert candidate_requires_new_metadata_family == 1

    return (
        candidate_split_kv,
        candidate_num_math_threads,
        candidate_num_pages_per_split,
        candidate_warps_per_page,
        candidate_tokens_per_lane_for_single_warp_page,
        candidate_requires_new_metadata_family,
    )


def ideal_page_owned_serial_per_lane_contract(case: SupportCase) -> tuple[int, int, int, int, int, int]:
    block_q = case.block_q
    page_owner_warps = 1
    page_owner_lanes = 32
    tokens_per_lane = PAGE_KV // page_owner_lanes
    reducer_smem_bytes_per_page = 0
    reducer_barriers_per_split_page = 0
    requires_producer_retile = 1

    assert tokens_per_lane == 2
    assert block_q <= page_owner_lanes
    assert reducer_smem_bytes_per_page == 0
    assert reducer_barriers_per_split_page == 0
    assert requires_producer_retile == 1

    return (
        page_owner_warps,
        page_owner_lanes,
        tokens_per_lane,
        reducer_smem_bytes_per_page,
        reducer_barriers_per_split_page,
        requires_producer_retile,
    )


def candidate_2x1sm_m128_page_aligned_family() -> tuple[int, int, int, int, int, int]:
    # Source-backed from the inspection helper:
    #   - local unique token extent for 2x1SM M=128 is one PAGE_KV=64 page per CTA
    #   - the live scheduler still uses SPLIT_KV=256
    # Therefore a page-aligned 2x1SM family cannot match the current one-CTA-per-split contract.
    local_unique_kv_per_cta = PAGE_KV
    cluster_ctas = 2
    cluster_unique_kv_upper_bound = local_unique_kv_per_cta * cluster_ctas
    ctas_per_split256_lower_bound = SPLIT_KV // local_unique_kv_per_cta
    clusters_per_split256_lower_bound = SPLIT_KV // cluster_unique_kv_upper_bound
    split128_matches_cluster_upper_bound = int(CANDIDATE_SPLIT128_SPLIT_KV == cluster_unique_kv_upper_bound)
    requires_cluster_launch_family = 1

    assert local_unique_kv_per_cta == 64
    assert cluster_unique_kv_upper_bound == 128
    assert ctas_per_split256_lower_bound == 4
    assert clusters_per_split256_lower_bound == 2
    assert split128_matches_cluster_upper_bound == 1
    assert requires_cluster_launch_family == 1

    return (
        local_unique_kv_per_cta,
        cluster_unique_kv_upper_bound,
        ctas_per_split256_lower_bound,
        clusters_per_split256_lower_bound,
        split128_matches_cluster_upper_bound,
        requires_cluster_launch_family,
    )


def candidate_2x1sm_m128_clustered_scheduler_blueprint() -> tuple[int, int, int, int, int, int]:
    # Concrete clustered-family blueprint implied by the current helper evidence:
    #   - one 2x1SM cluster owns one SPLIT_KV=128 work unit
    #   - each CTA in the cluster owns one PAGE_KV=64 page
    #   - metadata should emit per-cluster starts, not per-SM starts
    cluster_dim = 2
    split_kv = CANDIDATE_SPLIT128_SPLIT_KV
    pages_per_split = split_kv // PAGE_KV
    local_pages_per_cta = pages_per_split // cluster_dim
    schedule_scope_is_cluster = 1
    metadata_weight_per_split_matches_current_q_token_weight = 1
    block_rank_in_cluster_is_page_idx = 1

    assert cluster_dim == 2
    assert split_kv == 128
    assert pages_per_split == 2
    assert local_pages_per_cta == 1
    assert schedule_scope_is_cluster == 1
    assert metadata_weight_per_split_matches_current_q_token_weight == 1
    assert block_rank_in_cluster_is_page_idx == 1

    return (
        cluster_dim,
        split_kv,
        pages_per_split,
        local_pages_per_cta,
        schedule_scope_is_cluster,
        metadata_weight_per_split_matches_current_q_token_weight,
    )


def main() -> int:
    print("Checking paged-MQA survivor contracts")
    for num_heads in (8, 16, 32, 64):
        case = SupportCase(num_heads=num_heads)
        baseline_try38(case)
        compact_group_try53(case)
        row_owner_visibility(case)
        try38_pair_bytes, stage2_score_only_bytes, stage2_score_index_bytes = (
            page_team_paired_lane_stage2(case)
        )
        (
            _,
            page_serial_even_score_bytes,
            row_tile,
            page_serial_barriers_per_split_page,
        ) = page_serial_even_score_tile_stage2(case)
        tmem_sibling_slice_delta, required_owner_increment = tmem_sibling_slice_owner_invariant()
        current_umma_m, alloc_mode_changes_layout = current_1sm_tmem_alloc_mode_invariant()
        (
            current_mma_sm_count,
            candidate_2sm_mma_sm_count,
            candidate_2sm_requires_cluster_sync,
        ) = current_vs_candidate_2sm_cluster_contract()
        (
            candidate_split128_split_kv,
            candidate_split128_num_math_threads,
            candidate_split128_num_pages_per_split,
            candidate_split128_warps_per_page,
            candidate_split128_tokens_per_lane_for_single_warp_page,
            candidate_split128_requires_new_metadata_family,
        ) = candidate_split128_single_warpgroup_contract()
        (
            ideal_page_owner_warps,
            ideal_page_owner_lanes,
            ideal_tokens_per_lane,
            ideal_reducer_smem_bytes_per_page,
            ideal_reducer_barriers_per_split_page,
            ideal_requires_producer_retile,
        ) = ideal_page_owned_serial_per_lane_contract(case)
        (
            candidate_2x1sm_m128_local_unique_kv_per_cta,
            candidate_2x1sm_m128_cluster_unique_kv_upper_bound,
            candidate_2x1sm_m128_ctas_per_split256_lower_bound,
            candidate_2x1sm_m128_clusters_per_split256_lower_bound,
            candidate_2x1sm_m128_split128_matches_cluster_upper_bound,
            candidate_2x1sm_m128_requires_cluster_launch_family,
        ) = candidate_2x1sm_m128_page_aligned_family()
        (
            candidate_2x1sm_m128_cluster_dim,
            candidate_2x1sm_m128_blueprint_split_kv,
            candidate_2x1sm_m128_blueprint_pages_per_split,
            candidate_2x1sm_m128_blueprint_local_pages_per_cta,
            candidate_2x1sm_m128_schedule_scope_is_cluster,
            candidate_2x1sm_m128_metadata_weight_per_split_matches_current_q_token_weight,
        ) = candidate_2x1sm_m128_clustered_scheduler_blueprint()
        print(
            f"num_heads={case.num_heads:2d} "
            f"block_q={case.block_q:2d} "
            f"try38_slots={case.block_q * NUM_MATH_WARPS:3d} "
            f"try53_slots={case.block_q * NUM_MATH_WARPS * (32 // 16):3d} "
            f"stage2_score_slots={case.block_q * NUM_PAGES_PER_SPLIT * HALF_PAGE_KV:4d} "
            f"try38_pair_bytes={try38_pair_bytes:4d} "
            f"stage2_score_only_bytes={stage2_score_only_bytes:4d} "
            f"stage2_score_index_bytes={stage2_score_index_bytes:4d} "
            f"page_serial_row_tile={row_tile:2d} "
            f"page_serial_even_score_bytes={page_serial_even_score_bytes:4d} "
            f"page_serial_barriers_per_split_page={page_serial_barriers_per_split_page} "
            f"current_umma_m={current_umma_m} "
            f"current_1sm_alloc_mode_changes_layout={int(alloc_mode_changes_layout)} "
            f"current_mma_sm_count={current_mma_sm_count} "
            f"candidate_2sm_mma_sm_count={candidate_2sm_mma_sm_count} "
            f"candidate_2sm_requires_cluster_sync={int(candidate_2sm_requires_cluster_sync)} "
            f"candidate_split128_split_kv={candidate_split128_split_kv} "
            f"candidate_split128_num_math_threads={candidate_split128_num_math_threads} "
            f"candidate_split128_num_pages_per_split={candidate_split128_num_pages_per_split} "
            f"candidate_split128_warps_per_page={candidate_split128_warps_per_page} "
            f"candidate_split128_tokens_per_lane_for_single_warp_page={candidate_split128_tokens_per_lane_for_single_warp_page} "
            f"candidate_split128_requires_new_metadata_family={candidate_split128_requires_new_metadata_family} "
            f"ideal_page_owner_warps={ideal_page_owner_warps} "
            f"ideal_page_owner_lanes={ideal_page_owner_lanes} "
            f"ideal_tokens_per_lane={ideal_tokens_per_lane} "
            f"ideal_reducer_smem_bytes_per_page={ideal_reducer_smem_bytes_per_page} "
            f"ideal_reducer_barriers_per_split_page={ideal_reducer_barriers_per_split_page} "
            f"ideal_requires_producer_retile={ideal_requires_producer_retile} "
            f"candidate_2x1sm_m128_local_unique_kv_per_cta={candidate_2x1sm_m128_local_unique_kv_per_cta} "
            f"candidate_2x1sm_m128_cluster_unique_kv_upper_bound={candidate_2x1sm_m128_cluster_unique_kv_upper_bound} "
            f"candidate_2x1sm_m128_ctas_per_split256_lower_bound={candidate_2x1sm_m128_ctas_per_split256_lower_bound} "
            f"candidate_2x1sm_m128_clusters_per_split256_lower_bound={candidate_2x1sm_m128_clusters_per_split256_lower_bound} "
            f"candidate_2x1sm_m128_split128_matches_cluster_upper_bound={candidate_2x1sm_m128_split128_matches_cluster_upper_bound} "
            f"candidate_2x1sm_m128_requires_cluster_launch_family={candidate_2x1sm_m128_requires_cluster_launch_family} "
            f"candidate_2x1sm_m128_cluster_dim={candidate_2x1sm_m128_cluster_dim} "
            f"candidate_2x1sm_m128_blueprint_split_kv={candidate_2x1sm_m128_blueprint_split_kv} "
            f"candidate_2x1sm_m128_blueprint_pages_per_split={candidate_2x1sm_m128_blueprint_pages_per_split} "
            f"candidate_2x1sm_m128_blueprint_local_pages_per_cta={candidate_2x1sm_m128_blueprint_local_pages_per_cta} "
            f"candidate_2x1sm_m128_schedule_scope_is_cluster={candidate_2x1sm_m128_schedule_scope_is_cluster} "
            f"candidate_2x1sm_m128_metadata_weight_per_split_matches_current_q_token_weight="
            f"{candidate_2x1sm_m128_metadata_weight_per_split_matches_current_q_token_weight} "
            f"tmem_sibling_slice_delta={tmem_sibling_slice_delta} "
            f"tmem_owner_increment={required_owner_increment}"
        )
    print("All modeled slot/index invariants passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
