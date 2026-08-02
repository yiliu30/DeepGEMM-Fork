#pragma once

#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>

#include <deep_gemm/common/cute_tie.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/comm/barrier.cuh>
#include <deep_gemm/layout/mqa_logits.cuh>
#include <deep_gemm/mma/sm100.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/tcgen05.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/scheduler/sm100_mqa_logits.cuh>
#include <deep_gemm/scheduler/sm100_paged_mqa_logits.cuh>

// Shared SM100 MQA logits core plus contiguous-KV and paged entries
// Both entries use the same q / sf_q / kv / sf_kv / weights TMA signature

namespace deep_gemm {

// Ring-buffer counter avoiding `% kNumStages`, which ptxas can lower poorly for TMEM paths
template <uint32_t kNumStages>
struct RingPipeline {
    uint32_t stage_idx = 0, phase = 0;

    CUTLASS_DEVICE cute::tuple<uint32_t, uint32_t> advance(const uint32_t& step = 1) {
        const uint32_t current_stage_idx = stage_idx, current_phase = phase;
        stage_idx += step;
        if (stage_idx >= kNumStages) {
            stage_idx -= kNumStages;
            phase ^= 1;
        }
        return {current_stage_idx, current_phase};
    }
};

// Convert runtime valid-token count to `cute::Int` so token loops stay compile-time constant
template <uint32_t kBlockQ, uint32_t kCandidate = kBlockQ, typename Fn>
CUTLASS_DEVICE void dispatch_num_block_tokens(const uint32_t& num_block_tokens, Fn&& fn) {
    if constexpr (kCandidate <= 1) {
        fn(cute::Int<1>{});
    } else if (num_block_tokens >= kCandidate) {
        fn(cute::Int<kCandidate>{});
    } else {
        dispatch_num_block_tokens<kBlockQ, kCandidate - 1>(num_block_tokens, static_cast<Fn&&>(fn));
    }
}

// Shared device core parameterized by dtype and scheduler geometry/addressing
template <bool kIsFP4, uint32_t kNumHeads, uint32_t kHeadDim,
          bool kIsCompressedLogits,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t kNumSMs,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename logits_dtype_t, typename reduce_dtype_t, typename MakeScheduler,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_DEVICE void sm100_mqa_logits_core_impl(const uint32_t logits_stride,
                                               logits_dtype_t* logits,
                                               const cute::TmaDescriptor& tensor_map_q,
                                               const cute::TmaDescriptor& tensor_map_sf_q,
                                               const cute::TmaDescriptor& tensor_map_kv,
                                               const cute::TmaDescriptor& tensor_map_sf_kv,
                                               const cute::TmaDescriptor& tensor_map_weights,
                                               const MakeScheduler& make_scheduler) {
    const auto sm_idx = blockIdx.x;
    const auto warp_idx = cutlass::canonical_warp_idx_sync();
    const auto warpgroup_idx = warp_idx / 4;
    const auto lane_idx = ptx::get_lane_idx();
    constexpr uint32_t kSpecWarpStart = kNumMathWarpGroups * 4;

    if (warp_idx == kSpecWarpStart) {
        cute::prefetch_tma_descriptor(&tensor_map_q);
        cute::prefetch_tma_descriptor(&tensor_map_sf_q);
        cute::prefetch_tma_descriptor(&tensor_map_weights);
        cute::prefetch_tma_descriptor(&tensor_map_kv);
        cute::prefetch_tma_descriptor(&tensor_map_sf_kv);
    }

    static constexpr uint32_t kNumTmemStages = 3;
    static constexpr uint32_t kNumUTCCPAlignedElems = 128;
    static constexpr uint32_t UMMA_M = 128;
    static constexpr uint32_t UMMA_N = BLOCK_Q * kNumHeads;
    static constexpr uint32_t UMMA_K = kIsFP4 ? 64 : 32;
    static constexpr uint32_t kNumSFQ  = kIsFP4 ? math::constexpr_align(BLOCK_Q * kNumHeads, kNumUTCCPAlignedElems) : 0;
    static constexpr uint32_t kNumSFKV = kIsFP4 ? math::constexpr_align(SPLIT_KV, kNumUTCCPAlignedElems) : 0;
    static constexpr uint32_t kRealNumSFQ = BLOCK_Q * kNumHeads;
    static constexpr uint32_t kNumQKBytesPerToken = kIsFP4 ? (kHeadDim / 2) : kHeadDim;
    static constexpr uint32_t SMEM_Q_SIZE_PER_STAGE = BLOCK_Q * kNumHeads * kNumQKBytesPerToken;
    static constexpr uint32_t SMEM_KV_SIZE_PER_STAGE = SPLIT_KV * kNumQKBytesPerToken;
    static constexpr uint32_t SMEM_SF_Q_SIZE_PER_STAGE = kIsFP4 ? (kRealNumSFQ * sizeof(int)) : 0;
    static constexpr uint32_t SMEM_SF_KV_SIZE_PER_STAGE = kIsFP4 ? (kNumSFKV * sizeof(int)) : (SPLIT_KV * sizeof(float));
    static constexpr uint32_t SMEM_WEIGHT_SIZE_PER_STAGE = BLOCK_Q * kNumHeads * sizeof(reduce_dtype_t);

    DG_STATIC_ASSERT(kNumSpecializedThreads == 128 and kNumMathThreads % 128 == 0, "Invalid threads");
    DG_STATIC_ASSERT(SPLIT_KV == kNumMathWarpGroups * UMMA_M and SPLIT_KV % kNumUTCCPAlignedElems == 0, "Invalid `SPLIT_KV`");

    using SharedStorage = layout::MQALogitsSharedStorage<kIsFP4, kNumHeads, kHeadDim, BLOCK_Q, SPLIT_KV,
                                                         kNumQStages, kNumKVStages, kNumTmemStages, reduce_dtype_t>;
    extern __shared__ __align__(SharedStorage::kSwizzleAlignment) uint8_t smem_buffer[];
    auto& smem = *reinterpret_cast<SharedStorage*>(smem_buffer);

    constexpr uint32_t kNumAccumTmemCols = BLOCK_Q * kNumHeads * kNumTmemStages;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols + kNumSFQ / 32 + kNumSFKV / 32>();
    constexpr uint32_t kTmemStartColOfSFQ = kNumAccumTmemCols;
    constexpr uint32_t kTmemStartColOfSFKV = kNumAccumTmemCols + kNumSFQ / 32;
    DG_STATIC_ASSERT(kNumTmemCols <= 512, "Too many tensor memory");

    if (warp_idx == kSpecWarpStart + 1 and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumQStages; ++ i) {
            smem.full_q_barriers[i].init(1);
            smem.empty_q_barriers[i].init(kNumMathThreads + 32);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumKVStages; ++ i) {
            smem.full_kv_barriers[i].init(1);
            smem.empty_kv_barriers[i].init(kIsFP4 ? 1 : kNumMathThreads);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumTmemStages; ++i) {
            smem.full_tmem_barriers[i].init(1);
            smem.empty_tmem_barriers[i].init(128);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();

    if (warp_idx == kSpecWarpStart + 2)
        cute::TMEM::Allocator1Sm().allocate(kNumTmemCols, &smem.tmem_ptr_in_smem);
    __syncthreads();

    uint32_t seq_k_start[BLOCK_Q], seq_k_end[BLOCK_Q];

    RingPipeline<kNumQStages> q_pipeline;
    RingPipeline<kNumKVStages> kv_pipeline;
    RingPipeline<kNumTmemStages> tmem_pipeline;

    constexpr uint32_t kNumSpecializedRegisters = 56;
    constexpr uint32_t kNumMathRegisters = 224;

    cudaGridDependencySynchronize();

    if (warp_idx == kSpecWarpStart) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
        if (cute::elect_one_sync()) {
            auto scheduler = make_scheduler(sm_idx, seq_k_start, seq_k_end);
            // NOTES: split index for paged scheduler, token offset for contiguous-KV scheduler.
            uint32_t q_block_idx, kv_base, num_kv_splits;
            while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
                CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
                smem.empty_q_barriers[q_stage_idx].wait(q_phase ^ 1);

                const uint32_t q_token_base = scheduler.get_q_tma_token_base(q_block_idx);
                tma::copy<kNumQKBytesPerToken, BLOCK_Q * kNumHeads, 0>(
                    &tensor_map_q, &smem.full_q_barriers[q_stage_idx],
                    smem.smem_q[q_stage_idx], 0, q_token_base * kNumHeads);
                if constexpr (kIsFP4)
                    tma::copy<BLOCK_Q * kNumHeads, 1, 0>(&tensor_map_sf_q, &smem.full_q_barriers[q_stage_idx], smem.smem_sf_q[q_stage_idx], 0, q_token_base);
                tma::copy<kNumHeads, BLOCK_Q, 0>(&tensor_map_weights, &smem.full_q_barriers[q_stage_idx], smem.smem_weights[q_stage_idx], 0, q_token_base);
                smem.full_q_barriers[q_stage_idx].arrive_and_expect_tx(SMEM_Q_SIZE_PER_STAGE + SMEM_SF_Q_SIZE_PER_STAGE + SMEM_WEIGHT_SIZE_PER_STAGE);
            }
        }
        __syncwarp();
    } else if (warp_idx == kSpecWarpStart + 1) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();

        auto scheduler = make_scheduler(sm_idx, seq_k_start, seq_k_end);
        uint32_t cached_kv_page_base = 0;
        uint32_t cached_kv_page_coord = 0;
        // NOTES: split index for paged scheduler, token offset for contiguous-KV scheduler.
        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
            cached_kv_page_base = cute::numeric_limits<uint32_t>::max();
            #pragma unroll 1
            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
                if constexpr (decltype(scheduler)::kIsPaged) {
                    constexpr uint32_t kPageKV = decltype(scheduler)::kPageKV;
                    constexpr uint32_t kNumPagesPerSplit = decltype(scheduler)::kNumPagesPerSplit;
                    DG_STATIC_ASSERT(kNumPagesPerSplit <= 32, "Split spans more pages than a warp can cache");

                    const uint32_t kv_page_base = (kv_base + kv_split_idx) * kNumPagesPerSplit;
                    if (kv_page_base < cached_kv_page_base or kv_page_base + kNumPagesPerSplit > cached_kv_page_base + 32) {
                        cached_kv_page_base = (kv_page_base / 32) * 32;
                        cached_kv_page_coord = scheduler.get_kv_page_coord_by_page_offset(cached_kv_page_base + lane_idx);
                    }

                    CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                    if (cute::elect_one_sync())
                        smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1);
                    __syncwarp();

                    int page_coords[kNumPagesPerSplit];
                    #pragma unroll
                    for (uint32_t page_idx = 0; page_idx < kNumPagesPerSplit; ++ page_idx) {
                        const auto src_lane = static_cast<int>(kv_page_base - cached_kv_page_base + page_idx);
                        page_coords[page_idx] = __shfl_sync(0xffffffff, cached_kv_page_coord, src_lane);
                    }

                    if (cute::elect_one_sync()) {
                        #pragma unroll
                        for (uint32_t page_idx = 0; page_idx < kNumPagesPerSplit; ++ page_idx) {
                            tma::copy<kNumQKBytesPerToken, kPageKV, 0, typename SharedStorage::qk_dtype_t, true>(
                                &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx],
                                smem.smem_kv[kv_stage_idx] + page_idx * kPageKV * kNumQKBytesPerToken,
                                0, 0, 1, page_coords[page_idx]);
                            tma::copy<kPageKV, 1, 0>(&tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx],
                                                     smem.smem_sf_kv[kv_stage_idx] + page_idx * kPageKV,
                                                     0, page_coords[page_idx]);
                        }
                        smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(SMEM_KV_SIZE_PER_STAGE + SMEM_SF_KV_SIZE_PER_STAGE);
                    }
                    __syncwarp();
                } else if (cute::elect_one_sync()) {
                    CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                    smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1);

                    const uint32_t kv_tma_offset = scheduler.get_kv_tma_offset(kv_base, kv_split_idx);
                    tma::copy<kNumQKBytesPerToken, SPLIT_KV, 0>(
                        &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx],
                        smem.smem_kv[kv_stage_idx], 0, kv_tma_offset);
                    tma::copy<SPLIT_KV, 1, 0>(&tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx],
                                              smem.smem_sf_kv[kv_stage_idx], kv_tma_offset, 0);
                    smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(SMEM_KV_SIZE_PER_STAGE + SMEM_SF_KV_SIZE_PER_STAGE);
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kSpecWarpStart + 2) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&smem.tmem_ptr_in_smem) == 0);

        auto utccp_required_smem_warp_transpose = [&](const uint32_t* smem_ptr) {
            DG_STATIC_ASSERT(kNumUTCCPAlignedElems == 128, "Invalid aligned elements");
            uint32_t values[4];
            #pragma unroll
            for (uint32_t i = 0; i < 4; ++ i)
                values[i] = ptx::ld_shared(smem_ptr + i * 32 + lane_idx);
            __syncwarp();
            ptx::st_shared(smem_ptr + lane_idx * 4, values[0], values[1], values[2], values[3]);
        };

        auto sf_desc = mma::sm100::make_sf_desc(nullptr);

        auto scheduler = make_scheduler(sm_idx, seq_k_start, seq_k_end);
        // NOTES: split index for paged scheduler, token offset for contiguous-KV scheduler.
        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.full_q_barriers[q_stage_idx].wait(q_phase);

            if constexpr (kIsFP4) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumSFQ / kNumUTCCPAlignedElems; ++ i) {
                    auto smem_ptr = smem.smem_sf_q[q_stage_idx] + i * kNumUTCCPAlignedElems;
                    utccp_required_smem_warp_transpose(smem_ptr);
                }
                cutlass::arch::fence_view_async_shared();
                #pragma unroll
                for (uint32_t i = 0; i < kNumSFQ / kNumUTCCPAlignedElems; ++ i) {
                    auto smem_ptr = smem.smem_sf_q[q_stage_idx] + i * kNumUTCCPAlignedElems;
                    mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                    if (cute::elect_one_sync())
                        cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, kTmemStartColOfSFQ + i * 4);
                    __syncwarp();
                }
            }

            for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
                CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);

                if constexpr (kIsFP4) {
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumSFKV / kNumUTCCPAlignedElems; ++ i) {
                        auto smem_ptr = smem.smem_sf_kv[kv_stage_idx] + i * kNumUTCCPAlignedElems;
                        utccp_required_smem_warp_transpose(smem_ptr);
                    }
                    cutlass::arch::fence_view_async_shared();
                }

                if (cute::elect_one_sync()) {
                    if constexpr (kIsFP4) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumSFKV / kNumUTCCPAlignedElems; ++ i) {
                            auto smem_ptr = smem.smem_sf_kv[kv_stage_idx] + i * kNumUTCCPAlignedElems;
                            mma::sm100::replace_smem_desc_addr(sf_desc, smem_ptr);
                            cute::SM100_UTCCP_4x32dp128bit_1cta::copy(sf_desc, kTmemStartColOfSFKV + i * 4);
                        }
                    }
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumMathWarpGroups; ++ i) {
                        CUTE_TIE_DECL(tmem_pipeline.advance(), tmem_stage_idx, tmem_phase);
                        uint32_t tmem_addr = tmem_stage_idx * UMMA_N;

                        smem.empty_tmem_barriers[tmem_stage_idx].wait(tmem_phase ^ 1);
                        ptx::tcgen05_after_thread_sync();

                        if constexpr (kIsFP4) {
                            DG_STATIC_ASSERT(kHeadDim == 64 or kHeadDim == 128, "Invalid head dim");
                            constexpr auto kFP4Layout = mma::sm100::to_umma_layout_type<
                                cute::UMMA::Major::K, kHeadDim / 2, false, cutlass::float_e2m1_t>();
                            auto instr_desc = cute::UMMA::make_instr_desc_block_scaled<cutlass::float_e2m1_t, cutlass::float_e2m1_t, float, cutlass::float_ue8m0_t,
                                                                                       UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
                            #pragma unroll
                            for (uint32_t k = 0; k < kHeadDim / UMMA_K; ++ k) {
                                auto runtime_instr_desc = mma::sm100::make_runtime_instr_desc_with_sf_id(instr_desc, k * 2, k * 2);
                                auto a_desc = mma::sm100::make_smem_desc(
                                    kFP4Layout,
                                    smem.smem_kv[kv_stage_idx] + i * UMMA_M * (kHeadDim / 2) + k * UMMA_K / 2,
                                    8 * (kHeadDim / 2), 0);
                                auto b_desc = mma::sm100::make_smem_desc(
                                    kFP4Layout,
                                    smem.smem_q[q_stage_idx] + k * UMMA_K / 2,
                                    8 * (kHeadDim / 2), 0);
                                ptx::SM100_MMA_MXF4_SS::fma(
                                    a_desc, b_desc, tmem_addr, k, runtime_instr_desc,
                                    kTmemStartColOfSFKV + i * 4, kTmemStartColOfSFQ);
                            }
                        } else {
                            auto instr_desc = cute::UMMA::make_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float,
                                                                            UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
                            auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);
                            #pragma unroll
                            for (uint32_t k = 0; k < kHeadDim / UMMA_K; ++ k) {
                                auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                                    smem.smem_kv[kv_stage_idx], i * UMMA_M, k * UMMA_K);
                                auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                                    smem.smem_q[q_stage_idx], 0, k * UMMA_K);
                                ptx::SM100_MMA_F8F6F4_SS::fma(a_desc, b_desc, tmem_addr, k, runtime_instr_desc);
                            }
                        }

                        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                                     ::"r"(cute::cast_smem_ptr_to_uint(&smem.full_tmem_barriers[tmem_stage_idx])));
                    }
                }
                __syncwarp();
                if constexpr (kIsFP4)
                    cutlass::arch::umma_arrive(reinterpret_cast<uint64_t*>(&smem.empty_kv_barriers[kv_stage_idx]));
            }
            smem.empty_q_barriers[q_stage_idx].arrive();
        }
    } else if (warp_idx == kSpecWarpStart + 3) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
    } else if (warp_idx < kSpecWarpStart) {
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        const auto math_warpgroup_idx = warpgroup_idx;
        const auto math_thread_idx = warp_idx * 32 + lane_idx;
        DG_STATIC_ASSERT(kNumMathWarpGroups <= kNumTmemStages, "Math warp groups exceed TMEM stages");
        tmem_pipeline.advance(math_warpgroup_idx);

        constexpr bool kIsReduceBF16 = not cute::is_same_v<reduce_dtype_t, float>;
        DG_STATIC_ASSERT(not kIsReduceBF16 or kNumHeads % 2 == 0, "bf16 weights need even kNumHeads");
        DG_STATIC_ASSERT(kNumHeads == 4 or kNumHeads == 8 or kNumHeads == 16 or kNumHeads == 32 or kNumHeads == 64,
                         "Unsupported TMEM load size");
        using weights_reg_dtype_t = cute::conditional_t<kIsReduceBF16, nv_bfloat162, float>;
        constexpr uint32_t kNumWeightsRegPerToken = kIsReduceBF16 ? (kNumHeads / 2) : kNumHeads;
        weights_reg_dtype_t weights[BLOCK_Q][kNumWeightsRegPerToken];
        float accum[kNumHeads];

        auto tmem_load_no_fence = [](auto num_elems_t, const uint32_t& addr, float* load_dst) {
            constexpr uint32_t N = decltype(num_elems_t)::value;
            using Loader = cute::conditional_t<N == 2,  cute::SM100_TMEM_LOAD_32dp32b2x,
                           cute::conditional_t<N == 4,  cute::SM100_TMEM_LOAD_32dp32b4x,
                           cute::conditional_t<N == 8,  cute::SM100_TMEM_LOAD_32dp32b8x,
                           cute::conditional_t<N == 16, cute::SM100_TMEM_LOAD_32dp32b16x,
                           cute::conditional_t<N == 32, cute::SM100_TMEM_LOAD_32dp32b32x,
                                                        cute::SM100_TMEM_LOAD_32dp32b64x>>>>>;
            [&]<size_t... Is>(cute::index_sequence<Is...>) {
                Loader::copy(addr, reinterpret_cast<uint32_t*>(load_dst)[Is]...);
            }(cute::make_index_sequence<N>{});
        };

        auto scheduler = make_scheduler(sm_idx, seq_k_start, seq_k_end);
        // NOTES: split index for paged scheduler, token offset for contiguous-KV scheduler.
        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.full_q_barriers[q_stage_idx].wait(q_phase);

            const auto process_q_block = [&](auto num_valid_tokens_t) {
                constexpr uint32_t kNumValidTokens = decltype(num_valid_tokens_t)::value;
                constexpr uint32_t kPageParticipantCount = kNumValidTokens + 1;

                #pragma unroll
                for (uint32_t i = 0; i < kNumValidTokens; ++ i) {
                    const auto smem_weights_row = smem.smem_weights[q_stage_idx] + i * kNumHeads;
                    if constexpr (kIsReduceBF16) {
                        // Load two bf16 weights at a time as one packed shared u32
                        const auto packed_row = reinterpret_cast<const uint32_t*>(smem_weights_row);
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumHeads / 2; ++ j) {
                            const auto packed = ptx::ld_shared(packed_row + j);
                            weights[i][j] = ptx::exchange(*reinterpret_cast<const nv_bfloat162*>(&packed), 0);
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumHeads; ++ j)
                            weights[i][j] = ptx::ld_shared(smem_weights_row + j);
                    }
                }

                for (uint32_t kv_split_idx = 0; kv_split_idx < num_kv_splits; ++ kv_split_idx) {
                    auto kv_offset = scheduler.get_logits_col(kv_base, kv_split_idx, math_thread_idx);

                    // FP8 consumes the KV pipeline directly to read per-KV scales;
                    // FP4 folds its scale into the block-scaled UMMA, no extra scale
                    reduce_dtype_t scale_kv = static_cast<reduce_dtype_t>(0.0f);
                    uint32_t kv_stage_idx = 0;
                    if constexpr (not kIsFP4) {
                        CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx_local, kv_phase);
                        kv_stage_idx = kv_stage_idx_local;
                        smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
                        scale_kv = static_cast<reduce_dtype_t>(ptx::ld_shared(smem.smem_sf_kv[kv_stage_idx] + math_thread_idx));
                    }

                    CUTE_TIE_DECL(tmem_pipeline.advance(kNumMathWarpGroups), tmem_stage_idx, tmem_phase);
                    smem.full_tmem_barriers[tmem_stage_idx].wait(tmem_phase);
                    ptx::tcgen05_after_thread_sync();

                    // Release KV smem only after UMMA commits TMEM; earlier release races TMA overwrite
                    if constexpr (not kIsFP4)
                        smem.empty_kv_barriers[kv_stage_idx].arrive();

                    #pragma unroll
                    for (uint32_t i = 0; i < kNumValidTokens; ++ i) {
                        uint32_t tmem_addr = tmem_stage_idx * UMMA_N + i * kNumHeads;
                        if constexpr (kNumHeads == 8) {
                            tmem_load_no_fence(cute::Int<kNumHeads>{}, tmem_addr, accum);
                            cutlass::arch::fence_view_async_tmem_load();
                        } else if constexpr (kNumHeads == 16) {
                            tmem_load_no_fence(cute::Int<kNumHeads / 2>{}, tmem_addr, accum);
                            tmem_load_no_fence(cute::Int<kNumHeads / 2>{}, tmem_addr + kNumHeads / 2, accum + kNumHeads / 2);
                            cutlass::arch::fence_view_async_tmem_load();
                        } else {
                            tmem_load_no_fence(cute::Int<kNumHeads / 2>{}, tmem_addr, accum);
                            cutlass::arch::fence_view_async_tmem_load();
                            tmem_load_no_fence(cute::Int<kNumHeads / 2>{}, tmem_addr + kNumHeads / 2, accum + kNumHeads / 2);
                            cutlass::arch::fence_view_async_tmem_load();
                        }

                        if (i == kNumValidTokens - 1) {
                            ptx::tcgen05_before_thread_sync();
                            smem.empty_tmem_barriers[tmem_stage_idx].arrive();
                        }

                        reduce_dtype_t reduced;
                        if constexpr (kIsReduceBF16) {
                            auto sum_0 = __floats2bfloat162_rn(0.0f, 0.0f);
                            auto sum_1 = __floats2bfloat162_rn(0.0f, 0.0f);
                            const auto transform = [&](const uint32_t& j, const nv_bfloat162& sum) {
                                const auto a = ptx::cvt_relu_bf16x2_f32(make_float2(accum[j], accum[j + 1]));
                                const auto b = weights[i][j / 2];
                                return __hfma2(a, b, sum);
                            };

                            #pragma unroll
                            for (uint32_t j = 0; j < kNumHeads; j += 4) {
                                sum_0 = transform(j, sum_0);
                                sum_1 = transform(j + 2, sum_1);
                            }

                            auto sum = __hadd2_rn(sum_0, sum_1);
                            reduced = __hadd_rn(sum.x, sum.y);
                        } else {
                            auto sum_0 = make_float2(0, 0);
                            auto sum_1 = make_float2(0, 0);
                            const auto transform = [&](const uint32_t& j, const float2& sum) {
                                auto a_0 = make_float2(accum[j], accum[j + 1]);
                                auto a_1 = make_float2(fabsf(accum[j]), fabsf(accum[j + 1]));
                                auto b = make_float2(weights[i][j], weights[i][j + 1]);
                                return __ffma2_rn(__fadd2_rn(a_0, a_1), b, sum);
                            };

                            #pragma unroll
                            for (uint32_t j = 0; j < kNumHeads; j += 4) {
                                sum_0 = transform(j, sum_0);
                                sum_1 = transform(j + 2, sum_1);
                            }

                            auto sum = __fadd2_rn(sum_0, sum_1);
                            reduced = (sum.x + sum.y) / 2;
                        }
                        auto result = static_cast<logits_dtype_t>(kIsFP4 ? reduced : reduced * scale_kv);
                        const auto q_offset = scheduler.get_logits_row(q_block_idx, i) * static_cast<uint64_t>(logits_stride);
                        if constexpr (kIsCompressedLogits) {
                            const uint32_t rel_kv = kv_offset - seq_k_start[i];
                            const uint32_t len = seq_k_end[i] - seq_k_start[i];
                            if (rel_kv < len)
                                logits[q_offset + rel_kv] = result;
                        } else {
                            logits[q_offset + kv_offset] = result;
                        }
                    }
                }
            };

            if constexpr (decltype(scheduler)::kHasPartialBlock)
                dispatch_num_block_tokens<BLOCK_Q>(scheduler.get_num_block_tokens(q_block_idx), process_q_block);
            else
                process_q_block(cute::Int<BLOCK_Q>{});

            smem.empty_q_barriers[q_stage_idx].arrive();
        }

        cutlass::arch::NamedBarrier(kNumMathThreads, 0).sync();
        if (warp_idx == 0)
            cute::TMEM::Allocator1Sm().free(0, kNumTmemCols);
    }
}

// Unified contiguous-KV entry for both FP4 and FP8, selected by `kIsFP4`
template <bool kIsFP4,
          uint32_t kNumHeads, uint32_t kHeadDim,
          bool kIsCompressedLogits,
          uint32_t BLOCK_Q, uint32_t SPLIT_KV,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t kNumSMs,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename logits_dtype_t, typename reduce_dtype_t = float,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_GLOBAL __launch_bounds__(kNumSpecializedThreads + kNumMathThreads, 1)
void sm100_mqa_logits(const uint32_t num_q_tokens, const uint32_t num_kv_tokens,
                      const uint32_t logits_stride,
                      const uint32_t* cu_seq_len_k_start,
                      const uint32_t* cu_seq_len_k_end,
                      logits_dtype_t* logits,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_sf_q,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
                      const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
    const auto make_scheduler = [&](const uint32_t& sm_idx, uint32_t* seq_k_start, uint32_t* seq_k_end) {
        return sched::SM100MQALogitsScheduler<BLOCK_Q, SPLIT_KV, kNumSMs>(
            sm_idx, num_q_tokens, num_kv_tokens, cu_seq_len_k_start, cu_seq_len_k_end, seq_k_start, seq_k_end);
    };

    sm100_mqa_logits_core_impl<kIsFP4, kNumHeads, kHeadDim, kIsCompressedLogits, BLOCK_Q, SPLIT_KV,
                               kNumQStages, kNumKVStages, kNumSMs,
                               kNumSpecializedThreads, kNumMathThreads, logits_dtype_t,
                               reduce_dtype_t, decltype(make_scheduler), kNumMathWarpGroups>(
        logits_stride, logits,
        tensor_map_q, tensor_map_sf_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights,
        make_scheduler);
}

// Unified paged entry for both FP4 and FP8, selected by `kIsFP4`
// Paged scheduler walks (Q-block, chunk) tasks; BLOCK_Q = 128 / kNumHeads
template <bool kIsFP4, uint32_t kTokensPerRequest, uint32_t kNumHeads,
          uint32_t kHeadDim, uint32_t PAGE_KV,
          bool kIsContextLens2D, bool kIsVarlen,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t SPLIT_KV, uint32_t kSplitsPerChunk,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename logits_dtype_t, typename reduce_dtype_t = float,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_GLOBAL __launch_bounds__(kNumSpecializedThreads + kNumMathThreads, 1)
void sm100_paged_mqa_logits(const uint32_t num_q_tokens_total,
                            const uint32_t logits_stride, const uint32_t block_table_stride,
                            const uint32_t* context_lens, logits_dtype_t* logits,
                            const uint32_t* block_table, const uint32_t* indices,
                            const uint32_t* schedule_meta,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_sf_q,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    DG_STATIC_ASSERT(SPLIT_KV == PAGE_KV * kNumPagesPerSplit, "Invalid split/page size");

    const auto make_scheduler = [&](const uint32_t& sm_idx, uint32_t* /*seq_k_start*/, uint32_t* /*seq_k_end*/) {
        return sched::SM100PagedMQALogitsScheduler<kTokensPerRequest, kIsContextLens2D, kIsVarlen,
                                                   kNumHeads, SPLIT_KV, PAGE_KV, kSplitsPerChunk>(
            sm_idx, context_lens, schedule_meta, indices,
            block_table, block_table_stride, num_q_tokens_total);
    };

    // Paged uses `kNumSMs = 0`; schedule meta drives the grid stride
    sm100_mqa_logits_core_impl<kIsFP4, kNumHeads, kHeadDim, false, BLOCK_Q, SPLIT_KV,
                               kNumQStages, kNumKVStages, 0,
                               kNumSpecializedThreads, kNumMathThreads, logits_dtype_t,
                               reduce_dtype_t, decltype(make_scheduler), kNumMathWarpGroups>(
        logits_stride, logits,
        tensor_map_q, tensor_map_sf_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights,
        make_scheduler);
}

template <typename score_t>
CUTLASS_DEVICE bool is_better_candidate(const score_t& lhs_score,
                                        const int32_t& lhs_index,
                                        const score_t& rhs_score,
                                        const int32_t& rhs_index) {
    return (lhs_score > rhs_score) or
           (lhs_score == rhs_score and lhs_index >= 0 and (rhs_index < 0 or lhs_index < rhs_index));
}

template <typename score_t>
CUTLASS_DEVICE void update_top2_candidate(const score_t& score,
                                          const int32_t& index,
                                          score_t& best_0,
                                          int32_t& index_0,
                                          score_t& best_1,
                                          int32_t& index_1) {
    const bool better_than_0 = is_better_candidate(score, index, best_0, index_0);
    if (better_than_0) {
        best_1 = best_0;
        index_1 = index_0;
        best_0 = score;
        index_0 = index;
        return;
    }
    const bool better_than_1 = is_better_candidate(score, index, best_1, index_1);
    if (better_than_1) {
        best_1 = score;
        index_1 = index;
    }
}

template <typename score_t>
CUTLASS_DEVICE void warp_reduce_top2(score_t& best_0,
                                     int32_t& index_0,
                                     score_t& best_1,
                                     int32_t& index_1) {
    static_assert(cute::is_same_v<score_t, float>, "warp_reduce_top2 currently expects float scores");
    constexpr unsigned kFullMask = 0xffffffffu;
    constexpr uint32_t kInvalidIndex = 0x7fffffffu;
    auto float_to_ordered_uint = [](const float value) {
        const uint32_t bits = __float_as_uint(value);
        return bits ^ ((bits & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    };
    auto ordered_uint_to_float = [](const uint32_t ordered) {
        const uint32_t bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
        return __uint_as_float(bits);
    };

    const uint32_t ordered_score = float_to_ordered_uint(best_0);
    const uint32_t best_0_ordered = __reduce_max_sync(kFullMask, ordered_score);
    const uint32_t best_0_index_u = __reduce_min_sync(
        kFullMask, ordered_score == best_0_ordered && index_0 >= 0 ? static_cast<uint32_t>(index_0) : kInvalidIndex);
    const bool keep_for_second = not (ordered_score == best_0_ordered &&
                                      best_0_index_u != kInvalidIndex &&
                                      index_0 == static_cast<int32_t>(best_0_index_u));
    const uint32_t second_ordered_score = __reduce_max_sync(
        kFullMask, keep_for_second ? ordered_score : float_to_ordered_uint(-INFINITY));
    const uint32_t best_1_index_u = __reduce_min_sync(
        kFullMask, keep_for_second && ordered_score == second_ordered_score && index_0 >= 0 ?
            static_cast<uint32_t>(index_0) : kInvalidIndex);

    best_0 = ordered_uint_to_float(best_0_ordered);
    index_0 = best_0_index_u == kInvalidIndex ? -1 : static_cast<int32_t>(best_0_index_u);
    best_1 = ordered_uint_to_float(second_ordered_score);
    index_1 = best_1_index_u == kInvalidIndex ? -1 : static_cast<int32_t>(best_1_index_u);
}

template <typename score_t>
CUTLASS_DEVICE void update_top2_pair(const score_t& score_0,
                                     const int32_t& index_0_in,
                                     const score_t& score_1,
                                     const int32_t& index_1_in,
                                     score_t& best_0,
                                     int32_t& index_0,
                                     score_t& best_1,
                                     int32_t& index_1) {
    update_top2_candidate(score_0, index_0_in, best_0, index_0, best_1, index_1);
    update_top2_candidate(score_1, index_1_in, best_0, index_0, best_1, index_1);
}

template <typename score_t>
CUTLASS_DEVICE void merge_top2_sorted_pairs(const score_t& a_score_0,
                                            const int32_t& a_index_0,
                                            const score_t& a_score_1,
                                            const int32_t& a_index_1,
                                            const score_t& b_score_0,
                                            const int32_t& b_index_0,
                                            const score_t& b_score_1,
                                            const int32_t& b_index_1,
                                            score_t& best_0,
                                            int32_t& index_0,
                                            score_t& best_1,
                                            int32_t& index_1) {
    if (is_better_candidate(a_score_0, a_index_0, b_score_0, b_index_0)) {
        best_0 = a_score_0;
        index_0 = a_index_0;
        if (is_better_candidate(a_score_1, a_index_1, b_score_0, b_index_0)) {
            best_1 = a_score_1;
            index_1 = a_index_1;
        } else {
            best_1 = b_score_0;
            index_1 = b_index_0;
        }
    } else {
        best_0 = b_score_0;
        index_0 = b_index_0;
        if (is_better_candidate(b_score_1, b_index_1, a_score_0, a_index_0)) {
            best_1 = b_score_1;
            index_1 = b_index_1;
        } else {
            best_1 = a_score_0;
            index_1 = a_index_0;
        }
    }
}

template <uint32_t kNumHeads, uint32_t kHeadDim,
          bool kIsContextLens2D, bool kIsVarlen,
          uint32_t BLOCK_Q, uint32_t PAGE_KV,
          uint32_t SPLIT_KV, uint32_t kSplitsPerChunk, uint32_t kSurvivorsPerPage,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename reduce_dtype_t, typename MakeScheduler,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128,
          bool kEmitWarpLocalSurvivors = false,
          bool kUseClusterPageOwnership = false,
          bool kUse2SmMma = false,
          bool kUse2SmContractProbe = false,
          bool kUse2SmProbeSkeleton = false,
          bool kUse2SmMathConsumerProbe = false,
          bool kUse2SmEpilogueLocalProbe = false,
          uint32_t kClusterDim = 1>
CUTLASS_DEVICE void sm100_paged_mqa_page_survivor_core_impl(
    const uint32_t survivor_row_stride,
    const uint32_t survivor_chunk_stride,
    float* survivor_scores,
    int32_t* survivor_indices,
    const cute::TmaDescriptor& tensor_map_q,
    const cute::TmaDescriptor& tensor_map_kv,
    const cute::TmaDescriptor& tensor_map_sf_kv,
    const cute::TmaDescriptor& tensor_map_weights,
    const MakeScheduler& make_scheduler) {
    static_assert(not kUseClusterPageOwnership or kClusterDim > 1, "Cluster page ownership requires cluster_dim > 1");
    static_assert(not kUseClusterPageOwnership or SPLIT_KV / PAGE_KV == kClusterDim,
                  "Cluster page ownership requires one page per CTA rank");
    static_assert(not kUse2SmMma or kUseClusterPageOwnership, "2SM MMA survivor path requires clustered page ownership");
    static_assert(not kUse2SmMma or kClusterDim == 2, "2SM MMA survivor path currently expects 2-CTA clusters");
    static_assert(not kUse2SmMma or SPLIT_KV == 128, "2SM MMA survivor path currently expects split_kv=128");
    static_assert(not kUse2SmContractProbe or kUse2SmMma, "2SM contract probe requires 2SM MMA mode");
    static_assert(not kUse2SmMathConsumerProbe or kUse2SmMma, "2SM math-consumer probe requires 2SM MMA mode");
    static_assert(not kUse2SmEpilogueLocalProbe or kUse2SmMma,
                  "2SM epilogue-local probe requires 2SM MMA mode");
    static_assert(not (kUse2SmProbeSkeleton and kUse2SmMathConsumerProbe),
                  "2SM probe skeleton and math-consumer probe are mutually exclusive");
    static_assert(not (kUse2SmProbeSkeleton and kUse2SmEpilogueLocalProbe),
                  "2SM probe skeleton and epilogue-local probe are mutually exclusive");
    static_assert(not (kUse2SmMathConsumerProbe and kUse2SmEpilogueLocalProbe),
                  "2SM bridge modes are mutually exclusive");
    const uint32_t schedule_unit_idx = kUseClusterPageOwnership ? (blockIdx.x / kClusterDim) : blockIdx.x;
    const uint32_t local_page_owner = kUseClusterPageOwnership ? cute::block_rank_in_cluster() : 0;
    const bool is_leader_cta = not kUse2SmMma or local_page_owner == 0;
    const auto warp_idx = cutlass::canonical_warp_idx_sync();
    const auto warpgroup_idx = warp_idx / 4;
    const auto lane_idx = ptx::get_lane_idx();
    constexpr uint32_t kSpecWarpStart = kNumMathWarpGroups * 4;

    if (warp_idx == kSpecWarpStart) {
        cute::prefetch_tma_descriptor(&tensor_map_q);
        cute::prefetch_tma_descriptor(&tensor_map_weights);
        cute::prefetch_tma_descriptor(&tensor_map_kv);
        cute::prefetch_tma_descriptor(&tensor_map_sf_kv);
    }

    static constexpr uint32_t kNumTmemStages = 3;
    static constexpr uint32_t kNumUTCCPAlignedElems = 128;
    static constexpr uint32_t UMMA_M = 128;
    static constexpr uint32_t UMMA_N = BLOCK_Q * kNumHeads;
    static constexpr uint32_t UMMA_K = 32;
    static constexpr uint32_t kNumQKBytesPerToken = kHeadDim;
    static constexpr uint32_t SMEM_Q_SIZE_PER_STAGE = BLOCK_Q * kNumHeads * kNumQKBytesPerToken;
    static constexpr uint32_t SMEM_KV_SIZE_PER_STAGE = SPLIT_KV * kNumQKBytesPerToken;
    static constexpr uint32_t SMEM_SF_KV_SIZE_PER_STAGE = SPLIT_KV * sizeof(float);
    static constexpr uint32_t SMEM_WEIGHT_SIZE_PER_STAGE = BLOCK_Q * kNumHeads * sizeof(reduce_dtype_t);
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    static constexpr uint32_t kChunkSlots = kSplitsPerChunk * kNumPagesPerSplit * kSurvivorsPerPage;
    static constexpr uint32_t kNumMathWarps = kNumMathThreads / 32;
    static constexpr uint32_t kSplitReducerBarrierBaseId = 1;
    static constexpr uint32_t kWarpPartialCount = BLOCK_Q * kNumMathWarps * kSurvivorsPerPage;
    static constexpr uint32_t kSplitTempBytes = kWarpPartialCount * (sizeof(float) + sizeof(int32_t));
    static constexpr uint32_t kClusterConsumerMultiplier = kUse2SmMma ? kClusterDim : 1;
    static constexpr uint32_t kFullOperandArrivalCount = kUse2SmProbeSkeleton ? 2u : 1u;
    static constexpr uint32_t kTmemConsumerArrivalCount =
        kUse2SmContractProbe ? 1u :
        (kUse2SmMathConsumerProbe ? 32u :
        (kUse2SmEpilogueLocalProbe ? 32u :
        (kUse2SmProbeSkeleton ? 32u : (kUse2SmMma ? 128u : (kClusterConsumerMultiplier * 128u)))));

    DG_STATIC_ASSERT(kNumSpecializedThreads == 128 and kNumMathThreads % 128 == 0, "Invalid threads");
    DG_STATIC_ASSERT(PAGE_KV == 64, "Stage-1 page survivor path currently requires PAGE_KV=64");
    DG_STATIC_ASSERT(kSurvivorsPerPage == 2, "Stage-1 survivor paths currently keep top-2 survivors per local unit");
    DG_STATIC_ASSERT(SPLIT_KV == kNumMathWarpGroups * UMMA_M and SPLIT_KV % kNumUTCCPAlignedElems == 0, "Invalid `SPLIT_KV`");

    using SharedStorage = layout::MQALogitsSharedStorage<false, kNumHeads, kHeadDim, BLOCK_Q, SPLIT_KV,
                                                         kNumQStages, kNumKVStages, kNumTmemStages, reduce_dtype_t>;
    extern __shared__ __align__(SharedStorage::kSwizzleAlignment) uint8_t smem_buffer[];
    auto& smem = *reinterpret_cast<SharedStorage*>(smem_buffer);
    auto* split_scores_smem = reinterpret_cast<float*>(smem_buffer + sizeof(SharedStorage));
    auto* split_indices_smem = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(split_scores_smem) + kWarpPartialCount * sizeof(float));

    constexpr uint32_t kNumAccumTmemCols = BLOCK_Q * kNumHeads * kNumTmemStages;
    constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols>();
    DG_STATIC_ASSERT(kNumTmemCols <= 512, "Too many tensor memory");

    if (warp_idx == kSpecWarpStart + 1 and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumQStages; ++ i) {
            smem.full_q_barriers[i].init(kFullOperandArrivalCount);
            smem.empty_q_barriers[i].init(kClusterConsumerMultiplier * (kNumMathThreads + 32));
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumKVStages; ++ i) {
            smem.full_kv_barriers[i].init(kFullOperandArrivalCount);
            smem.empty_kv_barriers[i].init(kClusterConsumerMultiplier * kNumMathThreads);
        }
        #pragma unroll
        for (uint32_t i = 0; i < kNumTmemStages; ++i) {
            smem.full_tmem_barriers[i].init(1);
            smem.empty_tmem_barriers[i].init(kTmemConsumerArrivalCount);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();

    if constexpr (kUse2SmMma)
        comm::cluster_sync_with_relaxed_arrive();

    if (warp_idx == kSpecWarpStart + 2) {
        if constexpr (kUse2SmMma)
            cute::TMEM::Allocator2Sm().allocate(kNumTmemCols, &smem.tmem_ptr_in_smem);
        else
            cute::TMEM::Allocator1Sm().allocate(kNumTmemCols, &smem.tmem_ptr_in_smem);
    }
    if constexpr (kUse2SmMma)
        comm::cluster_sync_with_relaxed_arrive();
    else
        __syncthreads();

    uint32_t seq_k_start[BLOCK_Q], seq_k_end[BLOCK_Q];

    RingPipeline<kNumQStages> q_pipeline;
    RingPipeline<kNumKVStages> kv_pipeline;
    RingPipeline<kNumTmemStages> tmem_pipeline;

    constexpr uint32_t kNumSpecializedRegisters = 56;
    constexpr uint32_t kNumMathRegisters = 224;

    cudaGridDependencySynchronize();

    if constexpr (kUse2SmProbeSkeleton) {
        constexpr uint32_t kQProducerWarp = kSpecWarpStart;
        constexpr uint32_t kKVProducerWarp = kSpecWarpStart + 1;
        constexpr uint32_t kMmaIssueWarp = kSpecWarpStart + 2;
        constexpr uint32_t kInitWarp = kSpecWarpStart + 3;
        constexpr uint32_t kTmemConsumerWarp = 0;

        if (warp_idx == kQProducerWarp or warp_idx == kKVProducerWarp or
            warp_idx == kMmaIssueWarp or warp_idx == kInitWarp)
            cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
        else if (warp_idx < kSpecWarpStart)
            cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        auto scheduler = make_scheduler(schedule_unit_idx, seq_k_start, seq_k_end);
        uint32_t q_block_idx, kv_base, num_kv_splits;
        const bool has_work = scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits) and num_kv_splits > 0;
        const uint32_t q_token_base = has_work ? scheduler.get_q_tma_token_base(q_block_idx) : 0;
        const int page_coord = has_work
            ? scheduler.get_kv_page_coord_by_page_offset(kv_base * kNumPagesPerSplit + local_page_owner)
            : 0;

        if (blockIdx.x == 0 and threadIdx.x == 0) {
            survivor_scores[7] = has_work ? 1.0f : 0.0f;
            survivor_indices[7] = has_work ? static_cast<int32_t>(num_kv_splits) : -7;
        }

        comm::cluster_sync_with_relaxed_arrive();

        if (has_work and warp_idx == kQProducerWarp and cute::elect_one_sync()) {
            tma::copy<kNumQKBytesPerToken, BLOCK_Q * kNumHeads, 0>(
                &tensor_map_q, &smem.full_q_barriers[0],
                smem.smem_q[0], 0, q_token_base * kNumHeads, 2);
            tma::copy<kNumHeads, BLOCK_Q, 0>(
                &tensor_map_weights, &smem.full_q_barriers[0],
                smem.smem_weights[0], 0, q_token_base, 2);
            if (is_leader_cta)
                smem.full_q_barriers[0].arrive_and_expect_tx(2 * (SMEM_Q_SIZE_PER_STAGE + SMEM_WEIGHT_SIZE_PER_STAGE));
            else
                smem.full_q_barriers[0].arrive(0u);
        }
        __syncwarp();

        if (has_work and warp_idx == kInitWarp and is_leader_cta and cute::elect_one_sync()) {
            while (not smem.full_q_barriers[0].try_wait(0)) {}
        }
        __syncwarp();

        comm::cluster_sync_with_relaxed_arrive();

        if (has_work and warp_idx == kKVProducerWarp and cute::elect_one_sync()) {
            tma::copy<kNumQKBytesPerToken, PAGE_KV, 0, typename SharedStorage::qk_dtype_t, true>(
                &tensor_map_kv, &smem.full_kv_barriers[0],
                smem.smem_kv[0], 0, 0, 2, page_coord);
            tma::copy<PAGE_KV, 1, 0>(
                &tensor_map_sf_kv, &smem.full_kv_barriers[0],
                smem.smem_sf_kv[0], 0, page_coord, 2);
            if (is_leader_cta)
                smem.full_kv_barriers[0].arrive_and_expect_tx(2 * (PAGE_KV * kNumQKBytesPerToken + PAGE_KV * sizeof(float)));
            else
                smem.full_kv_barriers[0].arrive(0u);
        }
        __syncwarp();

        if (has_work and warp_idx == kInitWarp and is_leader_cta and cute::elect_one_sync()) {
            while (not smem.full_kv_barriers[0].try_wait(0)) {}
        }
        __syncwarp();

        comm::cluster_sync_with_relaxed_arrive();

        if (has_work and warp_idx == kInitWarp and cute::elect_one_sync()) {
            const auto* kv_smem = reinterpret_cast<const uint8_t*>(smem.smem_kv[0]);
            survivor_scores[local_page_owner] = static_cast<float>(kv_smem[0]);
            survivor_scores[2 + local_page_owner] = smem.smem_sf_kv[0][0];
            survivor_indices[local_page_owner] = page_coord;
        }

        comm::cluster_sync_with_relaxed_arrive();

        if (has_work and warp_idx == kMmaIssueWarp and is_leader_cta) {
            smem.empty_tmem_barriers[0].wait(1);
            ptx::tcgen05_after_thread_sync();

            auto instr_desc = cute::UMMA::make_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float,
                                                          UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
            auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);

            if (cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t k = 0; k < kHeadDim / UMMA_K; ++ k) {
                    auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                        smem.smem_kv[0], 0, k * UMMA_K);
                    auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                        smem.smem_q[0], 0, k * UMMA_K);
                    ptx::SM100_MMA_F8F6F4_2x1SM_SS::fma(a_desc, b_desc, 0, k, runtime_instr_desc);
                }
            }
            __syncwarp();

            constexpr uint16_t kCTAMask = (1 << kClusterDim) - 1;
            cutlass::arch::umma_arrive_multicast_2x1SM(
                reinterpret_cast<uint64_t*>(&smem.full_tmem_barriers[0]), kCTAMask);
            __syncwarp();
        }

        if (has_work and warp_idx == kTmemConsumerWarp and is_leader_cta) {
            smem.full_tmem_barriers[0].wait(0);
            ptx::tcgen05_after_thread_sync();
            ptx::tcgen05_before_thread_sync();
            smem.empty_tmem_barriers[0].arrive(0u);
            __syncwarp();
        }
        __syncwarp();
        comm::cluster_sync_with_relaxed_arrive();

        comm::cluster_sync_with_relaxed_arrive();
        if (warp_idx == kMmaIssueWarp) {
            cute::TMEM::Allocator2Sm().free(0, kNumTmemCols);
        }
        comm::cluster_sync_with_relaxed_arrive();
        return;
    } else if (warp_idx == kSpecWarpStart) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
        if (cute::elect_one_sync()) {
            auto scheduler = make_scheduler(schedule_unit_idx, seq_k_start, seq_k_end);
            uint32_t q_block_idx, kv_base, num_kv_splits;
            while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
                CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
                smem.empty_q_barriers[q_stage_idx].wait(q_phase ^ 1);

                const uint32_t q_token_base = scheduler.get_q_tma_token_base(q_block_idx);
                if constexpr (kUse2SmMma) {
                    tma::copy<kNumQKBytesPerToken, BLOCK_Q * kNumHeads, 0>(
                        &tensor_map_q, &smem.full_q_barriers[q_stage_idx],
                        smem.smem_q[q_stage_idx], 0, q_token_base * kNumHeads, 2);
                    tma::copy<kNumHeads, BLOCK_Q, 0>(
                        &tensor_map_weights, &smem.full_q_barriers[q_stage_idx],
                        smem.smem_weights[q_stage_idx], 0, q_token_base, 2);
                    if (is_leader_cta)
                        smem.full_q_barriers[q_stage_idx].arrive_and_expect_tx(2 * (SMEM_Q_SIZE_PER_STAGE + SMEM_WEIGHT_SIZE_PER_STAGE));
                    else
                        smem.full_q_barriers[q_stage_idx].arrive(0u);
                } else {
                    tma::copy<kNumQKBytesPerToken, BLOCK_Q * kNumHeads, 0>(
                        &tensor_map_q, &smem.full_q_barriers[q_stage_idx],
                        smem.smem_q[q_stage_idx], 0, q_token_base * kNumHeads);
                    tma::copy<kNumHeads, BLOCK_Q, 0>(&tensor_map_weights, &smem.full_q_barriers[q_stage_idx], smem.smem_weights[q_stage_idx], 0, q_token_base);
                    smem.full_q_barriers[q_stage_idx].arrive_and_expect_tx(SMEM_Q_SIZE_PER_STAGE + SMEM_WEIGHT_SIZE_PER_STAGE);
                }
                if constexpr (kUse2SmMma)
                    break;
            }
        }
        __syncwarp();
    } else if (warp_idx == kSpecWarpStart + 1) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();

        auto scheduler = make_scheduler(schedule_unit_idx, seq_k_start, seq_k_end);
        uint32_t cached_kv_page_base = 0;
        uint32_t cached_kv_page_coord = 0;
        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
            cached_kv_page_base = cute::numeric_limits<uint32_t>::max();
            #pragma unroll 1
            for (uint32_t kv_split_idx = 0; kv_split_idx < (kUse2SmMma ? cute::min(num_kv_splits, 1u) : num_kv_splits); ++ kv_split_idx) {
                if constexpr (kUse2SmContractProbe) {
                    const uint32_t kv_page_offset = (kv_base + kv_split_idx) * kNumPagesPerSplit;
                    const int page_coord = scheduler.get_kv_page_coord_by_page_offset(kv_page_offset);

                    CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                    if (cute::elect_one_sync())
                        smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1);
                    __syncwarp();

                    tma::copy<kNumQKBytesPerToken, PAGE_KV, 0, typename SharedStorage::qk_dtype_t, true>(
                        &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx],
                        smem.smem_kv[kv_stage_idx],
                        0, 0, 2, page_coord);
                    tma::copy<PAGE_KV, 1, 0>(
                        &tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx],
                        smem.smem_sf_kv[kv_stage_idx],
                        0, page_coord, 2);
                    if (is_leader_cta)
                        smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(2 * (PAGE_KV * kNumQKBytesPerToken + PAGE_KV * sizeof(float)));
                    else
                        smem.full_kv_barriers[kv_stage_idx].arrive(0u);
                    __syncwarp();
                    continue;
                }

                if constexpr (kUse2SmMma) {
                    const uint32_t kv_page_offset = (kv_base + kv_split_idx) * kNumPagesPerSplit;
                    const int page_coord = scheduler.get_kv_page_coord_by_page_offset(kv_page_offset);

                    CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                    if (cute::elect_one_sync())
                        smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1);
                    __syncwarp();

                    if (cute::elect_one_sync()) {
                        tma::copy<kNumQKBytesPerToken, PAGE_KV, 0, typename SharedStorage::qk_dtype_t, true>(
                            &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx],
                            smem.smem_kv[kv_stage_idx],
                            0, 0, 2, page_coord);
                        tma::copy<PAGE_KV, 1, 0>(
                            &tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx],
                            smem.smem_sf_kv[kv_stage_idx],
                            0, page_coord, 2);
                        if (is_leader_cta)
                            smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(2 * (PAGE_KV * kNumQKBytesPerToken + PAGE_KV * sizeof(float)));
                        else
                            smem.full_kv_barriers[kv_stage_idx].arrive(0u);
                    }
                    __syncwarp();
                    continue;
                }

                const uint32_t kv_page_base = (kv_base + kv_split_idx) * kNumPagesPerSplit;
                if (kv_page_base < cached_kv_page_base or kv_page_base + kNumPagesPerSplit > cached_kv_page_base + 32) {
                    cached_kv_page_base = (kv_page_base / 32) * 32;
                    cached_kv_page_coord = scheduler.get_kv_page_coord_by_page_offset(cached_kv_page_base + lane_idx);
                }

                CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                if (cute::elect_one_sync())
                    smem.empty_kv_barriers[kv_stage_idx].wait(kv_phase ^ 1);
                __syncwarp();

                int page_coords[kNumPagesPerSplit];
                #pragma unroll
                for (uint32_t page_idx = 0; page_idx < kNumPagesPerSplit; ++ page_idx) {
                    const auto src_lane = static_cast<int>(kv_page_base - cached_kv_page_base + page_idx);
                    page_coords[page_idx] = __shfl_sync(0xffffffff, cached_kv_page_coord, src_lane);
                }

                if (cute::elect_one_sync()) {
                    #pragma unroll
                    for (uint32_t page_idx = 0; page_idx < kNumPagesPerSplit; ++ page_idx) {
                        tma::copy<kNumQKBytesPerToken, PAGE_KV, 0, typename SharedStorage::qk_dtype_t, true>(
                            &tensor_map_kv, &smem.full_kv_barriers[kv_stage_idx],
                            smem.smem_kv[kv_stage_idx] + page_idx * PAGE_KV * kNumQKBytesPerToken,
                            0, 0, 1, page_coords[page_idx]);
                        tma::copy<PAGE_KV, 1, 0>(&tensor_map_sf_kv, &smem.full_kv_barriers[kv_stage_idx],
                                                 smem.smem_sf_kv[kv_stage_idx] + page_idx * PAGE_KV,
                                                 0, page_coords[page_idx]);
                    }
                    smem.full_kv_barriers[kv_stage_idx].arrive_and_expect_tx(SMEM_KV_SIZE_PER_STAGE + SMEM_SF_KV_SIZE_PER_STAGE);
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kSpecWarpStart + 2) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
        DG_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&smem.tmem_ptr_in_smem) == 0);

        auto scheduler = make_scheduler(schedule_unit_idx, seq_k_start, seq_k_end);
        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
            const uint32_t capped_num_kv_splits = kUse2SmMma ? cute::min(num_kv_splits, 1u) : num_kv_splits;
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            smem.full_q_barriers[q_stage_idx].wait(q_phase);

            for (uint32_t kv_split_idx = 0; kv_split_idx < (kUse2SmMma ? cute::min(num_kv_splits, 1u) : num_kv_splits); ++ kv_split_idx) {
                CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx, kv_phase);
                smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);

                if constexpr (kUse2SmMma) {
                    if (not is_leader_cta)
                        continue;
                }

                auto instr_desc = cute::UMMA::make_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float,
                                                              UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
                auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);
                #pragma unroll
                for (uint32_t i = 0; i < kNumMathWarpGroups; ++ i) {
                    CUTE_TIE_DECL(tmem_pipeline.advance(), tmem_stage_idx, tmem_phase);
                    uint32_t tmem_addr = tmem_stage_idx * UMMA_N;

                    smem.empty_tmem_barriers[tmem_stage_idx].wait(tmem_phase ^ 1);
                    ptx::tcgen05_after_thread_sync();

                    if (cute::elect_one_sync()) {
                        #pragma unroll
                        for (uint32_t k = 0; k < kHeadDim / UMMA_K; ++ k) {
                            auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                                smem.smem_kv[kv_stage_idx], i * UMMA_M, k * UMMA_K);
                            auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                                smem.smem_q[q_stage_idx], 0, k * UMMA_K);
                            if constexpr (kUse2SmMma)
                                ptx::SM100_MMA_F8F6F4_2x1SM_SS::fma(a_desc, b_desc, tmem_addr, k, runtime_instr_desc);
                            else
                                ptx::SM100_MMA_F8F6F4_SS::fma(a_desc, b_desc, tmem_addr, k, runtime_instr_desc);
                        }
                    }
                    __syncwarp();

                    if constexpr (kUse2SmMma) {
                        constexpr uint16_t kCTAMask = (1 << kClusterDim) - 1;
                        cutlass::arch::umma_arrive_multicast_2x1SM(
                            reinterpret_cast<uint64_t*>(&smem.full_tmem_barriers[tmem_stage_idx]), kCTAMask);
                        __syncwarp();
                    } else if (cute::elect_one_sync()) {
                        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];"
                                     ::"r"(cute::cast_smem_ptr_to_uint(&smem.full_tmem_barriers[tmem_stage_idx])));
                    }
                }
            }
            smem.empty_q_barriers[q_stage_idx].arrive();
            if constexpr (kUse2SmMma)
                break;
        }
    } else if (warp_idx == kSpecWarpStart + 3) {
        cutlass::arch::warpgroup_reg_dealloc<kNumSpecializedRegisters>();
    } else if (warp_idx < kSpecWarpStart) {
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        const auto math_warpgroup_idx = warpgroup_idx;
        const auto math_thread_idx = warp_idx * 32 + lane_idx;
        DG_STATIC_ASSERT(kNumMathWarpGroups <= kNumTmemStages, "Math warp groups exceed TMEM stages");
        tmem_pipeline.advance(math_warpgroup_idx);

        constexpr bool kIsReduceBF16 = not cute::is_same_v<reduce_dtype_t, float>;
        DG_STATIC_ASSERT(not kIsReduceBF16 or kNumHeads % 2 == 0, "bf16 weights need even kNumHeads");
        DG_STATIC_ASSERT(kNumHeads == 4 or kNumHeads == 8 or kNumHeads == 16 or kNumHeads == 32 or kNumHeads == 64,
                         "Unsupported TMEM load size");
        using weights_reg_dtype_t = cute::conditional_t<kIsReduceBF16, nv_bfloat162, float2>;
        constexpr uint32_t kNumWeightsRegPerToken = kNumHeads / 2;
        weights_reg_dtype_t weights[BLOCK_Q][kNumWeightsRegPerToken];
        uint32_t row_indices[BLOCK_Q];
        uint32_t row_context_lens[BLOCK_Q];
        float accum[kNumHeads];

        auto tmem_load_no_fence = [](auto num_elems_t, const uint32_t& addr, float* load_dst) {
            constexpr uint32_t N = decltype(num_elems_t)::value;
            using Loader = cute::conditional_t<N == 2,  cute::SM100_TMEM_LOAD_32dp32b2x,
                           cute::conditional_t<N == 4,  cute::SM100_TMEM_LOAD_32dp32b4x,
                           cute::conditional_t<N == 8,  cute::SM100_TMEM_LOAD_32dp32b8x,
                           cute::conditional_t<N == 16, cute::SM100_TMEM_LOAD_32dp32b16x,
                           cute::conditional_t<N == 32, cute::SM100_TMEM_LOAD_32dp32b32x,
                                                        cute::SM100_TMEM_LOAD_32dp32b64x>>>>>;
            [&]<size_t... Is>(cute::index_sequence<Is...>) {
                Loader::copy(addr, reinterpret_cast<uint32_t*>(load_dst)[Is]...);
            }(cute::make_index_sequence<N>{});
        };

        auto scheduler = make_scheduler(schedule_unit_idx, seq_k_start, seq_k_end);
        uint32_t q_block_idx, kv_base, num_kv_splits;
        while (scheduler.next_q_block(q_block_idx, kv_base, num_kv_splits)) {
            constexpr bool kUseLeaderOnlyOperandWaits =
                kUse2SmMma and (kUse2SmContractProbe or kUse2SmMathConsumerProbe or kUse2SmEpilogueLocalProbe);
            const uint32_t capped_num_kv_splits = kUse2SmMma ? cute::min(num_kv_splits, 1u) : num_kv_splits;
            CUTE_TIE_DECL(q_pipeline.advance(), q_stage_idx, q_phase);
            if constexpr (kUseLeaderOnlyOperandWaits) {
                if (is_leader_cta)
                    smem.full_q_barriers[q_stage_idx].wait(q_phase);
            } else {
                smem.full_q_barriers[q_stage_idx].wait(q_phase);
            }

            if constexpr (kUse2SmContractProbe) {
                // Keep Q/KV producer participation intact across both CTAs, but reduce the
                // TMEM consumer side to the narrowest plausible 2SM contract: leader CTA,
                // warp 0 only, and SM0-style empty-barrier release.
                const bool participates_in_tmem_probe = is_leader_cta and warp_idx == 0;

                for (uint32_t kv_split_idx = 0; kv_split_idx < capped_num_kv_splits; ++kv_split_idx) {
                    CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx_local, kv_phase);
                    const uint32_t kv_stage_idx = kv_stage_idx_local;
                    if constexpr (kUseLeaderOnlyOperandWaits) {
                        if (is_leader_cta)
                            smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
                    } else {
                        smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
                    }
                    smem.empty_kv_barriers[kv_stage_idx].arrive();

                    CUTE_TIE_DECL(tmem_pipeline.advance(kNumMathWarpGroups), tmem_stage_idx, tmem_phase);
                    if (participates_in_tmem_probe) {
                        smem.full_tmem_barriers[tmem_stage_idx].wait(tmem_phase);
                        ptx::tcgen05_after_thread_sync();
                        if (cute::elect_one_sync()) {
                            ptx::tcgen05_before_thread_sync();
                            cutlass::arch::umma_arrive_2x1SM_sm0(
                                reinterpret_cast<uint64_t*>(&smem.empty_tmem_barriers[tmem_stage_idx]));
                        }
                        __syncwarp();
                    }
                }

                smem.empty_q_barriers[q_stage_idx].arrive();
                if constexpr (kUse2SmMma)
                    break;
                continue;
            }

            if constexpr (kUse2SmMathConsumerProbe) {
                const bool participates_in_tmem_probe = is_leader_cta and warp_idx == 0;

                for (uint32_t kv_split_idx = 0; kv_split_idx < capped_num_kv_splits; ++kv_split_idx) {
                    CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx_local, kv_phase);
                    const uint32_t kv_stage_idx = kv_stage_idx_local;
                    if constexpr (kUseLeaderOnlyOperandWaits) {
                        if (is_leader_cta)
                            smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
                    } else {
                        smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
                    }
                    smem.empty_kv_barriers[kv_stage_idx].arrive();

                    CUTE_TIE_DECL(tmem_pipeline.advance(kNumMathWarpGroups), tmem_stage_idx, tmem_phase);
                    if (participates_in_tmem_probe) {
                        smem.full_tmem_barriers[tmem_stage_idx].wait(tmem_phase);
                        ptx::tcgen05_after_thread_sync();
                        if (cute::elect_one_sync()) {
                            // Internal-only breadcrumb: confirm the math-side consumer probe
                            // reached TMEM wait/release under the real 2SM producer/MMA path.
                            survivor_scores[4] = 2.0f;
                            ptx::tcgen05_before_thread_sync();
                            cutlass::arch::umma_arrive_2x1SM_sm0(
                                reinterpret_cast<uint64_t*>(&smem.empty_tmem_barriers[tmem_stage_idx]));
                            survivor_scores[5] = 3.0f;
                        }
                        __syncwarp();
                    }
                }

                smem.empty_q_barriers[q_stage_idx].arrive();
                if constexpr (kUse2SmMma)
                    break;
                continue;
            }

            if constexpr (kUse2SmEpilogueLocalProbe) {
                const bool owner_half_warp = is_leader_cta and warp_idx < 2;
                const bool leader_tmem_participant = owner_half_warp;
                constexpr uint32_t kOwnerHalfBarrierId = kSplitReducerBarrierBaseId;

                const auto run_owner_only_probe = [&](auto num_valid_tokens_t) {
                    constexpr uint32_t kNumValidTokens = decltype(num_valid_tokens_t)::value;

                    if (is_leader_cta) {
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumValidTokens; ++i) {
                            const auto smem_weights_row = smem.smem_weights[q_stage_idx] + i * kNumHeads;
                            row_indices[i] = scheduler.get_logits_row(q_block_idx, i);
                            row_context_lens[i] = scheduler.get_row_context_len(q_block_idx, i);
                            if constexpr (kIsReduceBF16) {
                                const auto packed_row = reinterpret_cast<const uint32_t*>(smem_weights_row);
                                #pragma unroll
                                for (uint32_t j = 0; j < kNumHeads / 2; ++j) {
                                    const auto packed = ptx::ld_shared(packed_row + j);
                                    weights[i][j] = ptx::exchange(*reinterpret_cast<const nv_bfloat162*>(&packed), 0);
                                }
                            } else {
                                const auto packed_row = reinterpret_cast<const float2*>(smem_weights_row);
                                #pragma unroll
                                for (uint32_t j = 0; j < kNumHeads / 2; ++j)
                                    weights[i][j] = reinterpret_cast<const float2*>(&packed_row[j])[0];
                            }
                        }
                    }

                    for (uint32_t kv_split_idx = 0; kv_split_idx < capped_num_kv_splits; ++kv_split_idx) {
                        const uint32_t absolute_split = kv_base + kv_split_idx;
                        const uint32_t chunk_idx = absolute_split / kSplitsPerChunk;
                        const uint32_t split_in_chunk = absolute_split % kSplitsPerChunk;
                        const uint32_t slot_base = split_in_chunk * (kNumPagesPerSplit * kSurvivorsPerPage);

                        CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx_local, kv_phase);
                        const uint32_t kv_stage_idx = kv_stage_idx_local;
                        if constexpr (kUseLeaderOnlyOperandWaits) {
                            if (is_leader_cta)
                                smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
                        } else {
                            smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
                        }

                        const uint32_t local_token_idx = warp_idx * 32 + lane_idx;
                        const uint32_t kv_offset = absolute_split * SPLIT_KV + local_token_idx;
                        const reduce_dtype_t scale_kv = owner_half_warp
                            ? static_cast<reduce_dtype_t>(ptx::ld_shared(smem.smem_sf_kv[kv_stage_idx] + local_token_idx))
                            : reduce_dtype_t(0);
                        smem.empty_kv_barriers[kv_stage_idx].arrive();

                        CUTE_TIE_DECL(tmem_pipeline.advance(kNumMathWarpGroups), tmem_stage_idx, tmem_phase);
                        if (leader_tmem_participant) {
                            if (warp_idx == 0 and lane_idx == 0)
                                survivor_scores[4] = 1.0f;
                            smem.full_tmem_barriers[tmem_stage_idx].wait(tmem_phase);
                            ptx::tcgen05_after_thread_sync();
                            if (warp_idx == 0 and lane_idx == 0)
                                survivor_scores[5] = 3.0f;
                        }

                        if (owner_half_warp) {
                            uint32_t tmem_row_addr = tmem_stage_idx * UMMA_N;
                            #pragma unroll
                            for (uint32_t row_idx = 0; row_idx < kNumValidTokens; ++row_idx) {
                                tmem_load_no_fence(cute::Int<kNumHeads>{}, tmem_row_addr, accum);
                                cutlass::arch::fence_view_async_tmem_load();
                                tmem_row_addr += kNumHeads;

                                reduce_dtype_t reduced;
                                if constexpr (kIsReduceBF16) {
                                    auto sum_0 = __floats2bfloat162_rn(0.0f, 0.0f);
                                    auto sum_1 = __floats2bfloat162_rn(0.0f, 0.0f);
                                    const auto transform = [&](const uint32_t& j, const nv_bfloat162& sum) {
                                        const auto a = ptx::cvt_relu_bf16x2_f32(make_float2(accum[j], accum[j + 1]));
                                        const auto b = weights[row_idx][j / 2];
                                        return __hfma2(a, b, sum);
                                    };

                                    #pragma unroll
                                    for (uint32_t j = 0; j < kNumHeads; j += 4) {
                                        sum_0 = transform(j, sum_0);
                                        sum_1 = transform(j + 2, sum_1);
                                    }

                                    auto sum = __hadd2_rn(sum_0, sum_1);
                                    reduced = __hadd_rn(sum.x, sum.y);
                                } else {
                                    auto sum_0 = make_float2(0, 0);
                                    auto sum_1 = make_float2(0, 0);
                                    const auto transform = [&](const uint32_t& j, const float2& sum) {
                                        auto a_0 = make_float2(accum[j], accum[j + 1]);
                                        auto a_1 = make_float2(fabsf(accum[j]), fabsf(accum[j + 1]));
                                        auto b = weights[row_idx][j / 2];
                                        return __ffma2_rn(__fadd2_rn(a_0, a_1), b, sum);
                                    };

                                    #pragma unroll
                                    for (uint32_t j = 0; j < kNumHeads; j += 4) {
                                        sum_0 = transform(j, sum_0);
                                        sum_1 = transform(j + 2, sum_1);
                                    }

                                    auto sum = __fadd2_rn(sum_0, sum_1);
                                    reduced = (sum.x + sum.y) / 2;
                                }

                                const bool is_valid = kv_offset < row_context_lens[row_idx];
                                float best_0 = is_valid ? static_cast<float>(reduced * scale_kv) : -INFINITY;
                                float best_1 = -INFINITY;
                                int32_t index_0 = is_valid ? static_cast<int32_t>(kv_offset) : -1;
                                int32_t index_1 = -1;
                                warp_reduce_top2(best_0, index_0, best_1, index_1);

                                const uint32_t half_slot_base = row_idx * 4 + warp_idx * 2;
                                if (lane_idx == 0) {
                                    reinterpret_cast<float2*>(split_scores_smem + half_slot_base)[0] = make_float2(best_0, best_1);
                                    reinterpret_cast<int2*>(split_indices_smem + half_slot_base)[0] = make_int2(index_0, index_1);
                                    if (row_idx == 0) {
                                        reinterpret_cast<float2*>(survivor_scores + 8 + warp_idx * 2)[0] = make_float2(best_0, best_1);
                                        reinterpret_cast<int2*>(survivor_indices + 8 + warp_idx * 2)[0] = make_int2(index_0, index_1);
                                    }
                                }
                                cutlass::arch::NamedBarrier(64, kOwnerHalfBarrierId).sync();

                                if (warp_idx == 1 and lane_idx == 0) {
                                    float page_best_0 = -INFINITY;
                                    float page_best_1 = -INFINITY;
                                    int32_t page_index_0 = -1;
                                    int32_t page_index_1 = -1;
                                    merge_top2_sorted_pairs(split_scores_smem[row_idx * 4 + 0], split_indices_smem[row_idx * 4 + 0],
                                                            split_scores_smem[row_idx * 4 + 1], split_indices_smem[row_idx * 4 + 1],
                                                            split_scores_smem[row_idx * 4 + 2], split_indices_smem[row_idx * 4 + 2],
                                                            split_scores_smem[row_idx * 4 + 3], split_indices_smem[row_idx * 4 + 3],
                                                            page_best_0, page_index_0, page_best_1, page_index_1);
                                    const uint64_t row_offset =
                                        static_cast<uint64_t>(row_indices[row_idx]) * survivor_row_stride +
                                        static_cast<uint64_t>(chunk_idx) * survivor_chunk_stride +
                                        slot_base;
                                    reinterpret_cast<float2*>(survivor_scores + row_offset)[0] = make_float2(page_best_0, page_best_1);
                                    reinterpret_cast<int2*>(survivor_indices + row_offset)[0] = make_int2(page_index_0, page_index_1);
                                    if (row_idx == 0) {
                                        reinterpret_cast<float2*>(survivor_scores + 16)[0] = make_float2(page_best_0, page_best_1);
                                        reinterpret_cast<int2*>(survivor_indices + 16)[0] = make_int2(page_index_0, page_index_1);
                                        survivor_scores[6] = page_best_0;
                                    }
                                }
                                cutlass::arch::NamedBarrier(64, kOwnerHalfBarrierId).sync();
                            }
                        }

                        if (is_leader_cta and warp_idx == 0) {
                            ptx::tcgen05_before_thread_sync();
                            smem.empty_tmem_barriers[tmem_stage_idx].arrive(0u);
                            if (lane_idx == 0)
                                survivor_scores[7] = 8.0f;
                        }
                        __syncwarp();
                    }
                };

                if constexpr (decltype(scheduler)::kHasPartialBlock)
                    dispatch_num_block_tokens<BLOCK_Q>(scheduler.get_num_block_tokens(q_block_idx), run_owner_only_probe);
                else
                    run_owner_only_probe(cute::Int<BLOCK_Q>{});

                smem.empty_q_barriers[q_stage_idx].arrive();
                if constexpr (kUse2SmMma)
                    break;
                continue;
            }

            const auto process_q_block = [&](auto num_valid_tokens_t) {
                constexpr uint32_t kNumValidTokens = decltype(num_valid_tokens_t)::value;

                #pragma unroll
                for (uint32_t i = 0; i < kNumValidTokens; ++ i) {
                    const auto smem_weights_row = smem.smem_weights[q_stage_idx] + i * kNumHeads;
                    row_indices[i] = scheduler.get_logits_row(q_block_idx, i);
                    row_context_lens[i] = scheduler.get_row_context_len(q_block_idx, i);
                    if constexpr (kIsReduceBF16) {
                        const auto packed_row = reinterpret_cast<const uint32_t*>(smem_weights_row);
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumHeads / 2; ++ j) {
                            const auto packed = ptx::ld_shared(packed_row + j);
                            weights[i][j] = ptx::exchange(*reinterpret_cast<const nv_bfloat162*>(&packed), 0);
                        }
                    } else {
                        const auto packed_row = reinterpret_cast<const float2*>(smem_weights_row);
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumHeads / 2; ++ j)
                            weights[i][j] = reinterpret_cast<const float2*>(&packed_row[j])[0];
                    }
                }

                for (uint32_t kv_split_idx = 0; kv_split_idx < capped_num_kv_splits; ++ kv_split_idx) {
                    const uint32_t absolute_split = kv_base + kv_split_idx;
                    const uint32_t chunk_idx = absolute_split / kSplitsPerChunk;
                    const uint32_t split_in_chunk = absolute_split % kSplitsPerChunk;
                    const uint32_t local_page_warp_idx = kUse2SmMma ? warp_idx : (warp_idx % 2u);
                    const bool reducer_warp_active = not kUse2SmMma or warp_idx < 2;
                    const uint32_t local_token_idx = kUse2SmMma ? (local_page_warp_idx * 32 + lane_idx) : math_thread_idx;
                    const uint32_t slot_base = split_in_chunk *
                        (kEmitWarpLocalSurvivors ? ((kUse2SmMma ? 2u : kNumMathWarps) * kSurvivorsPerPage)
                                                 : (kNumPagesPerSplit * kSurvivorsPerPage));
                    const uint32_t kv_offset = kUse2SmMma
                        ? (absolute_split * SPLIT_KV + local_page_owner * PAGE_KV + local_token_idx)
                        : scheduler.get_logits_col(kv_base, kv_split_idx, math_thread_idx);
                    const uint32_t page_in_split = kUse2SmMma ? local_page_owner : (warp_idx / 2);
                    const uint32_t page_barrier_id = kSplitReducerBarrierBaseId + (kUse2SmMma ? 0u : page_in_split);
                    const uint64_t split_output_base = static_cast<uint64_t>(chunk_idx) * survivor_chunk_stride +
                                                       slot_base +
                                                       (kEmitWarpLocalSurvivors
                                                            ? (kUse2SmMma ? local_page_warp_idx : warp_idx) * kSurvivorsPerPage
                                                            : page_in_split * kSurvivorsPerPage);

                    CUTE_TIE_DECL(kv_pipeline.advance(), kv_stage_idx_local, kv_phase);
                    const uint32_t kv_stage_idx = kv_stage_idx_local;
                    smem.full_kv_barriers[kv_stage_idx].wait(kv_phase);
                    if constexpr (kUse2SmMma) {
                        if (not reducer_warp_active) {
                            smem.empty_kv_barriers[kv_stage_idx].arrive();
                            continue;
                        }
                    }
                    const uint32_t scale_idx = kUse2SmMma ? local_token_idx : math_thread_idx;
                    const reduce_dtype_t scale_kv = static_cast<reduce_dtype_t>(ptx::ld_shared(smem.smem_sf_kv[kv_stage_idx] + scale_idx));

                    CUTE_TIE_DECL(tmem_pipeline.advance(kNumMathWarpGroups), tmem_stage_idx, tmem_phase);
                    smem.full_tmem_barriers[tmem_stage_idx].wait(tmem_phase);
                    ptx::tcgen05_after_thread_sync();
                    smem.empty_kv_barriers[kv_stage_idx].arrive();

                    uint32_t tmem_row_addr = tmem_stage_idx * UMMA_N;
                    // Odd page-owner lanes keep their own row partial live so the final merge
                    // only reloads the even-warp side from shared scratch.
                    float odd_best_0 = -INFINITY;
                    float odd_best_1 = -INFINITY;
                    int32_t odd_index_0 = -1;
                    int32_t odd_index_1 = -1;

                    #pragma unroll
                    for (uint32_t i = 0; i < kNumValidTokens; ++ i) {
                        const uint32_t row_idx = i;
                        tmem_load_no_fence(cute::Int<kNumHeads>{}, tmem_row_addr, accum);
                        cutlass::arch::fence_view_async_tmem_load();
                        tmem_row_addr += kNumHeads;

                        reduce_dtype_t reduced;
                        if constexpr (kIsReduceBF16) {
                            auto sum_0 = __floats2bfloat162_rn(0.0f, 0.0f);
                            auto sum_1 = __floats2bfloat162_rn(0.0f, 0.0f);
                            const auto transform = [&](const uint32_t& j, const nv_bfloat162& sum) {
                                const auto a = ptx::cvt_relu_bf16x2_f32(make_float2(accum[j], accum[j + 1]));
                                const auto b = weights[row_idx][j / 2];
                                return __hfma2(a, b, sum);
                            };

                            #pragma unroll
                            for (uint32_t j = 0; j < kNumHeads; j += 4) {
                                sum_0 = transform(j, sum_0);
                                sum_1 = transform(j + 2, sum_1);
                            }

                            auto sum = __hadd2_rn(sum_0, sum_1);
                            reduced = __hadd_rn(sum.x, sum.y);
                        } else {
                            auto sum_0 = make_float2(0, 0);
                            auto sum_1 = make_float2(0, 0);
                            const auto transform = [&](const uint32_t& j, const float2& sum) {
                                auto a_0 = make_float2(accum[j], accum[j + 1]);
                                auto a_1 = make_float2(fabsf(accum[j]), fabsf(accum[j + 1]));
                                auto b = weights[row_idx][j / 2];
                                return __ffma2_rn(__fadd2_rn(a_0, a_1), b, sum);
                            };

                            #pragma unroll
                            for (uint32_t j = 0; j < kNumHeads; j += 4) {
                                sum_0 = transform(j, sum_0);
                                sum_1 = transform(j + 2, sum_1);
                            }

                            auto sum = __fadd2_rn(sum_0, sum_1);
                            reduced = (sum.x + sum.y) / 2;
                        }

                        const bool is_valid = kv_offset < row_context_lens[row_idx];
                        float best_0 = is_valid ? static_cast<float>(reduced * scale_kv) : -INFINITY;
                        float best_1 = -INFINITY;
                        int32_t index_0 = is_valid ? static_cast<int32_t>(kv_offset) : -1;
                        int32_t index_1 = -1;

                        warp_reduce_top2(best_0, index_0, best_1, index_1);

                        if constexpr (kEmitWarpLocalSurvivors) {
                            if (lane_idx == 0) {
                                const uint64_t row_offset =
                                    static_cast<uint64_t>(row_indices[row_idx]) * survivor_row_stride +
                                    split_output_base;
                                reinterpret_cast<float2*>(survivor_scores + row_offset)[0] = make_float2(best_0, best_1);
                                reinterpret_cast<int2*>(survivor_indices + row_offset)[0] = make_int2(index_0, index_1);
                            }
                        } else {
                            if (reducer_warp_active and local_page_warp_idx == 1 and lane_idx == row_idx) {
                                odd_best_0 = best_0;
                                odd_best_1 = best_1;
                                odd_index_0 = index_0;
                                odd_index_1 = index_1;
                            }
                            if (reducer_warp_active and lane_idx == 0) {
                                const uint32_t warp_slot_base =
                                    (row_idx * (kUse2SmMma ? 2u : kNumMathWarps) +
                                     (kUse2SmMma ? local_page_warp_idx : warp_idx)) * kSurvivorsPerPage;
                                reinterpret_cast<float2*>(split_scores_smem + warp_slot_base)[0] = make_float2(best_0, best_1);
                                reinterpret_cast<int2*>(split_indices_smem + warp_slot_base)[0] = make_int2(index_0, index_1);
                            }
                        }
                    }
                    ptx::tcgen05_before_thread_sync();
                    if constexpr (kUse2SmMma) {
                        cutlass::arch::umma_arrive_2x1SM_sm0(
                            reinterpret_cast<uint64_t*>(&smem.empty_tmem_barriers[tmem_stage_idx]));
                    } else {
                        smem.empty_tmem_barriers[tmem_stage_idx].arrive();
                    }

                    if constexpr (not kEmitWarpLocalSurvivors) {
                        // The try-38 page merge contract requires the full 64-thread page team
                        // to reach both barriers; narrowing the caller set deadlocks even if the
                        // barrier count is restored.
                        if (reducer_warp_active)
                            cutlass::arch::NamedBarrier(64, page_barrier_id).sync();

                        if (reducer_warp_active and local_page_warp_idx == 1 and lane_idx < kNumValidTokens) {
                            const uint32_t row_idx = lane_idx;
                            float page_best_0 = -INFINITY;
                            float page_best_1 = -INFINITY;
                            int32_t page_index_0 = -1;
                            int32_t page_index_1 = -1;
                            const uint32_t warp_slot_base =
                                (row_idx * (kUse2SmMma ? 2u : kNumMathWarps) +
                                 (kUse2SmMma ? local_page_warp_idx : warp_idx)) * kSurvivorsPerPage;
                            const auto even_scores = reinterpret_cast<const float2*>(split_scores_smem + warp_slot_base - kSurvivorsPerPage)[0];
                            const auto even_indices = reinterpret_cast<const int2*>(split_indices_smem + warp_slot_base - kSurvivorsPerPage)[0];
                            merge_top2_sorted_pairs(even_scores.x, even_indices.x,
                                                    even_scores.y, even_indices.y,
                                                    odd_best_0, odd_index_0,
                                                    odd_best_1, odd_index_1,
                                                    page_best_0, page_index_0, page_best_1, page_index_1);
                            const uint64_t row_offset =
                                static_cast<uint64_t>(row_indices[row_idx]) * survivor_row_stride +
                                split_output_base;
                            reinterpret_cast<float2*>(survivor_scores + row_offset)[0] = make_float2(page_best_0, page_best_1);
                            reinterpret_cast<int2*>(survivor_indices + row_offset)[0] = make_int2(page_index_0, page_index_1);
                        }

                        if (reducer_warp_active)
                            cutlass::arch::NamedBarrier(64, page_barrier_id).sync();
                    }
                }
            };

            if constexpr (decltype(scheduler)::kHasPartialBlock)
                dispatch_num_block_tokens<BLOCK_Q>(scheduler.get_num_block_tokens(q_block_idx), process_q_block);
            else
                process_q_block(cute::Int<BLOCK_Q>{});

            smem.empty_q_barriers[q_stage_idx].arrive();
            if constexpr (kUse2SmMma)
                break;
        }

        cutlass::arch::NamedBarrier(kNumMathThreads, 0).sync();
        if constexpr (kUse2SmMma)
            comm::cluster_sync_with_relaxed_arrive();
        else
            __syncthreads();
        if (warp_idx == 0) {
            if constexpr (kUse2SmMma)
                cute::TMEM::Allocator2Sm().free(0, kNumTmemCols);
            else
                cute::TMEM::Allocator1Sm().free(0, kNumTmemCols);
        }
    }
}

template <uint32_t kTokensPerRequest, uint32_t kNumHeads,
          uint32_t kHeadDim, uint32_t PAGE_KV,
          bool kIsContextLens2D, bool kIsVarlen,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t SPLIT_KV, uint32_t kSplitsPerChunk, uint32_t kSurvivorsPerPage,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename reduce_dtype_t = float,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_GLOBAL __launch_bounds__(kNumSpecializedThreads + kNumMathThreads, 1)
void sm100_paged_mqa_page_survivor(const uint32_t num_q_tokens_total,
                                   const uint32_t survivor_row_stride,
                                   const uint32_t survivor_chunk_stride,
                                   const uint32_t block_table_stride,
                                   const uint32_t* context_lens,
                                   float* survivor_scores,
                                   int32_t* survivor_indices,
                                   const uint32_t* block_table,
                                   const uint32_t* indices,
                                   const uint32_t* schedule_meta,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
                                   const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    DG_STATIC_ASSERT(SPLIT_KV == PAGE_KV * kNumPagesPerSplit, "Invalid split/page size");

    const auto make_scheduler = [&](const uint32_t& sm_idx, uint32_t* /*seq_k_start*/, uint32_t* /*seq_k_end*/) {
        return sched::SM100PagedMQALogitsScheduler<kTokensPerRequest, kIsContextLens2D, kIsVarlen,
                                                   kNumHeads, SPLIT_KV, PAGE_KV, kSplitsPerChunk, true>(
            sm_idx, context_lens, schedule_meta, indices,
            block_table, block_table_stride, num_q_tokens_total);
    };

    sm100_paged_mqa_page_survivor_core_impl<kNumHeads, kHeadDim, kIsContextLens2D, kIsVarlen,
                                            BLOCK_Q, PAGE_KV, SPLIT_KV, kSplitsPerChunk, kSurvivorsPerPage,
                                            kNumQStages, kNumKVStages,
                                            kNumSpecializedThreads, kNumMathThreads,
                                            reduce_dtype_t, decltype(make_scheduler), kNumMathWarpGroups>(
        survivor_row_stride, survivor_chunk_stride, survivor_scores, survivor_indices,
        tensor_map_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights,
        make_scheduler);
}

template <uint32_t kTokensPerRequest, uint32_t kNumHeads,
          uint32_t kHeadDim, uint32_t PAGE_KV,
          bool kIsContextLens2D, bool kIsVarlen,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t SPLIT_KV, uint32_t kSplitsPerChunk,
          uint32_t kClusterDim,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          bool kUseIdleMathOperandLoop = false,
          bool kUseMathFullQWait = true,
          bool kUseMathFullKvWait = true,
          bool kUseMathEmptyKvArrive = true,
          bool kUseMathEmptyQArrive = true,
          bool kUseMathTmemConsumer = false,
          bool kUseMathTmemLoadSample = false,
          bool kUseMathHalfPageReducer = false,
          bool kUseLeaderCtaMathOnly = false,
          uint32_t kNumThreads = kNumSpecializedThreads + kNumMathThreads>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1)
void sm100_paged_mqa_clustered_2sm_core_topology_contract_probe(
    const uint32_t /*num_q_tokens_total*/,
    const uint32_t /*survivor_row_stride*/,
    const uint32_t /*survivor_chunk_stride*/,
    const uint32_t /*block_table_stride*/,
    const uint32_t* /*context_lens*/,
    float* survivor_scores,
    int32_t* survivor_indices,
    const uint32_t* block_table,
    const uint32_t* /*indices*/,
    const uint32_t* /*schedule_meta*/,
    const __grid_constant__ cute::TmaDescriptor tensor_map_q,
    const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
    const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
    const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;
    static constexpr uint32_t kNumQKBytesPerToken = kHeadDim;
    static constexpr uint32_t kQLoadBytes = BLOCK_Q * kNumHeads * kNumQKBytesPerToken;
    static constexpr uint32_t kWeightLoadBytes = BLOCK_Q * kNumHeads * sizeof(float);
    static constexpr uint32_t UMMA_M = 128;
    static constexpr uint32_t UMMA_N = BLOCK_Q * kNumHeads;
    static constexpr uint32_t UMMA_K = 32;
    static constexpr uint32_t kSpecWarpStart = kNumMathThreads / 32;
    static constexpr uint32_t kProducerWarp = kSpecWarpStart;
    static constexpr uint32_t kAllocMmaWarp = kSpecWarpStart + 1;
    static constexpr uint32_t kConsumerWarp = kSpecWarpStart + 2;
    static constexpr uint32_t kInitWarp = kSpecWarpStart + 3;
    static constexpr uint32_t kTmemStages = 1;

    DG_STATIC_ASSERT(PAGE_KV == 64, "Core-topology 2SM contract probe expects PAGE_KV=64");
    DG_STATIC_ASSERT(kClusterDim == 2, "Core-topology 2SM contract probe expects 2-CTA clusters");
    DG_STATIC_ASSERT(kNumSpecializedThreads == 128 and kNumMathThreads == 128,
                     "Core-topology 2SM contract probe expects the survivor core thread topology");

    using SharedStorage = layout::MQALogitsSharedStorage<false, kNumHeads, kHeadDim, BLOCK_Q, SPLIT_KV,
                                                         kNumQStages, kNumKVStages, kTmemStages, float>;
    extern __shared__ __align__(SharedStorage::kSwizzleAlignment) uint8_t smem_buffer[];
    auto& smem = *reinterpret_cast<SharedStorage*>(smem_buffer);
    __shared__ float owner_half_scores[BLOCK_Q * 4];
    __shared__ int32_t owner_half_indices[BLOCK_Q * 4];

    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();
    const uint32_t local_cta_rank = cute::block_rank_in_cluster();

    auto tmem_load_no_fence = [](auto num_elems_t, const uint32_t& addr, float* load_dst) {
        constexpr uint32_t N = decltype(num_elems_t)::value;
        using Loader = cute::conditional_t<N == 2,  cute::SM100_TMEM_LOAD_32dp32b2x,
                       cute::conditional_t<N == 4,  cute::SM100_TMEM_LOAD_32dp32b4x,
                       cute::conditional_t<N == 8,  cute::SM100_TMEM_LOAD_32dp32b8x,
                       cute::conditional_t<N == 16, cute::SM100_TMEM_LOAD_32dp32b16x,
                       cute::conditional_t<N == 32, cute::SM100_TMEM_LOAD_32dp32b32x,
                                                    cute::SM100_TMEM_LOAD_32dp32b64x>>>>>;
        [&]<size_t... Is>(cute::index_sequence<Is...>) {
            Loader::copy(addr, reinterpret_cast<uint32_t*>(load_dst)[Is]...);
        }(cute::make_index_sequence<N>{});
    };

    if (warp_idx >= kSpecWarpStart)
        cutlass::arch::warpgroup_reg_dealloc<56>();
    else
        cutlass::arch::warpgroup_reg_alloc<224>();

    if (warp_idx == kInitWarp and cute::elect_one_sync()) {
        smem.full_q_barriers[0].init(2);
        smem.full_kv_barriers[0].init(2);
        smem.full_tmem_barriers[0].init(1);
        smem.empty_tmem_barriers[0].init(32);
        if constexpr (kUseIdleMathOperandLoop) {
            smem.empty_q_barriers[0].init(kUseMathEmptyQArrive ? kClusterDim * (kNumMathThreads + 32) : 1);
            smem.empty_kv_barriers[0].init(kUseMathEmptyKvArrive ? kClusterDim * kNumMathThreads : 1);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();

    comm::cluster_sync_with_relaxed_arrive();
    if (warp_idx == kAllocMmaWarp) {
        constexpr uint32_t kNumAccumTmemCols = UMMA_N;
        constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols>();
        cute::TMEM::Allocator2Sm().allocate(kNumTmemCols, &smem.tmem_ptr_in_smem);
    }
    comm::cluster_sync_with_relaxed_arrive();

    if (warp_idx == kProducerWarp and cute::elect_one_sync()) {
        tma::copy<kNumQKBytesPerToken, BLOCK_Q * kNumHeads, 0>(
            &tensor_map_q, &smem.full_q_barriers[0],
            smem.smem_q[0], 0, 0, 2);
        tma::copy<kNumHeads, BLOCK_Q, 0>(
            &tensor_map_weights, &smem.full_q_barriers[0],
            smem.smem_weights[0], 0, 0, 2);
        if (local_cta_rank == 0)
            smem.full_q_barriers[0].arrive_and_expect_tx(2 * (kQLoadBytes + kWeightLoadBytes));
        else
            smem.full_q_barriers[0].arrive(0u);
    }
    __syncwarp();

    if (warp_idx == kInitWarp and local_cta_rank == 0 and cute::elect_one_sync()) {
        while (not smem.full_q_barriers[0].try_wait(0)) {}
    }
    __syncwarp();

    comm::cluster_sync_with_relaxed_arrive();

    if (warp_idx == kProducerWarp and cute::elect_one_sync()) {
        constexpr uint32_t kKvDataBytes = PAGE_KV * kNumQKBytesPerToken;
        constexpr uint32_t kSfBytes = PAGE_KV * sizeof(float);
        const int page_coord = block_table[local_cta_rank];
        tma::copy<kNumQKBytesPerToken, PAGE_KV, 0, typename SharedStorage::qk_dtype_t, true>(
            &tensor_map_kv, &smem.full_kv_barriers[0],
            smem.smem_kv[0], 0, 0, 2, page_coord);
        tma::copy<PAGE_KV, 1, 0>(
            &tensor_map_sf_kv, &smem.full_kv_barriers[0],
            smem.smem_sf_kv[0], 0, page_coord, 2);
        if (local_cta_rank == 0)
            smem.full_kv_barriers[0].arrive_and_expect_tx(2 * (kKvDataBytes + kSfBytes));
        else
            smem.full_kv_barriers[0].arrive(0u);
    }
    __syncwarp();

    if (warp_idx == kInitWarp and local_cta_rank == 0 and cute::elect_one_sync()) {
        while (not smem.full_kv_barriers[0].try_wait(0)) {}
    }
    __syncwarp();

    comm::cluster_sync_with_relaxed_arrive();
    if (warp_idx == kInitWarp and cute::elect_one_sync()) {
        const auto* kv_smem = reinterpret_cast<const uint8_t*>(smem.smem_kv[0]);
        survivor_scores[local_cta_rank] = static_cast<float>(kv_smem[0]);
        survivor_scores[2 + local_cta_rank] = smem.smem_sf_kv[0][0];
        survivor_indices[local_cta_rank] = block_table[local_cta_rank];
    }
    comm::cluster_sync_with_relaxed_arrive();

    if (warp_idx == kAllocMmaWarp and local_cta_rank == 0) {
        smem.empty_tmem_barriers[0].wait(1);
        ptx::tcgen05_after_thread_sync();

        auto instr_desc = cute::UMMA::make_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float,
                                                      UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
        auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);

        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t k = 0; k < kHeadDim / UMMA_K; ++k) {
                auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                    smem.smem_kv[0], 0, k * UMMA_K);
                auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                    smem.smem_q[0], 0, k * UMMA_K);
                ptx::SM100_MMA_F8F6F4_2x1SM_SS::fma(a_desc, b_desc, 0, k, runtime_instr_desc);
            }
        }
        __syncwarp();

        constexpr uint16_t kCTAMask = (1 << kClusterDim) - 1;
        cutlass::arch::umma_arrive_multicast_2x1SM(
            reinterpret_cast<uint64_t*>(&smem.full_tmem_barriers[0]), kCTAMask);
        __syncwarp();
    }

    if constexpr (not kUseMathTmemConsumer) {
        if (warp_idx == kConsumerWarp and local_cta_rank == 0) {
            if (lane_idx == 0)
                survivor_scores[4] = 1.0f;
            smem.full_tmem_barriers[0].wait(0);
            ptx::tcgen05_after_thread_sync();
            if (lane_idx == 0)
                survivor_scores[5] = 2.0f;
            ptx::tcgen05_before_thread_sync();
            smem.empty_tmem_barriers[0].arrive(0u);
            if (lane_idx == 0)
                survivor_scores[6] = 3.0f;
            __syncwarp();
        } else if constexpr (kUseIdleMathOperandLoop) {
            if (warp_idx < kSpecWarpStart and (not kUseLeaderCtaMathOnly or local_cta_rank == 0)) {
                if constexpr (kUseMathFullQWait)
                    smem.full_q_barriers[0].wait(0);
                if constexpr (kUseMathFullKvWait)
                    smem.full_kv_barriers[0].wait(0);
                if constexpr (kUseMathEmptyKvArrive)
                    smem.empty_kv_barriers[0].arrive();
                if constexpr (kUseMathEmptyQArrive)
                    smem.empty_q_barriers[0].arrive();
                if (local_cta_rank == 0 and warp_idx == 0 and lane_idx == 0)
                    survivor_scores[7] =
                        (kUseMathFullQWait ? 1.0f : 0.0f) +
                        (kUseMathFullKvWait ? 2.0f : 0.0f) +
                        (kUseMathEmptyKvArrive ? 4.0f : 0.0f) +
                        (kUseMathEmptyQArrive ? 8.0f : 0.0f);
            }
        }
    } else {
        if (warp_idx < kSpecWarpStart and local_cta_rank == 0) {
            float accum[kNumHeads];
            if (lane_idx == 0 and warp_idx == 0)
                survivor_scores[4] = 1.0f;
            if constexpr (kUseMathFullQWait)
                smem.full_q_barriers[0].wait(0);
            if constexpr (kUseMathFullKvWait)
                smem.full_kv_barriers[0].wait(0);
            if (lane_idx == 0 and warp_idx == 0)
                survivor_scores[5] =
                    (kUseMathFullQWait ? 1.0f : 0.0f) +
                    (kUseMathFullKvWait ? 2.0f : 0.0f);
            smem.full_tmem_barriers[0].wait(0);
            ptx::tcgen05_after_thread_sync();
            if constexpr (kUseMathHalfPageReducer) {
                constexpr uint32_t kHalfPageBarrierId = 1;
                if (warp_idx < 2) {
                    const uint32_t local_token_idx = warp_idx * 32 + lane_idx;
                    const float scale_kv = static_cast<float>(ptx::ld_shared(smem.smem_sf_kv[0] + local_token_idx));

                    #pragma unroll
                    for (uint32_t row_idx = 0; row_idx < BLOCK_Q; ++row_idx) {
                        const uint32_t row_tmem_addr = row_idx * kNumHeads;
                        tmem_load_no_fence(cute::Int<kNumHeads>{}, row_tmem_addr, accum);
                        cutlass::arch::fence_view_async_tmem_load();

                        const auto smem_weights_row = smem.smem_weights[0] + row_idx * kNumHeads;
                        auto sum_0 = make_float2(0.0f, 0.0f);
                        auto sum_1 = make_float2(0.0f, 0.0f);
                        #pragma unroll
                        for (uint32_t j = 0; j < kNumHeads; j += 4) {
                            const auto packed_row = reinterpret_cast<const float2*>(smem_weights_row);
                            const auto a_0 = make_float2(accum[j], accum[j + 1]);
                            const auto a_1 = make_float2(fabsf(accum[j]), fabsf(accum[j + 1]));
                            const auto b_0 = packed_row[j / 2];
                            sum_0 = __ffma2_rn(__fadd2_rn(a_0, a_1), b_0, sum_0);

                            const auto a_2 = make_float2(accum[j + 2], accum[j + 3]);
                            const auto a_3 = make_float2(fabsf(accum[j + 2]), fabsf(accum[j + 3]));
                            const auto b_1 = packed_row[j / 2 + 1];
                            sum_1 = __ffma2_rn(__fadd2_rn(a_2, a_3), b_1, sum_1);
                        }
                        const auto sum = __fadd2_rn(sum_0, sum_1);
                        const float reduced = (sum.x + sum.y) / 2.0f;

                        float best_0 = reduced * scale_kv;
                        float best_1 = -INFINITY;
                        int32_t index_0 = static_cast<int32_t>(local_token_idx);
                        int32_t index_1 = -1;
                        warp_reduce_top2(best_0, index_0, best_1, index_1);

                        const uint32_t row_base = row_idx * 4 + warp_idx * 2;
                        if (lane_idx == 0) {
                            owner_half_scores[row_base + 0] = best_0;
                            owner_half_scores[row_base + 1] = best_1;
                            owner_half_indices[row_base + 0] = index_0;
                            owner_half_indices[row_base + 1] = index_1;
                            if (row_idx == 0)
                                reinterpret_cast<float2*>(survivor_scores + 8 + warp_idx * 2)[0] = make_float2(best_0, best_1);
                            if (row_idx == 0)
                                reinterpret_cast<int2*>(survivor_indices + 8 + warp_idx * 2)[0] = make_int2(index_0, index_1);
                        }
                        cutlass::arch::NamedBarrier(64, kHalfPageBarrierId).sync();

                        if (warp_idx == 1 and lane_idx == 0) {
                            float page_best_0 = -INFINITY;
                            float page_best_1 = -INFINITY;
                            int32_t page_index_0 = -1;
                            int32_t page_index_1 = -1;
                            merge_top2_sorted_pairs(owner_half_scores[row_idx * 4 + 0], owner_half_indices[row_idx * 4 + 0],
                                                    owner_half_scores[row_idx * 4 + 1], owner_half_indices[row_idx * 4 + 1],
                                                    owner_half_scores[row_idx * 4 + 2], owner_half_indices[row_idx * 4 + 2],
                                                    owner_half_scores[row_idx * 4 + 3], owner_half_indices[row_idx * 4 + 3],
                                                    page_best_0, page_index_0, page_best_1, page_index_1);
                            reinterpret_cast<float2*>(survivor_scores + 16 + row_idx * 2)[0] = make_float2(page_best_0, page_best_1);
                            reinterpret_cast<int2*>(survivor_indices + 16 + row_idx * 2)[0] = make_int2(page_index_0, page_index_1);
                            if (row_idx == 0)
                                survivor_scores[6] = page_best_0;
                        }
                        cutlass::arch::NamedBarrier(64, kHalfPageBarrierId).sync();
                    }
                }
            } else if constexpr (kUseMathTmemLoadSample) {
                const uint32_t sample_tmem_addr = warp_idx * kNumHeads;
                tmem_load_no_fence(cute::Int<kNumHeads>{}, sample_tmem_addr, accum);
                cutlass::arch::fence_view_async_tmem_load();
                if (lane_idx == 0 and warp_idx < 4) {
                    survivor_scores[8 + warp_idx] = accum[0];
                    survivor_indices[8 + warp_idx] = static_cast<int32_t>(sample_tmem_addr);
                }
            } else if (lane_idx == 0 and warp_idx == 0) {
                survivor_scores[6] = 4.0f;
            }
            if (warp_idx == 0) {
                ptx::tcgen05_before_thread_sync();
                smem.empty_tmem_barriers[0].arrive(0u);
                if constexpr (kUseMathEmptyKvArrive)
                    smem.empty_kv_barriers[0].arrive();
                if constexpr (kUseMathEmptyQArrive)
                    smem.empty_q_barriers[0].arrive();
                if (lane_idx == 0)
                    survivor_scores[7] =
                        8.0f +
                        (kUseMathEmptyKvArrive ? 16.0f : 0.0f) +
                        (kUseMathEmptyQArrive ? 32.0f : 0.0f);
            }
            __syncwarp();
        }
    }
    __syncwarp();
    comm::cluster_sync_with_relaxed_arrive();

    comm::cluster_sync_with_relaxed_arrive();
    if (warp_idx == kAllocMmaWarp) {
        constexpr uint32_t kNumAccumTmemCols = UMMA_N;
        constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols>();
        cute::TMEM::Allocator2Sm().free(0, kNumTmemCols);
    }
    comm::cluster_sync_with_relaxed_arrive();
}

template <uint32_t kTokensPerRequest, uint32_t kNumHeads,
          uint32_t kHeadDim, uint32_t PAGE_KV,
          bool kIsContextLens2D, bool kIsVarlen,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t SPLIT_KV, uint32_t kSplitsPerChunk, uint32_t kSurvivorsPerPage,
          uint32_t kClusterDim,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename reduce_dtype_t = float,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_GLOBAL __launch_bounds__(kNumSpecializedThreads + kNumMathThreads, 1)
void sm100_paged_mqa_clustered_page_survivor(const uint32_t num_q_tokens_total,
                                             const uint32_t survivor_row_stride,
                                             const uint32_t survivor_chunk_stride,
                                             const uint32_t block_table_stride,
                                             const uint32_t* context_lens,
                                             float* survivor_scores,
                                             int32_t* survivor_indices,
                                             const uint32_t* block_table,
                                             const uint32_t* indices,
                                             const uint32_t* schedule_meta,
                                             const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                                             const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                                             const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
                                             const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    DG_STATIC_ASSERT(SPLIT_KV == PAGE_KV * kNumPagesPerSplit, "Invalid split/page size");
    DG_STATIC_ASSERT(kNumPagesPerSplit == kClusterDim, "Clustered page survivor expects one page per CTA rank");

    const auto make_scheduler = [&](const uint32_t& cluster_idx, uint32_t* /*seq_k_start*/, uint32_t* /*seq_k_end*/) {
        return sched::SM100PagedMQALogitsScheduler<kTokensPerRequest, kIsContextLens2D, kIsVarlen,
                                                   kNumHeads, SPLIT_KV, PAGE_KV, kSplitsPerChunk, true>(
            cluster_idx, context_lens, schedule_meta, indices,
            block_table, block_table_stride, num_q_tokens_total);
    };

    sm100_paged_mqa_page_survivor_core_impl<kNumHeads, kHeadDim, kIsContextLens2D, kIsVarlen,
                                            BLOCK_Q, PAGE_KV, SPLIT_KV, kSplitsPerChunk, kSurvivorsPerPage,
                                            kNumQStages, kNumKVStages,
                                            kNumSpecializedThreads, kNumMathThreads,
                                            reduce_dtype_t, decltype(make_scheduler), kNumMathWarpGroups,
                                            false, true, false, false, false, false, false, kClusterDim>(
        survivor_row_stride, survivor_chunk_stride, survivor_scores, survivor_indices,
        tensor_map_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights,
        make_scheduler);
}

template <uint32_t kTokensPerRequest, uint32_t kNumHeads,
          uint32_t kHeadDim, uint32_t PAGE_KV,
          bool kIsContextLens2D, bool kIsVarlen,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t SPLIT_KV, uint32_t kSplitsPerChunk, uint32_t kSurvivorsPerPage,
          uint32_t kClusterDim,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename reduce_dtype_t = float,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_GLOBAL __launch_bounds__(kNumSpecializedThreads + kNumMathThreads, 1)
void sm100_paged_mqa_clustered_2sm_page_survivor(const uint32_t num_q_tokens_total,
                                                 const uint32_t survivor_row_stride,
                                                 const uint32_t survivor_chunk_stride,
                                                 const uint32_t block_table_stride,
                                                 const uint32_t* context_lens,
                                                 float* survivor_scores,
                                                 int32_t* survivor_indices,
                                                 const uint32_t* block_table,
                                                 const uint32_t* indices,
                                                 const uint32_t* schedule_meta,
                                                 const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                                                 const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                                                 const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
                                                 const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    DG_STATIC_ASSERT(SPLIT_KV == PAGE_KV * kNumPagesPerSplit, "Invalid split/page size");
    DG_STATIC_ASSERT(kNumPagesPerSplit == kClusterDim, "Clustered 2SM survivor expects one page per CTA rank");

    const auto make_scheduler = [&](const uint32_t& cluster_idx, uint32_t* /*seq_k_start*/, uint32_t* /*seq_k_end*/) {
        return sched::SM100PagedMQALogitsScheduler<kTokensPerRequest, kIsContextLens2D, kIsVarlen,
                                                   kNumHeads, SPLIT_KV, PAGE_KV, kSplitsPerChunk, true>(
            cluster_idx, context_lens, schedule_meta, indices,
            block_table, block_table_stride, num_q_tokens_total);
    };

    sm100_paged_mqa_page_survivor_core_impl<kNumHeads, kHeadDim, kIsContextLens2D, kIsVarlen,
                                            BLOCK_Q, PAGE_KV, SPLIT_KV, kSplitsPerChunk, kSurvivorsPerPage,
                                            kNumQStages, kNumKVStages,
                                            kNumSpecializedThreads, kNumMathThreads,
                                            reduce_dtype_t, decltype(make_scheduler), kNumMathWarpGroups,
                                            false, true, true, false, true, false, false, kClusterDim>(
        survivor_row_stride, survivor_chunk_stride, survivor_scores, survivor_indices,
        tensor_map_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights,
        make_scheduler);
}

template <uint32_t kTokensPerRequest, uint32_t kNumHeads,
          uint32_t kHeadDim, uint32_t PAGE_KV,
          bool kIsContextLens2D, bool kIsVarlen,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t SPLIT_KV, uint32_t kSplitsPerChunk, uint32_t kSurvivorsPerPage,
          uint32_t kClusterDim,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename reduce_dtype_t = float,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_GLOBAL __launch_bounds__(kNumSpecializedThreads + kNumMathThreads, 1)
void sm100_paged_mqa_clustered_2sm_epilogue_local_probe(const uint32_t num_q_tokens_total,
                                                        const uint32_t survivor_row_stride,
                                                        const uint32_t survivor_chunk_stride,
                                                        const uint32_t block_table_stride,
                                                        const uint32_t* context_lens,
                                                        float* survivor_scores,
                                                        int32_t* survivor_indices,
                                                        const uint32_t* block_table,
                                                        const uint32_t* indices,
                                                        const uint32_t* schedule_meta,
                                                        const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                                                        const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                                                        const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
                                                        const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    DG_STATIC_ASSERT(SPLIT_KV == PAGE_KV * kNumPagesPerSplit, "Invalid split/page size");
    DG_STATIC_ASSERT(kNumPagesPerSplit == kClusterDim, "Clustered 2SM epilogue probe expects one page per CTA rank");

    const auto make_scheduler = [&](const uint32_t& cluster_idx, uint32_t* /*seq_k_start*/, uint32_t* /*seq_k_end*/) {
        return sched::SM100PagedMQALogitsScheduler<kTokensPerRequest, kIsContextLens2D, kIsVarlen,
                                                   kNumHeads, SPLIT_KV, PAGE_KV, kSplitsPerChunk, true>(
            cluster_idx, context_lens, schedule_meta, indices,
            block_table, block_table_stride, num_q_tokens_total);
    };

    sm100_paged_mqa_page_survivor_core_impl<kNumHeads, kHeadDim, kIsContextLens2D, kIsVarlen,
                                            BLOCK_Q, PAGE_KV, SPLIT_KV, kSplitsPerChunk, kSurvivorsPerPage,
                                            kNumQStages, kNumKVStages,
                                            kNumSpecializedThreads, kNumMathThreads,
                                            reduce_dtype_t, decltype(make_scheduler), kNumMathWarpGroups,
                                            false, true, true, false, false, false, true, kClusterDim>(
        survivor_row_stride, survivor_chunk_stride, survivor_scores, survivor_indices,
        tensor_map_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights,
        make_scheduler);
}

template <uint32_t kTokensPerRequest, uint32_t kNumHeads,
          uint32_t kHeadDim, uint32_t PAGE_KV,
          bool kIsContextLens2D, bool kIsVarlen,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t SPLIT_KV, uint32_t kSplitsPerChunk,
          uint32_t kClusterDim,
          bool kUseDistinctKvPages = false,
          bool kUseDistinctKvPagesWith2SmTma = false,
          bool kUseManualLocalKvFill = false,
          bool kUseSamePageLocalKvTma = false,
          bool kUseManualKvDataFill = false,
          bool kUseManualSfFill = false,
          uint32_t kNumThreads = 128>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1)
void sm100_paged_mqa_clustered_2sm_contract_probe(const uint32_t num_q_tokens_total,
                                                  const uint32_t survivor_row_stride,
                                                  const uint32_t /*survivor_chunk_stride*/,
                                                  const uint32_t block_table_stride,
                                                  const uint32_t* context_lens,
                                                  float* survivor_scores,
                                                  int32_t* survivor_indices,
                                                  const uint32_t* block_table,
                                                  const uint32_t* indices,
                                                  const uint32_t* schedule_meta,
                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
                                                  const __grid_constant__ cute::TmaDescriptor /*tensor_map_weights*/) {
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;
    static constexpr uint32_t kQProducerWarp = 0;
    static constexpr uint32_t kAllocWarp = 1;
    static constexpr uint32_t kInitWarp = 3;
    static constexpr uint32_t kMmaIssueWarp = 1;
    static constexpr uint32_t kTmemConsumerWarp = 2;
    static constexpr uint32_t kTmemStages = 1;
    static constexpr uint32_t kNumQKBytesPerToken = kHeadDim;
    static constexpr uint32_t kQLoadBytes = BLOCK_Q * kNumHeads * kNumQKBytesPerToken;
    static constexpr uint32_t kKVLoadBytes = PAGE_KV * kNumQKBytesPerToken + PAGE_KV * sizeof(float);
    static constexpr uint32_t UMMA_M = 128;
    static constexpr uint32_t UMMA_N = BLOCK_Q * kNumHeads;
    static constexpr uint32_t UMMA_K = 32;

    DG_STATIC_ASSERT(PAGE_KV == 64, "2SM contract probe expects PAGE_KV=64");
    DG_STATIC_ASSERT(kClusterDim == 2, "2SM contract probe expects 2-CTA clusters");

    using SharedStorage = layout::MQALogitsSharedStorage<false, kNumHeads, kHeadDim, BLOCK_Q, SPLIT_KV,
                                                         kNumQStages, kNumKVStages, kTmemStages, float>;
    extern __shared__ __align__(SharedStorage::kSwizzleAlignment) uint8_t smem_buffer[];
    auto& smem = *reinterpret_cast<SharedStorage*>(smem_buffer);

    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();
    const uint32_t local_cta_rank = cute::block_rank_in_cluster();

    if (warp_idx == kInitWarp and cute::elect_one_sync()) {
        smem.full_q_barriers[0].init(2);
        smem.full_kv_barriers[0].init(2);
        smem.full_tmem_barriers[0].init(1);
        smem.empty_tmem_barriers[0].init(32);
        cutlass::arch::fence_barrier_init();
    }
    __syncwarp();

    comm::cluster_sync_with_relaxed_arrive();
    if (warp_idx == kAllocWarp) {
        constexpr uint32_t kNumAccumTmemCols = UMMA_N;
        constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols>();
        cute::TMEM::Allocator2Sm().allocate(kNumTmemCols, &smem.tmem_ptr_in_smem);
    }
    comm::cluster_sync_with_relaxed_arrive();

    if (warp_idx == kQProducerWarp and cute::elect_one_sync()) {
        tma::copy<kNumQKBytesPerToken, BLOCK_Q * kNumHeads, 0>(
            &tensor_map_q, &smem.full_q_barriers[0],
            smem.smem_q[0], 0, 0, 2);
        if (local_cta_rank == 0)
            smem.full_q_barriers[0].arrive_and_expect_tx(2 * kQLoadBytes);
        else
            smem.full_q_barriers[0].arrive(0u);
    }
    __syncwarp();

    if (warp_idx == kInitWarp and local_cta_rank == 0 and cute::elect_one_sync()) {
        while (not smem.full_q_barriers[0].try_wait(0)) {}
    }
    __syncwarp();

    comm::cluster_sync_with_relaxed_arrive();

    DG_STATIC_ASSERT(not (kUseManualLocalKvFill and (kUseManualKvDataFill or kUseManualSfFill)),
                     "full manual KV fill mode should not be combined with partial manual modes");
    DG_STATIC_ASSERT(not (kUseSamePageLocalKvTma and kUseDistinctKvPages),
                     "same-page local TMA and distinct-page local TMA are mutually exclusive");
    DG_STATIC_ASSERT(not (kUseDistinctKvPagesWith2SmTma and not kUseDistinctKvPages),
                     "2SM distinct-page TMA mode requires distinct-page ownership");

    if constexpr (kUseManualLocalKvFill) {
        if (warp_idx == kQProducerWarp) {
            auto* kv_smem = reinterpret_cast<uint8_t*>(smem.smem_kv[0]);
            for (uint32_t i = lane_idx; i < PAGE_KV * kNumQKBytesPerToken; i += 32)
                kv_smem[i] = static_cast<uint8_t>(local_cta_rank);
            for (uint32_t i = lane_idx; i < PAGE_KV; i += 32)
                smem.smem_sf_kv[0][i] = 1.0f;
            __syncwarp();
            if (cute::elect_one_sync())
                smem.full_kv_barriers[0].arrive(0u);
        }
    } else if (warp_idx == kQProducerWarp and cute::elect_one_sync()) {
        if constexpr (kUseDistinctKvPages or kUseSamePageLocalKvTma) {
            constexpr uint32_t kKvDataBytes = PAGE_KV * kNumQKBytesPerToken;
            constexpr uint32_t kSfBytes = PAGE_KV * sizeof(float);
            const int page_coord = block_table[kUseDistinctKvPages ? local_cta_rank : 0];

            if constexpr (kUseManualKvDataFill) {
                auto* kv_smem = reinterpret_cast<uint8_t*>(smem.smem_kv[0]);
                for (uint32_t i = lane_idx; i < kKvDataBytes; i += 32)
                    kv_smem[i] = static_cast<uint8_t>(local_cta_rank);
            } else {
                tma::copy<kNumQKBytesPerToken, PAGE_KV, 0, typename SharedStorage::qk_dtype_t, true>(
                    &tensor_map_kv, &smem.full_kv_barriers[0],
                    smem.smem_kv[0], 0, 0, kUseDistinctKvPagesWith2SmTma ? 2u : 1u, page_coord);
            }

            if constexpr (kUseManualSfFill) {
                for (uint32_t i = lane_idx; i < PAGE_KV; i += 32)
                    smem.smem_sf_kv[0][i] = 1.0f;
            } else {
                tma::copy<PAGE_KV, 1, 0>(
                    &tensor_map_sf_kv, &smem.full_kv_barriers[0],
                    smem.smem_sf_kv[0], 0, page_coord, kUseDistinctKvPagesWith2SmTma ? 2u : 1u);
            }

            constexpr uint32_t kExpectedTxBytes =
                (kUseManualKvDataFill ? 0u : kKvDataBytes) + (kUseManualSfFill ? 0u : kSfBytes);
            if constexpr (kExpectedTxBytes > 0 and kUseDistinctKvPagesWith2SmTma) {
                if (local_cta_rank == 0)
                    smem.full_kv_barriers[0].arrive_and_expect_tx(2 * kExpectedTxBytes);
                else
                    smem.full_kv_barriers[0].arrive(0u);
            } else if constexpr (kExpectedTxBytes > 0) {
                smem.full_kv_barriers[0].arrive_and_expect_tx(kExpectedTxBytes);
            } else {
                smem.full_kv_barriers[0].arrive(0u);
            }
        } else {
            constexpr uint32_t kKvDataBytes = PAGE_KV * kNumQKBytesPerToken;
            constexpr uint32_t kSfBytes = PAGE_KV * sizeof(float);
            const int page_coord = block_table[0];
            if constexpr (kUseManualKvDataFill) {
                auto* kv_smem = reinterpret_cast<uint8_t*>(smem.smem_kv[0]);
                for (uint32_t i = lane_idx; i < kKvDataBytes; i += 32)
                    kv_smem[i] = static_cast<uint8_t>(local_cta_rank);
            } else {
                tma::copy<kNumQKBytesPerToken, PAGE_KV, 0, typename SharedStorage::qk_dtype_t, true>(
                    &tensor_map_kv, &smem.full_kv_barriers[0],
                    smem.smem_kv[0], 0, 0, 2, page_coord);
            }
            if constexpr (kUseManualSfFill) {
                for (uint32_t i = lane_idx; i < PAGE_KV; i += 32)
                    smem.smem_sf_kv[0][i] = 1.0f;
            } else {
                tma::copy<PAGE_KV, 1, 0>(
                    &tensor_map_sf_kv, &smem.full_kv_barriers[0],
                    smem.smem_sf_kv[0], 0, page_coord, 2);
            }
            constexpr uint32_t kExpectedTxBytes =
                (kUseManualKvDataFill ? 0u : kKvDataBytes) + (kUseManualSfFill ? 0u : kSfBytes);
            if (local_cta_rank == 0) {
                if constexpr (kExpectedTxBytes > 0)
                    smem.full_kv_barriers[0].arrive_and_expect_tx(2 * kExpectedTxBytes);
                else
                    smem.full_kv_barriers[0].arrive(0u);
            } else {
                smem.full_kv_barriers[0].arrive(0u);
            }
        }
    }
    __syncwarp();

    if (warp_idx == kInitWarp and local_cta_rank == 0 and cute::elect_one_sync()) {
        while (not smem.full_kv_barriers[0].try_wait(0)) {}
    }
    __syncwarp();

    comm::cluster_sync_with_relaxed_arrive();
    if (blockIdx.x < kClusterDim and warp_idx == kInitWarp and cute::elect_one_sync()) {
        // Internal-only probe breadcrumb: expose the first loaded KV byte / scale per CTA
        // so the host can distinguish "survives" from "actually loaded distinct page data".
        const int debug_page_coord = block_table[kUseDistinctKvPages ? local_cta_rank : 0];
        const auto* kv_smem = reinterpret_cast<const uint8_t*>(smem.smem_kv[0]);
        survivor_scores[local_cta_rank] = static_cast<float>(kv_smem[0]);
        survivor_scores[2 + local_cta_rank] = smem.smem_sf_kv[0][0];
        survivor_indices[local_cta_rank] = debug_page_coord;
    }

    if (warp_idx == kMmaIssueWarp and local_cta_rank == 0) {
        smem.empty_tmem_barriers[0].wait(1);
        ptx::tcgen05_after_thread_sync();

        auto instr_desc = cute::UMMA::make_instr_desc<cutlass::float_e4m3_t, cutlass::float_e4m3_t, float,
                                                      UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
        auto runtime_instr_desc = cute::UMMA::make_runtime_instr_desc(instr_desc);

        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t k = 0; k < kHeadDim / UMMA_K; ++ k) {
                auto a_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                    smem.smem_kv[0], 0, k * UMMA_K);
                auto b_desc = mma::sm100::make_umma_desc<cute::UMMA::Major::K, 0, kHeadDim, kHeadDim>(
                    smem.smem_q[0], 0, k * UMMA_K);
                ptx::SM100_MMA_F8F6F4_2x1SM_SS::fma(a_desc, b_desc, 0, k, runtime_instr_desc);
            }
        }
        __syncwarp();

        constexpr uint16_t kCTAMask = (1 << kClusterDim) - 1;
        cutlass::arch::umma_arrive_multicast_2x1SM(
            reinterpret_cast<uint64_t*>(&smem.full_tmem_barriers[0]), kCTAMask);
        __syncwarp();
    }

    if (warp_idx == kTmemConsumerWarp and local_cta_rank == 0) {
        smem.full_tmem_barriers[0].wait(0);
        ptx::tcgen05_after_thread_sync();
        ptx::tcgen05_before_thread_sync();
        smem.empty_tmem_barriers[0].arrive(0u);
        __syncwarp();
    }
    __syncwarp();
    comm::cluster_sync_with_relaxed_arrive();

    comm::cluster_sync_with_relaxed_arrive();
    if (warp_idx == kAllocWarp) {
        constexpr uint32_t kNumAccumTmemCols = UMMA_N;
        constexpr uint32_t kNumTmemCols = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols>();
        cute::TMEM::Allocator2Sm().free(0, kNumTmemCols);
    }
    comm::cluster_sync_with_relaxed_arrive();

    if (blockIdx.x == 0 and threadIdx.x == 0) {
        survivor_indices[2] = 0;
    }
}

template <uint32_t kTokensPerRequest, uint32_t kNumHeads,
          uint32_t kHeadDim, uint32_t PAGE_KV,
          bool kIsContextLens2D, bool kIsVarlen,
          uint32_t kNumQStages, uint32_t kNumKVStages,
          uint32_t SPLIT_KV, uint32_t kSplitsPerChunk, uint32_t kSurvivorsPerPage,
          uint32_t kNumSpecializedThreads, uint32_t kNumMathThreads,
          typename reduce_dtype_t = float,
          uint32_t kNumMathWarpGroups = kNumMathThreads / 128>
CUTLASS_GLOBAL __launch_bounds__(kNumSpecializedThreads + kNumMathThreads, 1)
void sm100_paged_mqa_half_page_survivor(const uint32_t num_q_tokens_total,
                                        const uint32_t survivor_row_stride,
                                        const uint32_t survivor_chunk_stride,
                                        const uint32_t block_table_stride,
                                        const uint32_t* context_lens,
                                        float* survivor_scores,
                                        int32_t* survivor_indices,
                                        const uint32_t* block_table,
                                        const uint32_t* indices,
                                        const uint32_t* schedule_meta,
                                        const __grid_constant__ cute::TmaDescriptor tensor_map_q,
                                        const __grid_constant__ cute::TmaDescriptor tensor_map_kv,
                                        const __grid_constant__ cute::TmaDescriptor tensor_map_sf_kv,
                                        const __grid_constant__ cute::TmaDescriptor tensor_map_weights) {
    static constexpr uint32_t BLOCK_Q = 128 / kNumHeads;
    static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV;
    DG_STATIC_ASSERT(SPLIT_KV == PAGE_KV * kNumPagesPerSplit, "Invalid split/page size");

    const auto make_scheduler = [&](const uint32_t& sm_idx, uint32_t* /*seq_k_start*/, uint32_t* /*seq_k_end*/) {
        return sched::SM100PagedMQALogitsScheduler<kTokensPerRequest, kIsContextLens2D, kIsVarlen,
                                                   kNumHeads, SPLIT_KV, PAGE_KV, kSplitsPerChunk, true>(
            sm_idx, context_lens, schedule_meta, indices,
            block_table, block_table_stride, num_q_tokens_total);
    };

    sm100_paged_mqa_page_survivor_core_impl<kNumHeads, kHeadDim, kIsContextLens2D, kIsVarlen,
                                            BLOCK_Q, PAGE_KV, SPLIT_KV, kSplitsPerChunk, kSurvivorsPerPage,
                                            kNumQStages, kNumKVStages,
                                            kNumSpecializedThreads, kNumMathThreads,
                                            reduce_dtype_t, decltype(make_scheduler), kNumMathWarpGroups,
                                            true>(
        survivor_row_stride, survivor_chunk_stride, survivor_scores, survivor_indices,
        tensor_map_q, tensor_map_kv, tensor_map_sf_kv, tensor_map_weights,
        make_scheduler);
}

} // namespace deep_gemm
