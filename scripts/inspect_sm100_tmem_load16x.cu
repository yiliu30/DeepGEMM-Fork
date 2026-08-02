#include <cute/atom/copy_traits_sm100.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm100.hpp>
#include <cute/tensor.hpp>
#include <array>
#include <iostream>

using namespace cute;

using Atom = MMA_Atom<MMA_Traits<SM100_MMA_F8F6F4_SS, uint8_t, uint8_t, float,
                                 C<128>, C<128>,
                                 integral_constant<UMMA::Major, UMMA::Major::K>,
                                 integral_constant<UMMA::Major, UMMA::Major::K>,
                                 integral_constant<UMMA::ScaleIn, UMMA::ScaleIn::One>,
                                 integral_constant<UMMA::ScaleIn, UMMA::ScaleIn::One>>>;

using Atom2x1SM128 = MMA_Atom<MMA_Traits<SM100_MMA_F8F6F4_2x1SM_SS, uint8_t, uint8_t, float,
                                         C<128>, C<128>,
                                         integral_constant<UMMA::Major, UMMA::Major::K>,
                                         integral_constant<UMMA::Major, UMMA::Major::K>,
                                         integral_constant<UMMA::ScaleIn, UMMA::ScaleIn::One>,
                                         integral_constant<UMMA::ScaleIn, UMMA::ScaleIn::One>>>;

using Atom2x1SM256 = MMA_Atom<MMA_Traits<SM100_MMA_F8F6F4_2x1SM_SS, uint8_t, uint8_t, float,
                                         C<256>, C<128>,
                                         integral_constant<UMMA::Major, UMMA::Major::K>,
                                         integral_constant<UMMA::Major, UMMA::Major::K>,
                                         integral_constant<UMMA::ScaleIn, UMMA::ScaleIn::One>,
                                         integral_constant<UMMA::ScaleIn, UMMA::ScaleIn::One>>>;

template <class TmemTensorA, class TmemTensorB>
void dump_alloc_mode_equivalence(const char* case_label, const TmemTensorA& a, const TmemTensorB& b) {
    constexpr bool same_layout_type = cute::is_same_v<decltype(layout(a)), decltype(layout(b))>;
    using WarpTilerA = decltype(make_tmem_warp_partitioner(a));
    using WarpTilerB = decltype(make_tmem_warp_partitioner(b));
    constexpr bool same_warp_tiler_type =
        cute::is_same_v<typename WarpTilerA::TiledLayout_TV, typename WarpTilerB::TiledLayout_TV>;
    std::cout << "alloc-mode comparison " << case_label
              << ": same_layout_type=" << (same_layout_type ? "yes" : "no") << "\n";
    std::cout << "  interleaved layout: " << layout(a) << "\n";
    std::cout << "  non_interleaved layout: " << layout(b) << "\n";
    std::cout << "  same_warp_tiler_type=" << (same_warp_tiler_type ? "yes" : "no") << "\n";
    std::cout << "  interleaved warp tiler: " << typename WarpTilerA::TiledLayout_TV{} << "\n";
    std::cout << "  non_interleaved warp tiler: " << typename WarpTilerB::TiledLayout_TV{} << "\n";
}

template <class AtomType, class ShapeMN>
void dump_fragment_layout_summary(const char* case_label, const ShapeMN& shape_mn) {
    auto mma = make_tiled_mma(AtomType{});
    auto tacc = partition_fragment_C(mma, shape_mn);
    using WarpTiler = decltype(make_tmem_warp_partitioner(tacc));
    std::cout << "fragment summary " << case_label << ":\n";
    std::cout << "  fragment shape: " << shape(tacc) << "\n";
    std::cout << "  fragment layout: " << layout(tacc) << "\n";
    std::cout << "  warp tiler: " << typename WarpTiler::TiledLayout_TV{} << "\n";
}

template <class Tacc>
void dump_warp_token_summary(const char* case_label, const Tacc& tacc, int num_warps) {
    auto frag_id = make_identity_tensor(shape(tacc));
    auto warp_partitioner = make_tmem_warp_partitioner(tacc);
    std::cout << "warp token summary " << case_label << ":\n";
    std::array<int, 256> token_hits{};
    for (int wid = 0; wid < num_warps; ++wid) {
        auto warp_slice = warp_partitioner.get_slice(wid);
        auto warp_nd = warp_slice.partition(frag_id);
        auto warp = flatten(warp_nd);
        constexpr int kWarpVals = decltype(size(warp))::value;
        int min_token = 1 << 30;
        int max_token = -(1 << 30);
        std::array<bool, 256> seen_tokens{};
        for (int i = 0; i < kWarpVals; ++i) {
            auto val_coord = warp(i);
            const int token = static_cast<int>(get<0>(get<0>(val_coord)));
            min_token = token < min_token ? token : min_token;
            max_token = token > max_token ? token : max_token;
            seen_tokens[token] = true;
        }
        int unique_count = 0;
        for (int token = 0; token < static_cast<int>(seen_tokens.size()); ++token) {
            if (seen_tokens[token]) {
                unique_count += 1;
                token_hits[token] += 1;
            }
        }
        std::cout << "  warp " << wid
                  << " tokens=[" << min_token << "," << max_token << "]"
                  << " unique_count=" << unique_count
                  << " sample:";
        for (int i = 0; i < (kWarpVals < 16 ? kWarpVals : 16); ++i) {
            auto val_coord = warp(i);
            const int token = static_cast<int>(get<0>(get<0>(val_coord)));
            std::cout << " (" << token << ")";
        }
        std::cout << "\n";
    }

    int local_unique_tokens = 0;
    int min_token = 1 << 30;
    int max_token = -(1 << 30);
    int max_duplication = 0;
    for (int token = 0; token < static_cast<int>(token_hits.size()); ++token) {
        if (token_hits[token] == 0)
            continue;
        local_unique_tokens += 1;
        min_token = token < min_token ? token : min_token;
        max_token = token > max_token ? token : max_token;
        max_duplication = token_hits[token] > max_duplication ? token_hits[token] : max_duplication;
    }
    std::cout << "  local_unique_tokens=" << local_unique_tokens
              << " local_token_span=[" << min_token << "," << max_token << "]"
              << " local_pages_of_64=" << (local_unique_tokens / 64)
              << " max_token_duplication=" << max_duplication << "\n";
}

template <class CopyOp>
void dump_mapping(const char* label) {
    auto mma = make_tiled_mma(Atom{});
    auto tacc = partition_fragment_C(mma, make_shape(Int<128>{}, Int<128>{}));
    auto frag_id = make_identity_tensor(shape(tacc));
    auto tmem_copy = make_tmem_copy(CopyOp{}, tacc);
    constexpr int kGroupWidth = [] {
        if constexpr (cute::is_same_v<CopyOp, SM100_TMEM_LOAD_32dp32b8x>) {
            return 8;
        } else if constexpr (cute::is_same_v<CopyOp, SM100_TMEM_LOAD_32dp32b16x>) {
            return 16;
        } else if constexpr (cute::is_same_v<CopyOp, SM100_TMEM_LOAD_32dp32b32x>) {
            return 32;
        } else if constexpr (cute::is_same_v<CopyOp, SM100_TMEM_LOAD_32dp32b64x>) {
            return 64;
        } else {
            return -1;
        }
    }();
    static_assert(kGroupWidth > 0);
    constexpr int kGroupCount = 128 / kGroupWidth;

    std::cout << "=== " << label << " ===\n";
    std::cout << "fragment shape: " << shape(tacc) << "\n";
    for (int lane : {0, 1}) {
        auto thr = tmem_copy.get_slice(lane);
        auto src_nd = thr.partition_S(frag_id);
        auto dst_nd = thr.partition_D(frag_id);
        auto src = flatten(src_nd);
        auto dst = flatten(dst_nd);

        std::cout << "lane" << lane << " partition_S shape: " << shape(src_nd) << "\n";
        std::cout << "lane" << lane << " partition_S layout: " << layout(src_nd) << "\n";
        std::cout << "lane" << lane << " partition_D shape: " << shape(dst_nd) << "\n";
        std::cout << "lane" << lane << " partition_D layout: " << layout(dst_nd) << "\n";
        for (int group = 0; group < kGroupCount; ++group) {
            std::cout << "lane " << lane << " group " << group << " src:";
            for (int elem = 0; elem < kGroupWidth; ++elem) {
                const int idx = group * kGroupWidth + elem;
                auto val_coord = src(idx);
                const int token = static_cast<int>(get<0>(get<0>(val_coord)));
                const int n = static_cast<int>(get<1>(get<0>(val_coord)));
                const int row = n / 8;
                const int head = n % 8;
                const int linear_idx = token + 128 * n;
                std::cout << " (" << token << ",r" << row << ",h" << head
                          << ",idx=" << linear_idx << ")";
            }
            std::cout << "\n";
            std::cout << "lane " << lane << " group " << group << " dst:";
            for (int elem = 0; elem < kGroupWidth; ++elem) {
                const int idx = group * kGroupWidth + elem;
                auto val_coord = dst(idx);
                const int token = static_cast<int>(get<0>(get<0>(val_coord)));
                const int n = static_cast<int>(get<1>(get<0>(val_coord)));
                const int row = n / 8;
                const int head = n % 8;
                std::cout << " (" << token << ",r" << row << ",h" << head << ")";
            }
            std::cout << "\n";
        }
    }

    auto warp_partitioner = make_tmem_warp_partitioner(tacc);
    constexpr int kWarpSliceDelta = decltype(Int<32>{} * TMEM::DP<float>{})::value;
    std::cout << "warp-level partitions:\n";
    std::array<int, 4> warp_min_token{};
    std::array<int, 4> warp_max_token{};
    std::array<int, 4> warp_unique_token_count{};
    for (int wid = 0; wid < 4; ++wid) {
        auto warp_slice = warp_partitioner.get_slice(wid);
        auto warp_nd = warp_slice.partition(frag_id);
        auto warp = flatten(warp_nd);
        constexpr int kWarpVals = decltype(size(warp))::value;
        std::array<bool, 128> seen_tokens{};
        warp_min_token[wid] = 1 << 30;
        warp_max_token[wid] = -(1 << 30);
        std::cout << "warp " << wid << " shape: " << shape(warp_nd) << "\n";
        std::cout << "warp " << wid << ":";
        for (int i = 0; i < (kWarpVals < 16 ? kWarpVals : 16); ++i) {
            auto val_coord = warp(i);
            const int token = static_cast<int>(get<0>(get<0>(val_coord)));
            const int n = static_cast<int>(get<1>(get<0>(val_coord)));
            const int row = n / 8;
            const int head = n % 8;
            std::cout << " (" << token << ",r" << row << ",h" << head << ")";
        }
        std::cout << "\n";
        for (int i = 0; i < kWarpVals; ++i) {
            auto val_coord = warp(i);
            const int token = static_cast<int>(get<0>(get<0>(val_coord)));
            warp_min_token[wid] = token < warp_min_token[wid] ? token : warp_min_token[wid];
            warp_max_token[wid] = token > warp_max_token[wid] ? token : warp_max_token[wid];
            seen_tokens[token] = true;
        }
        int unique_count = 0;
        for (bool seen : seen_tokens)
            unique_count += seen ? 1 : 0;
        warp_unique_token_count[wid] = unique_count;
    }

    std::cout << "page-team summary:\n";
    std::cout << "expected sibling-warp TMEM slice delta=" << kWarpSliceDelta << "\n";
    for (int page = 0; page < 2; ++page) {
        const int even_warp = page * 2;
        const int odd_warp = even_warp + 1;
        const int combined_min = warp_min_token[even_warp] < warp_min_token[odd_warp] ?
            warp_min_token[even_warp] : warp_min_token[odd_warp];
        const int combined_max = warp_max_token[even_warp] > warp_max_token[odd_warp] ?
            warp_max_token[even_warp] : warp_max_token[odd_warp];
        const bool contiguous = warp_max_token[even_warp] + 1 == warp_min_token[odd_warp];
        std::cout << "page " << page
                  << " warps=(" << even_warp << "," << odd_warp << ")"
                  << " even_tokens=[" << warp_min_token[even_warp] << "," << warp_max_token[even_warp] << "]"
                  << " odd_tokens=[" << warp_min_token[odd_warp] << "," << warp_max_token[odd_warp] << "]"
                  << " combined=[" << combined_min << "," << combined_max << "]"
                  << " contiguous=" << (contiguous ? "yes" : "no")
                  << " unique_counts=(" << warp_unique_token_count[even_warp]
                  << "," << warp_unique_token_count[odd_warp] << ")\n";
        std::cout << "page " << page << " same-lane token pairs:";
        for (int lane = 0; lane < 8; ++lane) {
            std::cout << " (" << (page * 64 + lane) << "," << (page * 64 + 32 + lane) << ")";
        }
        std::cout << "\n";
    }
}

int main() {
    dump_mapping<SM100_TMEM_LOAD_32dp32b8x>("8x");
    dump_mapping<SM100_TMEM_LOAD_32dp32b16x>("16x");
    dump_mapping<SM100_TMEM_LOAD_32dp32b32x>("32x");
    dump_mapping<SM100_TMEM_LOAD_32dp32b64x>("64x");

    auto mma128 = make_tiled_mma(Atom{});
    auto shape128 = partition_shape_C(mma128, make_shape(Int<128>{}, Int<128>{}));
    using Interleaved1Sm = UMMA::tmem_frg_1sm<float>;
    using NonInterleaved1Sm = UMMA::tmem_frg_1sm<float, uint32_t, UMMA::TmemAllocMode::NonInterleaved>;
    auto interleaved128 = make_tensor<Interleaved1Sm>(shape128);
    auto non_interleaved128 = make_tensor<NonInterleaved1Sm>(shape128);
    dump_alloc_mode_equivalence("1sm M=128 N=128", interleaved128, non_interleaved128);

    auto shape64_outer4 = make_shape(make_shape(Int<64>{}, Int<128>{}), Int<4>{});
    auto interleaved64_outer4 = make_tensor<Interleaved1Sm>(shape64_outer4);
    auto non_interleaved64_outer4 = make_tensor<NonInterleaved1Sm>(shape64_outer4);
    dump_alloc_mode_equivalence("1sm M=64 N=128 outer=4", interleaved64_outer4, non_interleaved64_outer4);

    auto tacc_1sm_128 = partition_fragment_C(make_tiled_mma(Atom{}), make_shape(Int<128>{}, Int<128>{}));
    dump_fragment_layout_summary<Atom>("1sm M=128 N=128", make_shape(Int<128>{}, Int<128>{}));
    dump_warp_token_summary("1sm M=128 N=128", tacc_1sm_128, 4);

    auto tacc_2x1sm_128 = partition_fragment_C(make_tiled_mma(Atom2x1SM128{}), make_shape(Int<128>{}, Int<128>{}));
    dump_fragment_layout_summary<Atom2x1SM128>("2x1sm M=128 N=128", make_shape(Int<128>{}, Int<128>{}));
    dump_warp_token_summary("2x1sm M=128 N=128", tacc_2x1sm_128, 4);

    auto tacc_2x1sm_256 = partition_fragment_C(make_tiled_mma(Atom2x1SM256{}), make_shape(Int<256>{}, Int<128>{}));
    dump_fragment_layout_summary<Atom2x1SM256>("2x1sm M=256 N=128", make_shape(Int<256>{}, Int<128>{}));
    dump_warp_token_summary("2x1sm M=256 N=128", tacc_2x1sm_256, 4);
    return 0;
}
