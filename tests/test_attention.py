import dataclasses
import os
import random
import torch
from typing import Tuple, List

import deep_gemm
from deep_gemm.testing import (
    bench_kineto,
    assert_bitwise_equal, calc_diff, count_bytes,
    ignore_env, get_arch_major,
    test_filter
)
from deep_gemm.utils import ceil_div, per_custom_dims_cast_to_fp8, per_token_cast_to_fp4, cast_back_from_fp4

from generators import get_arch_major, generate_normal, get_ue8m0_usage, get_kernel_types, reset_seed, MajorTypeAB


def apply_skip_head_mid(d: torch.Tensor, head_splits: Tuple[int, int, int]):
    left, mid, right = head_splits
    m, n = d.shape
    assert n % (left + right) == 0
    num_heads = n // (left + right)

    # Split and insert padding tensor
    d = d.view(m, num_heads, -1)
    d_left = d[:, :, :left]
    d_right = d[:, :, -right:]

    d_mid = torch.zeros((m, num_heads, mid), dtype=d.dtype, device=d.device)
    return torch.cat([d_left, d_mid, d_right], dim=2).view(m, -1)


def test_gemm_skip_head_mid() -> None:
    print('Testing GEMM skip head mid:')
    head_splits = (128, 64, 128)

    major_a, major_b = MajorTypeAB.KMajor,  MajorTypeAB.KMajor
    out_dtype, accumulate = torch.bfloat16, False

    for kernel_type in get_kernel_types(dtype=torch.float8_e4m3fn):
        for m in (128, 4096):
            for n, k in [(32768, 512), (8192, 512)]:
                kernel_opt = f'1D1D' if kernel_type.is_1d1d() else '1D2D'
                use_ue8m0 = get_ue8m0_usage(kernel_type)
                disable_ue8m0_cast = not use_ue8m0

                a, b, _, d, ref_d = generate_normal(m, n, k, major_a, major_b, accumulate, out_dtype, kernel_type, use_ue8m0=use_ue8m0)
                d = apply_skip_head_mid(d, head_splits)
                ref_d = apply_skip_head_mid(ref_d, head_splits)

                deep_gemm.fp8_gemm_nt_skip_head_mid(a, b, d, head_splits, disable_ue8m0_cast=disable_ue8m0_cast)
                diff = calc_diff(d, ref_d)
                assert diff < 0.001, f'{m=}, {n=}, {k=}, {kernel_opt}, {diff:.5f}'

                t = bench_kineto(lambda: deep_gemm.fp8_gemm_nt_skip_head_mid(a, b, d, head_splits, disable_ue8m0_cast=disable_ue8m0_cast),
                                 'gemm_', suppress_kineto_output=True)
                print(f' > Perf (m={m:5}, n={n:5}, k={k:5}, {kernel_opt}): '
                      f'{t * 1e6:4.0f} us | '
                      f'{2 * m * n * k / t / 1e12:4.0f} TFLOPS | '
                      f'{(count_bytes(a, b, d)) / 1e9 / t:4.0f} GB/s')
    print()


def sample_mqa_cases(name: str, cases: List[tuple]) -> List[tuple]:
    num_cases = os.getenv('DG_MQA_NUM_CASES')
    if num_cases is None:
        selected = cases
    else:
        rng = random.Random({'prefill': 0, 'paged': 100000}[name])
        selected = rng.sample(cases, min(int(num_cases), len(cases)))
    print(f' > {name}: running {len(selected)}/{len(cases)} cases')
    return selected


def ref_diff_tol(has_bf16: bool) -> float:
    return 3e-5 if has_bf16 else 5e-6


def dtype_tag(dtype: torch.dtype) -> str:
    return 'BF16' if dtype == torch.bfloat16 else 'FP32'


def ref_fp8_mqa_logits(q: torch.Tensor, kv: torch.Tensor, weights: torch.Tensor,
                       cu_seqlen_ks: torch.Tensor, cu_seqlen_ke: torch.Tensor, cost_only: bool = False):
    seq_len_kv = kv.shape[0]

    if cost_only:
        start = cu_seqlen_ks.clamp(min=0, max=seq_len_kv)
        end   = cu_seqlen_ke.clamp(min=0, max=seq_len_kv)
        count_ones_per_row = (end - start).clamp(min=0)
        return count_ones_per_row.sum()

    seq_len = q.shape[0]
    q = q.float()
    k = kv.float()
    w = weights.transpose(0, 1).contiguous()       # [num_heads, seq_len]

    # Chunk along KV so the temporary score tensor stays bounded
    kv_chunk = max(1, (256 * 1024 * 1024) // max(1, seq_len * q.shape[1] * 4))   # ~cap score chunk bytes
    positions = torch.arange(0, seq_len_kv, device='cuda')
    logits = torch.empty((seq_len, seq_len_kv), dtype=torch.float, device='cuda')
    cost = torch.zeros((), dtype=torch.long, device='cuda')
    for n0 in range(0, seq_len_kv, kv_chunk):
        n1 = min(n0 + kv_chunk, seq_len_kv)
        score = torch.einsum('mhd,nd->hmn', q, k[n0:n1])           # [H, M, chunk]
        chunk_logits = torch.einsum('hmn,hm->mn', score.relu(), w)  # sum over heads -> [M, chunk]
        cols = positions[n0:n1]
        mask = (cols[None, :] >= cu_seqlen_ks[:, None]) & (cols[None, :] < cu_seqlen_ke[:, None])
        logits[:, n0:n1] = chunk_logits.masked_fill(~mask, float('-inf'))
        cost += mask.sum()

    return logits, cost


def test_mqa_logits():

    # Helper functions
    def generate_ks_ke_tests(seq_len: int, seq_len_kv: int, disable_cp: bool):
        if disable_cp:
            ks = torch.zeros(seq_len, dtype=torch.int, device='cuda')
            ke = torch.arange(seq_len, dtype=torch.int, device='cuda') + (seq_len_kv - seq_len)
            return ks, ke
        assert seq_len_kv % seq_len == 0 and seq_len % 2 == 0
        chunk_size = seq_len // 2
        cp_size = seq_len_kv // seq_len
        # Select an arbitrary CP rank
        cp_id = cp_size // 3
        ks = torch.zeros(seq_len, dtype=torch.int, device='cuda')
        ke = torch.zeros(seq_len, dtype=torch.int,  device='cuda')
        for i in range(chunk_size):
            ke[i] = cp_id * chunk_size + i
            ke[i + chunk_size] = (cp_size * 2 - 1 - cp_id) * chunk_size + i
        return ks, ke

    def enumerate_mqa_logits():
        for is_fp4 in ((True, False) if get_arch_major() == 10 else (False, )):
            for logits_dtype in (torch.bfloat16, torch.float):
                for weights_dtype in ((torch.float, torch.bfloat16) if get_arch_major() == 10 else (torch.float, )):
                    if weights_dtype == torch.bfloat16 and logits_dtype == torch.float:
                        continue
                    for compressed_logits, clean_logits in [(False, True), (True, False)]:
                        for seq_len in (2048, 8192):
                            for seq_len_kv in (8192, 65536):
                                head_dims = (64, 128) if (is_fp4 and get_arch_major() == 10) else (32, 64, 128)
                                heads = (8, 16, 32, 64) if get_arch_major() == 10 else (32, 64)
                                for num_heads in heads:
                                    for head_dim in head_dims:
                                        if is_fp4 and get_arch_major() == 9:
                                            continue
                                        for disable_cp in (False, True):
                                            if not disable_cp and (seq_len_kv % seq_len != 0 or seq_len % 2 != 0):
                                                continue
                                            yield is_fp4, logits_dtype, weights_dtype, compressed_logits, clean_logits, seq_len, seq_len_kv, num_heads, head_dim, disable_cp

    print('Testing FP8 MQA Logits:')
    for is_fp4, logits_dtype, weights_dtype, compressed_logits, clean_logits, seq_len, seq_len_kv, num_heads, head_dim, disable_cp in sample_mqa_cases('prefill', list(enumerate_mqa_logits())):
        # Generate random inputs
        q = torch.randn(seq_len, num_heads, head_dim, device='cuda', dtype=torch.bfloat16)
        kv = torch.randn(seq_len_kv, head_dim, device='cuda', dtype=torch.bfloat16)
        weights = torch.randn(seq_len, num_heads, device='cuda', dtype=torch.float32)
        kernel_weights = weights.to(weights_dtype)
        ks, ke = generate_ks_ke_tests(seq_len, seq_len_kv, disable_cp)

        # Calculate reference logits
        ref_logits, ref_cost = ref_fp8_mqa_logits(q, kv, kernel_weights.float(), ks, ke)

        # Quantize Q and KV to FP4 / FP8
        if is_fp4:
            q_fp4 = per_token_cast_to_fp4(q.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
            q_in = (q_fp4[0].view(seq_len, num_heads, head_dim // 2), q_fp4[1].view(seq_len, num_heads))
            q_simulated = cast_back_from_fp4(q_fp4[0], q_fp4[1], gran_k=32, use_packed_ue8m0=True).view(seq_len, num_heads, head_dim).to(torch.bfloat16)

            kv_fp4 = per_token_cast_to_fp4(kv.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
            kv_in = (kv_fp4[0].view(seq_len_kv, head_dim // 2), kv_fp4[1].view(seq_len_kv))
            kv_simulated = cast_back_from_fp4(kv_fp4[0], kv_fp4[1], gran_k=32, use_packed_ue8m0=True).view(seq_len_kv, head_dim).to(torch.bfloat16)
        else:
            q_in = q.to(torch.float8_e4m3fn), None
            q_simulated = q_in[0].to(torch.bfloat16)
            kv_in = per_custom_dims_cast_to_fp8(kv, (0, ), False)
            kv_simulated = (kv_in[0].float() * kv_in[1].unsqueeze(1)).to(torch.bfloat16)

        # Calculate reference logits
        simulated_logits, _ = ref_fp8_mqa_logits(q_simulated, kv_simulated, kernel_weights.float(), ks, ke)

        # Prepare kwargs
        kernel_kwargs = dict(
            q=q_in, kv=kv_in, weights=kernel_weights,
            cu_seq_len_k_start=ks, cu_seq_len_k_end=ke,
            clean_logits=clean_logits, max_seqlen_k=0,
            logits_dtype=logits_dtype
        )
        if compressed_logits:
            max_seqlen_k = (ke - ks).max().item()
            kernel_kwargs['max_seqlen_k'] = max_seqlen_k

        # Run kernel
        logits = deep_gemm.fp8_fp4_mqa_logits(**kernel_kwargs)

        if compressed_logits:
            self_mask = torch.arange(logits.size(1), device='cuda')[None, :] < (ke - ks)[:, None]
            masked_logits = logits.masked_fill(~self_mask, 0)
        else:
            masked_logits = logits
        for _ in range(20):
            logits_again = deep_gemm.fp8_fp4_mqa_logits(**kernel_kwargs)
            if compressed_logits:
                logits_again = logits_again.masked_fill(~self_mask, 0)
            assert_bitwise_equal(logits_again, masked_logits, 'mqa logits self-consistency')

        # Post process for compressed logits
        if compressed_logits:
            assert logits.size() == (seq_len, max_seqlen_k)
            tmp = torch.full((seq_len, seq_len_kv), float('-inf'), device='cuda')
            for i in range(seq_len):
                tmp[i, ks[i] : ke[i]] = logits[i, : ke[i] - ks[i]]
            logits = tmp

        # Validation
        ref_neginf_mask = (ref_logits == float('-inf'))
        neginf_mask = (logits == float('-inf'))
        assert torch.equal(neginf_mask, ref_neginf_mask)

        ref_logits = ref_logits.masked_fill(ref_neginf_mask, 0)
        simulated_logits = simulated_logits.masked_fill(ref_neginf_mask, 0)
        logits = logits.masked_fill(ref_neginf_mask, 0)
        diff = calc_diff(logits, ref_logits)
        simulated_diff = calc_diff(logits, simulated_logits)
        assert diff < (0.02 if is_fp4 else 1e-3), f"Diff: {diff}"
        assert simulated_diff < ref_diff_tol(weights_dtype == torch.bfloat16 or logits_dtype == torch.bfloat16), f"Simulated Diff: {simulated_diff}"

        # Profiling
        tflops = 2 * ref_cost * num_heads * head_dim / 1e12
        t, clean_t = bench_kineto(lambda: deep_gemm.fp8_fp4_mqa_logits(**kernel_kwargs), ('mqa_logits', 'clean_logits'))
        clean_bytes = (seq_len * seq_len_kv - ref_cost) * logits_dtype.itemsize + count_bytes(ks, ke)

        reduce_relus = ref_cost * num_heads
        relu_per_sm_cycle = reduce_relus / (t * deep_gemm.get_num_sms() * 1.95 * 1e9)
        print(f' > FP4={int(is_fp4):1d}, Logits={dtype_tag(logits_dtype):4}, Reduce={dtype_tag(weights_dtype):4}, '
              f'CMP={int(compressed_logits):1d}, SQ={seq_len:4}, SK={seq_len_kv:5}, H={num_heads:2}, D={head_dim:3}, CP={0 if disable_cp else 1}: '
              f'{tflops / t:4.0f} TFLOPS, {t * 1e6:4.0f} us, '
              f'{(count_bytes(q_in, kv_in, kernel_weights, ks, ke) + ref_cost * logits_dtype.itemsize) / t / 1e9:4.0f} GB/s, '
              f'{relu_per_sm_cycle:4.1f} relu/cyc/SM', end='')
        print(f' | clean: {clean_t * 1e6:3.0f} us, {clean_bytes / clean_t / 1e9:4.0f} GB/s' if clean_logits else '')
    print()


def ref_paged_mqa_logits(q: torch.Tensor, kv_cache: torch.Tensor,
                         weights: torch.Tensor, context_lens: torch.Tensor, block_tables: torch.Tensor,
                         max_model_len: int, use_2d_context_lens: bool):
    batch_size, next_n, num_heads, dim = q.size()
    num_block, block_size, _, dim = kv_cache.size()
    logits = torch.full([batch_size * next_n, max_model_len], float('-inf'), device=q.device, dtype=torch.float32)
    context_lens = context_lens.tolist()
    for i in range(batch_size):
        context_len = context_lens[i]
        q_offsets = torch.full((next_n, ), context_len, device='cuda', dtype=torch.int32) if use_2d_context_lens \
            else torch.arange(context_len - next_n, context_len, device='cuda')
        weight_slice = weights[i * next_n:(i + 1) * next_n, :].transpose(0, 1).contiguous()

        num_blocks = (context_len + block_size - 1) // block_size
        block_idxs = block_tables[i][:num_blocks]
        kv_slice = kv_cache[block_idxs]                 # [num_blocks, block_size, kv_heads, dim]
        kx = kv_slice.permute(2, 3, 0, 1).reshape(kv_slice.size(2), dim, -1)    # [kv_heads, dim, total_tokens]
        qx = q[i].transpose(0, 1)                       # q[i]: [next_n, num_heads, dim] -> [num_heads, next_n, dim]
        s = torch.matmul(qx, kx).to(logits.dtype)       # [num_heads, next_n, dim] @ [1, dim, total_tokens] -> [num_heads, next_n, total_tokens]

        total_len = num_blocks * block_size
        k_offsets = torch.arange(0, total_len, device=q.device)
        mask = (k_offsets[None, :] < context_len) & (k_offsets[None, :] <= q_offsets[:, None])
        s = torch.where(mask[None, :, :], s, float('-inf'))     # mask shape: [1, next_n, total_tokens]
        s = torch.relu(s) * weight_slice[..., None]             # weight_slice: [num_heads, next_n] -> [num_heads, next_n, 1]
        s = s.sum(dim=0)                                        # [next_n, total_tokens]
        logits[i * next_n:(i + 1) * next_n, :total_len] = torch.where(k_offsets[None, :] <= q_offsets[:, None], s, float('-inf'))

    return logits


def reset_cuda_peak_memory_stats():
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()


def get_cuda_peak_memory_gib():
    torch.cuda.synchronize()
    peak_allocated = torch.cuda.max_memory_allocated() / 1024 ** 3
    peak_reserved = torch.cuda.max_memory_reserved() / 1024 ** 3
    return peak_allocated, peak_reserved


def test_paged_mqa_logits():

    # Helper functions
    def kv_cache_cast_to_fp8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        num_blocks, block_size, num_heads, head_dim = x.shape
        assert num_heads == 1
        x_amax = x.abs().float().amax(dim=3, keepdim=True).clamp(1e-4)
        sf = x_amax / 448.0
        x_scaled = (x * (1.0 / sf)).to(torch.float8_e4m3fn)
        x_cast_back = x_scaled.float() * sf

        x_fp8 = torch.empty((num_blocks, block_size * (head_dim + 4)), device=x.device, dtype=torch.uint8)
        x_fp8[ :, : block_size * head_dim] = x_scaled.view(num_blocks, block_size * head_dim).view(torch.uint8)
        x_fp8[ :, block_size * head_dim :] = sf.view(num_blocks, block_size).view(torch.uint8)
        return x_fp8.view(num_blocks, block_size, num_heads, head_dim + 4), x_cast_back.to(x.dtype)

    def kv_cache_cast_to_fp4(x: torch.Tensor) -> torch.Tensor:
        num_blocks, block_size, num_heads, head_dim = x.shape
        assert num_heads == 1 and head_dim in (64, 128)
        x_scaled, sf = per_token_cast_to_fp4(x.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
        x_cast_back = cast_back_from_fp4(x_scaled, sf, gran_k=32, use_packed_ue8m0=True).view(num_blocks, block_size, 1, head_dim)

        x_fp4 = torch.empty((num_blocks, block_size * (head_dim // 2 + 4)), device=x.device, dtype=torch.uint8)
        x_fp4[ :, : block_size * head_dim // 2] = x_scaled.view(num_blocks, block_size * head_dim // 2).view(torch.uint8)
        x_fp4[ :, block_size * head_dim // 2 :] = sf.view(num_blocks, block_size).view(torch.uint8)
        return x_fp4.view(num_blocks, block_size, num_heads, head_dim // 2 + 4), x_cast_back.to(x.dtype)

    def enumerate_paged_mqa_logits():
        arch_major = get_arch_major()
        max_kv_pool_tokens = 32 * 1024 * 1024
        max_varlen_tokens = 16 * 1024
        for is_varlen in ((False, True) if arch_major == 10 else (False, )):
            for is_fp4 in ((True, False) if arch_major == 10 else (False, )):
                for logits_dtype in (torch.bfloat16, torch.float):
                    for weights_dtype in ((torch.float, torch.bfloat16) if arch_major == 10 else (torch.float, )):
                        if weights_dtype == torch.bfloat16 and logits_dtype == torch.float:
                            continue
                        for block_kv in ((32, 64) if arch_major == 10 else (64, )):
                            for use_2d_context_lens, clean_logits in [(True, False)]:
                                for batch_size in (256, 4096):
                                    for next_n in ((1, ) if is_varlen else ((1, 6) if arch_major == 10 else (1, 2))):
                                        for max_tokens_per_batch in ((6, 10) if is_varlen else (1, )):
                                            heads = (8, 16, 32, 64) if arch_major == 10 else (32, 64)
                                            head_dims = (64, 128) if (is_fp4 and arch_major == 10) else ((32, 64, 128) if arch_major == 10 else (128, ))
                                            for num_heads in heads:
                                                for head_dim in head_dims:
                                                    for avg_kv in (8192, 65536):
                                                        if batch_size * avg_kv > max_kv_pool_tokens:
                                                            continue
                                                        if is_varlen and batch_size * max_tokens_per_batch > max_varlen_tokens:
                                                            continue
                                                        yield is_varlen, is_fp4, logits_dtype, weights_dtype, block_kv, use_2d_context_lens, clean_logits, batch_size, next_n, max_tokens_per_batch, num_heads, head_dim, avg_kv


    print('Testing FP8/FP4 Paged MQA Logits:')

    for is_varlen, is_fp4, logits_dtype, weights_dtype, block_kv, use_2d_context_lens, clean_logits, batch_size, next_n, max_tokens_per_batch, num_heads, head_dim, avg_kv in sample_mqa_cases('paged', list(enumerate_paged_mqa_logits())):
        reset_cuda_peak_memory_stats()

        # Varlen: flatten raw_batch_size sequences with variable tokens into (batch_size, 1, ...)
        raw_batch_size, raw_next_n = batch_size, next_n
        if is_varlen:
            tokens_per_seq = torch.randint(1, max_tokens_per_batch + 1, (raw_batch_size,), device='cuda', dtype=torch.int)
            indices = torch.arange(raw_batch_size, device='cuda', dtype=torch.int).repeat_interleave(tokens_per_seq)
            batch_size, next_n = tokens_per_seq.sum().item(), 1
        else:
            tokens_per_seq, indices = None, None

        # Generate random inputs
        q = torch.randn((batch_size, next_n, num_heads, head_dim), device='cuda', dtype=torch.bfloat16)
        weights = torch.randn((batch_size * next_n, num_heads), device='cuda', dtype=torch.float)
        kernel_weights = weights.to(weights_dtype)
        context_lens = torch.randint(int(0.7 * avg_kv), int(1.3 * avg_kv), (raw_batch_size,), device='cuda', dtype=torch.int)

        if is_varlen:
            max_ctx_len_per_seq = context_lens + (tokens_per_seq - 1)
        else:
            max_ctx_len_per_seq = context_lens

        # Assign block tables (per-sequence, sized by the largest ctx_len within the sequence)
        seq_sum_lens = context_lens.sum().item()
        num_blocks_per_query = ceil_div(max_ctx_len_per_seq, block_kv)
        max_model_len = num_blocks_per_query.max().item() * block_kv
        num_total_blocks = num_blocks_per_query.sum().item()
        kv_cache = torch.randn((num_total_blocks, block_kv, 1, head_dim), device='cuda', dtype=torch.bfloat16)
        block_table = torch.zeros((raw_batch_size, num_blocks_per_query.max().item()), device='cuda', dtype=torch.int)
        block_idx_pool = torch.randperm(num_total_blocks, device='cuda', dtype=torch.int)
        offset = 0
        for i, num_blocks in enumerate(num_blocks_per_query.tolist()):
            block_table[i, :num_blocks] = block_idx_pool[offset : offset + num_blocks]
            offset += num_blocks
        if is_varlen:
            context_lens = context_lens.repeat_interleave(tokens_per_seq)
            offsets_within_seq = torch.cat([
                torch.arange(n.item(), device='cuda', dtype=torch.int)
                for n in tokens_per_seq
            ])
            context_lens = context_lens + offsets_within_seq
            block_table = block_table.repeat_interleave(tokens_per_seq, dim=0)

        # Calculate reference logits
        ref_logits = ref_paged_mqa_logits(q, kv_cache, kernel_weights.float(), context_lens, block_table, max_model_len, use_2d_context_lens)
        q_weight_bytes = count_bytes(q, kernel_weights)

        # Quantize Q and KV cache to FP4 / FP8
        if is_fp4:
            q_fp4 = per_token_cast_to_fp4(q.view(-1, head_dim), use_ue8m0=True, gran_k=32, use_packed_ue8m0=True)
            q_in = (q_fp4[0].view(batch_size, next_n, num_heads, head_dim // 2), q_fp4[1].view(batch_size, next_n, num_heads))
            q_simulated = cast_back_from_fp4(q_fp4[0], q_fp4[1], gran_k=32, use_packed_ue8m0=True).view(batch_size, next_n, num_heads, head_dim).to(torch.bfloat16)
            kv_in, kv_simulated = kv_cache_cast_to_fp4(kv_cache)
        else:
            q_in = q.to(torch.float8_e4m3fn), None
            q_simulated = q_in[0].to(torch.bfloat16)
            kv_in, kv_simulated = kv_cache_cast_to_fp8(kv_cache)
        del q, kv_cache

        # Calculate simulated reference logits
        simulated_logits = ref_paged_mqa_logits(q_simulated, kv_simulated, kernel_weights.float(), context_lens, block_table, max_model_len, use_2d_context_lens)

        # Prepare masks and context lengths with NextN
        positions = torch.arange(max_model_len, device='cuda').unsqueeze(0).expand(batch_size * next_n, -1)
        if use_2d_context_lens:
            if is_varlen:
                # Varlen: context_lens is already per-token (shape [total_tokens]);
                # just reshape to (total_tokens, 1) so each token keeps its own ctx_len.
                context_lens_nextn = context_lens.view(-1, 1)
            else:
                context_lens_nextn = ((context_lens.unsqueeze(1) + 1) * torch.rand(batch_size, next_n, device='cuda')).int()
                # Ensure last token matches actual length
                context_lens_nextn[:, -1] = context_lens
            ref_neginf_mask = ~(positions < context_lens_nextn.view(-1, 1))
        else:
            context_lens_nextn = context_lens
            offsets = torch.arange(batch_size * next_n, device='cuda')
            limits = (context_lens[offsets // next_n] - next_n + offsets % next_n).unsqueeze(1)
            ref_neginf_mask = ~(positions <= limits)

        # Run Kernel
        assert block_table.min().item() >= 0
        assert block_table.max().item() < num_total_blocks
        assert context_lens_nextn.max().item() <= max_model_len
        kernel_kwargs = dict(
            q=q_in, kv_cache=kv_in, weights=kernel_weights,
            context_lens=context_lens_nextn, block_table=block_table,
            schedule_meta=deep_gemm.get_paged_mqa_logits_metadata(context_lens_nextn, block_kv, deep_gemm.get_num_sms(), indices=indices),
            max_context_len=max_model_len, clean_logits=clean_logits, logits_dtype=logits_dtype,
            indices=indices,
        )
        logits = deep_gemm.fp8_fp4_paged_mqa_logits(**kernel_kwargs)

        self_mask = ~ref_neginf_mask
        masked_logits = logits.masked_fill(~self_mask, 0)
        for _ in range(20):
            logits_again = deep_gemm.fp8_fp4_paged_mqa_logits(**kernel_kwargs).masked_fill(~self_mask, 0)
            assert_bitwise_equal(logits_again, masked_logits, 'paged mqa logits self-consistency')

        # Validation
        assert logits.dtype == logits_dtype
        logits = logits.to(torch.float)

        if clean_logits:
            assert torch.equal(logits == float('-inf'), ref_neginf_mask), "Mask mismatch"

        logits_masked = logits.masked_fill(ref_neginf_mask, 0)
        ref_masked = ref_logits.masked_fill(ref_neginf_mask, 0)
        simulated_masked = simulated_logits.masked_fill(ref_neginf_mask, 0)
        diff = calc_diff(logits_masked, ref_masked)
        simulated_diff = calc_diff(logits_masked, simulated_masked)
        assert diff < (0.02 if is_fp4 else 1e-3), f"Diff: {diff}"
        assert simulated_diff < ref_diff_tol(weights_dtype == torch.bfloat16 or logits_dtype == torch.bfloat16), f"Simulated Diff: {simulated_diff}"

        # Profiling
        sum_lens = context_lens.sum().item()
        tflops_calc = 2 * sum_lens * next_n * num_heads * head_dim / 1e12
        kv_bytes_per_token = head_dim / (2 if is_fp4 else 1) + 4
        # KV is read once per sequence; for varlen sum_lens overcounts (per-token), so use seq_sum_lens
        kv_sum_lens = seq_sum_lens if is_varlen else sum_lens
        total_bytes = q_weight_bytes + kv_sum_lens * kv_bytes_per_token + (sum_lens * next_n * logits_dtype.itemsize)

        t, clean_t = bench_kineto(lambda: deep_gemm.fp8_fp4_paged_mqa_logits(**kernel_kwargs), ('paged_mqa_logits', 'clean_logits'))
        reduce_relus = sum_lens * next_n * num_heads
        relu_per_sm_cycle = reduce_relus / (t * deep_gemm.get_num_sms() * 1.95 * 1e9)
        next_n_desc = f'MaxTPR={max_tokens_per_batch:2}' if is_varlen else f'NextN ={raw_next_n:2}'
        print(f' > FP4={int(is_fp4):1d}, Logits={dtype_tag(logits_dtype):4}, Reduce={dtype_tag(weights_dtype):4}, '
              f'VAR={int(is_varlen):1d}, PAGE_KV={block_kv:2}, BSZ={raw_batch_size:4}, {next_n_desc}, H={num_heads:2}, D={head_dim:3}, L={avg_kv:5}: '
              f'{tflops_calc / t:4.0f} TFLOPS, {t * 1e6:4.0f} us, {total_bytes / t / 1e9:4.0f} GB/s, {relu_per_sm_cycle:4.1f} relu/cyc/SM', end='')
        print(f' | clean: {clean_t*1e6:3.0f} us' if clean_logits else '')

        del kernel_kwargs, logits, ref_neginf_mask, positions
        del q_in, q_simulated, kv_in, kv_simulated, weights, kernel_weights, context_lens, context_lens_nextn, block_table
        if is_fp4:
            del q_fp4
        if is_varlen:
            del tokens_per_seq, indices, offsets_within_seq
        torch.cuda.empty_cache()
    print()


def test_paged_mqa_survivor_prototype():

    def kv_cache_cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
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
        x_fp8[:, block_size * head_dim:] = sf.view(
            num_blocks, block_size
        ).view(torch.uint8)
        return x_fp8.view(num_blocks, block_size, num_heads, head_dim + 4)

    print('Testing FP8 Paged MQA Survivor Prototype:')
    if get_arch_major() != 10:
        print(' > Skip: survivor prototype is SM100-only')
        return

    cases = [
        dict(
            is_varlen=False,
            raw_batch_size=8,
            next_n=4,
            max_tokens_per_batch=None,
            block_kv=64,
            num_heads=8,
            head_dim=64,
            avg_kv=8192,
            chunk_kv=4096,
            topk=128,
        ),
        dict(
            is_varlen=True,
            raw_batch_size=32,
            next_n=1,
            max_tokens_per_batch=4,
            block_kv=64,
            num_heads=8,
            head_dim=64,
            avg_kv=4096,
            chunk_kv=2048,
            topk=64,
        ),
    ]

    for case in cases:
        is_varlen = case['is_varlen']
        raw_batch_size = case['raw_batch_size']
        raw_next_n = case['next_n']
        block_kv = case['block_kv']
        num_heads = case['num_heads']
        head_dim = case['head_dim']
        avg_kv = case['avg_kv']
        chunk_kv = case['chunk_kv']
        topk = case['topk']

        if is_varlen:
            tokens_per_seq = torch.randint(
                1,
                case['max_tokens_per_batch'] + 1,
                (raw_batch_size,),
                device='cuda',
                dtype=torch.int,
            )
            indices = torch.arange(
                raw_batch_size, device='cuda', dtype=torch.int
            ).repeat_interleave(tokens_per_seq)
            batch_size, next_n = tokens_per_seq.sum().item(), 1
        else:
            tokens_per_seq, indices = None, None
            batch_size, next_n = raw_batch_size, raw_next_n

        q = torch.randn(
            (batch_size, next_n, num_heads, head_dim),
            device='cuda',
            dtype=torch.bfloat16,
        )
        weights = torch.randn(
            (batch_size * next_n, num_heads),
            device='cuda',
            dtype=torch.float,
        )
        base_context_lens = torch.randint(
            int(0.8 * avg_kv),
            int(1.2 * avg_kv),
            (raw_batch_size,),
            device='cuda',
            dtype=torch.int,
        )

        max_ctx_len_per_seq = base_context_lens + (
            (tokens_per_seq - 1) if is_varlen else 0
        )
        if is_varlen:
            context_lens_nextn = base_context_lens.repeat_interleave(tokens_per_seq)
            offsets_within_seq = torch.cat([
                torch.arange(n.item(), device='cuda', dtype=torch.int)
                for n in tokens_per_seq
            ])
            context_lens_nextn = (
                context_lens_nextn + offsets_within_seq
            ).view(-1, 1)
        else:
            offsets_within_seq = None
            context_lens_nextn = (
                (base_context_lens.unsqueeze(1) + 1)
                * torch.rand(raw_batch_size, next_n, device='cuda')
            ).int()
            context_lens_nextn[:, -1] = base_context_lens

        num_blocks_per_query = ceil_div(max_ctx_len_per_seq, block_kv)
        max_model_len = num_blocks_per_query.max().item() * block_kv
        num_total_blocks = num_blocks_per_query.sum().item()
        kv_cache = torch.randn(
            (num_total_blocks, block_kv, 1, head_dim),
            device='cuda',
            dtype=torch.bfloat16,
        )
        block_table = torch.zeros(
            (raw_batch_size, num_blocks_per_query.max().item()),
            device='cuda',
            dtype=torch.int,
        )
        block_idx_pool = torch.randperm(
            num_total_blocks, device='cuda', dtype=torch.int
        )
        offset = 0
        for i, num_blocks in enumerate(num_blocks_per_query.tolist()):
            block_table[i, :num_blocks] = block_idx_pool[offset: offset + num_blocks]
            offset += num_blocks
        if is_varlen:
            block_table = block_table.repeat_interleave(tokens_per_seq, dim=0)

        q_fp8 = q.to(torch.float8_e4m3fn)
        kv_fp8 = kv_cache_cast_to_fp8(kv_cache)
        baseline_schedule = deep_gemm.get_paged_mqa_logits_metadata(
            context_lens_nextn,
            block_kv,
            deep_gemm.get_num_sms(),
            indices=indices,
        )
        baseline_logits = deep_gemm.fp8_fp4_paged_mqa_logits(
            q=(q_fp8, None),
            kv_cache=kv_fp8,
            weights=weights,
            context_lens=context_lens_nextn,
            block_table=block_table,
            schedule_meta=baseline_schedule,
            max_context_len=max_model_len,
            clean_logits=False,
            logits_dtype=torch.float32,
            indices=indices,
        )
        baseline_valid = (
            torch.arange(max_model_len, device='cuda').unsqueeze(0)
            < context_lens_nextn.view(-1, 1)
        )
        baseline_logits = baseline_logits.masked_fill(
            ~baseline_valid, float('-inf')
        )

        survivor_scores, survivor_indices = deep_gemm.fp8_paged_mqa_survivor(
            q=q_fp8,
            kv_cache=kv_fp8,
            weights=weights,
            context_lens=context_lens_nextn,
            block_table=block_table,
            max_context_len=max_model_len,
            topk=topk,
            chunk_kv=chunk_kv,
            indices=indices,
        )
        merged_scores, merged_indices = deep_gemm.merge_chunk_survivors_exact(
            survivor_scores,
            survivor_indices,
            topk=topk,
        )

        ref_scores, ref_indices = torch.topk(
            baseline_logits,
            k=topk,
            dim=-1,
            largest=True,
            sorted=True,
        )
        ref_indices = ref_indices.to(torch.int32)
        invalid = ref_scores == float('-inf')
        ref_indices = ref_indices.masked_fill(invalid, -1)

        gathered_scores = torch.where(
            merged_indices >= 0,
            baseline_logits.gather(1, merged_indices.clamp_min(0).to(torch.int64)),
            torch.full_like(merged_scores, float('-inf')),
        )
        diff = calc_diff(
            merged_scores.masked_fill(invalid, 0),
            ref_scores.masked_fill(invalid, 0),
        )
        gathered_diff = calc_diff(
            gathered_scores.masked_fill(invalid, 0),
            ref_scores.masked_fill(invalid, 0),
        )

        assert survivor_scores.shape == (
            batch_size * next_n,
            ceil_div(max_model_len, chunk_kv),
            topk,
        )
        assert survivor_indices.shape == survivor_scores.shape
        assert torch.equal(merged_indices < 0, invalid)
        assert diff < 1e-6, f'Survivor score diff: {diff}'
        assert gathered_diff < 1e-6, f'Selected score diff: {gathered_diff}'
        assert (
            (merged_indices[merged_indices >= 0] < max_model_len).all().item()
        ), 'Merged survivor index out of range'

        print(
            f" > VAR={int(is_varlen):1d}, PAGE_KV={block_kv:2}, "
            f"BSZ={raw_batch_size:3}, NextN={raw_next_n:2}, "
            f"H={num_heads:2}, D={head_dim:3}, L={avg_kv:5}, "
            f"chunk={chunk_kv:4}, topk={topk:3}, "
            f"chunks={survivor_scores.size(1):2}"
        )

        del (
            q,
            q_fp8,
            kv_cache,
            kv_fp8,
            weights,
            base_context_lens,
            context_lens_nextn,
            max_ctx_len_per_seq,
            num_blocks_per_query,
            block_table,
            block_idx_pool,
            baseline_schedule,
            baseline_logits,
            ref_scores,
            ref_indices,
            survivor_scores,
            survivor_indices,
            merged_scores,
            merged_indices,
            gathered_scores,
        )
        if is_varlen:
            del tokens_per_seq, indices, offsets_within_seq
        torch.cuda.empty_cache()
    print()


def _reference_clustered_split128_metadata(context_lens: torch.Tensor, num_sms: int) -> torch.Tensor:
    cluster_dim = 2
    split_kv = 128
    assert context_lens.dim() == 2
    assert num_sms % cluster_dim == 0

    batch_size, next_n = context_lens.shape
    request_work = []
    for request_id in range(batch_size):
        context_len = int(context_lens[request_id, next_n - 1].item())
        request_work.append(ceil_div(context_len, split_kv) * next_n)

    prefix_work = []
    running = 0
    for work in request_work:
        running += work
        prefix_work.append(running)
    total_work_units = prefix_work[-1] if prefix_work else 0

    num_clusters = num_sms // cluster_dim
    schedule_meta = torch.empty((num_clusters + 1, 2), device=context_lens.device, dtype=torch.int)
    q = total_work_units // num_clusters if num_clusters > 0 else 0
    rem = total_work_units % num_clusters if num_clusters > 0 else 0

    for cluster_idx in range(num_clusters + 1):
        w = cluster_idx * q + min(cluster_idx, rem)
        lo, hi = 0, batch_size
        while lo < hi:
            mid = (lo + hi) // 2
            if prefix_work[mid] <= w:
                lo = mid + 1
            else:
                hi = mid
        request_idx = lo
        if request_idx < batch_size:
            work_before = prefix_work[request_idx - 1] if request_idx > 0 else 0
            w_in_request = w - work_before
            schedule_meta[cluster_idx, 0] = request_idx * next_n
            schedule_meta[cluster_idx, 1] = w_in_request // next_n
        else:
            schedule_meta[cluster_idx, 0] = batch_size * next_n
            schedule_meta[cluster_idx, 1] = 0
    return schedule_meta


def test_paged_mqa_clustered_split128_metadata():
    print('Testing paged MQA clustered split128 metadata:')

    if get_arch_major() != 10:
        print(' > Skip: clustered split128 metadata is SM100-only')
        return

    num_sms = deep_gemm.get_num_sms()
    if num_sms % 2 != 0:
        print(f' > Skip: expected even num_sms for cluster_dim=2, got {num_sms}')
        return

    for batch_size, next_n, max_context_len in [
        (4, 8, 8192),
        (1, 8192, 8192),
    ]:
        context_lens = torch.randint(
            1,
            max_context_len + 1,
            (batch_size, next_n),
            device='cuda',
            dtype=torch.int,
        )
        context_lens[:, -1] = max_context_len
        clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
            context_lens,
            64,
            num_sms,
        )
        ref_schedule = _reference_clustered_split128_metadata(context_lens, num_sms)

        assert clustered_schedule.shape == ref_schedule.shape
        assert torch.equal(clustered_schedule.cpu(), ref_schedule.cpu())

        print(f' > {batch_size=}, {next_n=}: metadata shape={tuple(clustered_schedule.shape)}')
        assert clustered_schedule.size(0) == num_sms // 2 + 1

    print()


def test_paged_mqa_clustered_split128_page_survivor():
    print('Testing paged MQA clustered split128 page survivor:')

    def kv_cache_cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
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
        x_fp8[:, block_size * head_dim:] = sf.view(
            num_blocks, block_size
        ).view(torch.uint8)
        return x_fp8.view(num_blocks, block_size, num_heads, head_dim + 4)

    if get_arch_major() != 10:
        print(' > Skip: clustered split128 page survivor is SM100-only')
        return

    batch_size, next_n = 2, 16
    num_heads, head_dim = 8, 128
    block_kv = 64
    topk = 64
    max_context_len = 4096

    def recall_and_mass(
        picked_indices: torch.Tensor,
        ref_indices: torch.Tensor,
        ref_scores: torch.Tensor,
    ) -> tuple[float, float]:
        hits = (
            picked_indices.unsqueeze(-1) == ref_indices.unsqueeze(-2)
        ).any(dim=-1)
        recall = hits.float().mean().item()
        gathered_mass = torch.where(
            hits,
            ref_scores,
            torch.zeros_like(ref_scores),
        ).sum(dim=-1)
        total_mass = torch.where(
            torch.isfinite(ref_scores),
            ref_scores,
            torch.zeros_like(ref_scores),
        ).sum(dim=-1).clamp_min(1e-6)
        mass_recall = (gathered_mass / total_mass).mean().item()
        return recall, mass_recall

    q = torch.randn((batch_size, next_n, num_heads, head_dim), device='cuda', dtype=torch.bfloat16)
    weights = torch.randn((batch_size * next_n, num_heads), device='cuda', dtype=torch.float32)
    context_lens = torch.randint(
        block_kv,
        max_context_len + 1,
        (batch_size, next_n),
        device='cuda',
        dtype=torch.int,
    )
    context_lens[:, -1] = max_context_len

    num_blocks_per_query = ceil_div(context_lens[:, -1], block_kv)
    num_total_blocks = num_blocks_per_query.sum().item()
    kv_cache = torch.randn(
        (num_total_blocks, block_kv, 1, head_dim),
        device='cuda',
        dtype=torch.bfloat16,
    )
    block_table = torch.zeros(
        (batch_size, num_blocks_per_query.max().item()),
        device='cuda',
        dtype=torch.int,
    )
    block_idx_pool = torch.randperm(num_total_blocks, device='cuda', dtype=torch.int)
    offset = 0
    for i, num_blocks in enumerate(num_blocks_per_query.tolist()):
        block_table[i, :num_blocks] = block_idx_pool[offset: offset + num_blocks]
        offset += num_blocks

    q_fp8 = q.to(torch.float8_e4m3fn)
    kv_fp8 = kv_cache_cast_to_fp8(kv_cache)
    baseline_schedule = deep_gemm.get_paged_mqa_logits_metadata(
        context_lens,
        block_kv,
        deep_gemm.get_num_sms(),
    )
    clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
        context_lens,
        block_kv,
        deep_gemm.get_num_sms(),
    )
    baseline_logits = deep_gemm.fp8_fp4_paged_mqa_logits(
        q=(q_fp8, None),
        kv_cache=kv_fp8,
        weights=weights,
        context_lens=context_lens,
        block_table=block_table,
        schedule_meta=baseline_schedule,
        max_context_len=max_context_len,
        clean_logits=False,
        logits_dtype=torch.float32,
        indices=None,
    )
    baseline_valid = (
        torch.arange(max_context_len, device='cuda').unsqueeze(0)
        < context_lens.view(-1, 1)
    )
    baseline_logits = baseline_logits.masked_fill(~baseline_valid, float('-inf'))

    fused_scores, fused_indices = deep_gemm.fp8_paged_mqa_clustered_split128_page_survivor(
        q=q_fp8,
        kv_cache=kv_fp8,
        weights=weights,
        context_lens=context_lens,
        block_table=block_table,
        schedule_meta=clustered_schedule,
        max_context_len=max_context_len,
        indices=None,
    )
    ref_page_scores, ref_page_indices = deep_gemm.reference_page_survivors_from_logits(
        baseline_logits,
        context_lens,
    )
    merged_scores, merged_indices = deep_gemm.merge_chunk_survivors_exact(
        fused_scores,
        fused_indices,
        topk=topk,
    )

    ref_scores, ref_indices = torch.topk(
        baseline_logits,
        k=topk,
        dim=-1,
        largest=True,
        sorted=True,
    )
    ref_indices = ref_indices.to(torch.int32)
    invalid = ref_scores == float('-inf')
    ref_indices = ref_indices.masked_fill(invalid, -1)
    recall, mass_recall = recall_and_mass(merged_indices, ref_indices, ref_scores)

    assert fused_scores.shape == ref_page_scores.shape
    assert fused_indices.shape == ref_page_indices.shape
    assert calc_diff(fused_scores.masked_fill(~torch.isfinite(ref_page_scores), 0),
                     ref_page_scores.masked_fill(~torch.isfinite(ref_page_scores), 0)) < 1e-6
    flat_fused_indices = fused_indices.reshape(fused_indices.size(0), -1)
    gathered_page_scores = torch.where(
        flat_fused_indices >= 0,
        baseline_logits.gather(1, flat_fused_indices.clamp_min(0).to(torch.int64)),
        torch.full_like(flat_fused_indices, float('-inf'), dtype=fused_scores.dtype),
    ).reshape_as(fused_scores)
    assert calc_diff(
        gathered_page_scores.masked_fill(~torch.isfinite(ref_page_scores), 0),
        ref_page_scores.masked_fill(~torch.isfinite(ref_page_scores), 0),
    ) < 1e-6
    assert (
        (merged_indices[merged_indices >= 0] < max_context_len).all().item()
    ), 'Merged clustered page survivor index out of range'
    print(
        f' > clustered split128 recall@{topk}={recall:.4f}, mass={mass_recall:.4f}, '
        f'page_slots={fused_scores.size(-1):3}'
    )
    print()


def test_paged_mqa_page_survivor():

    def kv_cache_cast_to_fp8(x: torch.Tensor) -> torch.Tensor:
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
        x_fp8[:, block_size * head_dim:] = sf.view(
            num_blocks, block_size
        ).view(torch.uint8)
        return x_fp8.view(num_blocks, block_size, num_heads, head_dim + 4)

    def recall_and_mass(
        approx_indices: torch.Tensor,
        ref_indices: torch.Tensor,
        ref_scores: torch.Tensor,
    ) -> Tuple[float, float]:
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
            row_shift = float(row_ref_scores.max().item())
            row_mass = torch.exp(row_ref_scores - row_shift)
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

    print('Testing FP8 Paged MQA Page Survivor:')
    if get_arch_major() != 10:
        print(' > Skip: page survivor is SM100-only')
        return

    cases = [
        dict(
            is_varlen=False,
            raw_batch_size=4,
            next_n=8,
            max_tokens_per_batch=None,
            block_kv=64,
            num_heads=8,
            head_dim=64,
            avg_kv=8192,
            topk=128,
        ),
    ]

    for case in cases:
        is_varlen = case['is_varlen']
        raw_batch_size = case['raw_batch_size']
        raw_next_n = case['next_n']
        block_kv = case['block_kv']
        num_heads = case['num_heads']
        head_dim = case['head_dim']
        avg_kv = case['avg_kv']
        topk = case['topk']

        if is_varlen:
            tokens_per_seq = torch.randint(
                1,
                case['max_tokens_per_batch'] + 1,
                (raw_batch_size,),
                device='cuda',
                dtype=torch.int,
            )
            indices = torch.arange(
                raw_batch_size, device='cuda', dtype=torch.int
            ).repeat_interleave(tokens_per_seq)
            batch_size, next_n = tokens_per_seq.sum().item(), 1
        else:
            tokens_per_seq, indices = None, None
            batch_size, next_n = raw_batch_size, raw_next_n

        q = torch.randn(
            (batch_size, next_n, num_heads, head_dim),
            device='cuda',
            dtype=torch.bfloat16,
        )
        weights = torch.randn(
            (batch_size * next_n, num_heads),
            device='cuda',
            dtype=torch.float,
        )
        base_context_lens = torch.randint(
            int(0.8 * avg_kv),
            int(1.2 * avg_kv),
            (raw_batch_size,),
            device='cuda',
            dtype=torch.int,
        )

        max_ctx_len_per_seq = base_context_lens + (
            (tokens_per_seq - 1) if is_varlen else 0
        )
        if is_varlen:
            context_lens_nextn = base_context_lens.repeat_interleave(tokens_per_seq)
            offsets_within_seq = torch.cat([
                torch.arange(n.item(), device='cuda', dtype=torch.int)
                for n in tokens_per_seq
            ])
            context_lens_nextn = (
                context_lens_nextn + offsets_within_seq
            ).view(-1, 1)
        else:
            offsets_within_seq = None
            context_lens_nextn = (
                (base_context_lens.unsqueeze(1) + 1)
                * torch.rand(raw_batch_size, next_n, device='cuda')
            ).int()
            context_lens_nextn[:, -1] = base_context_lens

        num_blocks_per_query = ceil_div(max_ctx_len_per_seq, block_kv)
        max_model_len = num_blocks_per_query.max().item() * block_kv
        num_total_blocks = num_blocks_per_query.sum().item()
        kv_cache = torch.randn(
            (num_total_blocks, block_kv, 1, head_dim),
            device='cuda',
            dtype=torch.bfloat16,
        )
        block_table = torch.zeros(
            (raw_batch_size, num_blocks_per_query.max().item()),
            device='cuda',
            dtype=torch.int,
        )
        block_idx_pool = torch.randperm(
            num_total_blocks, device='cuda', dtype=torch.int
        )
        offset = 0
        for i, num_blocks in enumerate(num_blocks_per_query.tolist()):
            block_table[i, :num_blocks] = block_idx_pool[offset: offset + num_blocks]
            offset += num_blocks
        if is_varlen:
            block_table = block_table.repeat_interleave(tokens_per_seq, dim=0)

        q_fp8 = q.to(torch.float8_e4m3fn)
        kv_fp8 = kv_cache_cast_to_fp8(kv_cache)
        baseline_schedule = deep_gemm.get_paged_mqa_logits_metadata(
            context_lens_nextn,
            block_kv,
            deep_gemm.get_num_sms(),
            indices=indices,
        )
        baseline_logits = deep_gemm.fp8_fp4_paged_mqa_logits(
            q=(q_fp8, None),
            kv_cache=kv_fp8,
            weights=weights,
            context_lens=context_lens_nextn,
            block_table=block_table,
            schedule_meta=baseline_schedule,
            max_context_len=max_model_len,
            clean_logits=False,
            logits_dtype=torch.float32,
            indices=indices,
        )
        baseline_valid = (
            torch.arange(max_model_len, device='cuda').unsqueeze(0)
            < context_lens_nextn.view(-1, 1)
        )
        baseline_logits = baseline_logits.masked_fill(
            ~baseline_valid, float('-inf')
        )

        fused_scores, fused_indices = deep_gemm.fp8_paged_mqa_page_survivor(
            q=q_fp8,
            kv_cache=kv_fp8,
            weights=weights,
            context_lens=context_lens_nextn,
            block_table=block_table,
            schedule_meta=baseline_schedule,
            max_context_len=max_model_len,
            indices=indices,
        )
        ref_page_scores, ref_page_indices = deep_gemm.reference_page_survivors_from_logits(
            baseline_logits,
            context_lens_nextn,
        )
        merged_scores, merged_indices = deep_gemm.merge_chunk_survivors_exact(
            fused_scores,
            fused_indices,
            topk=topk,
        )

        ref_scores, ref_indices = torch.topk(
            baseline_logits,
            k=topk,
            dim=-1,
            largest=True,
            sorted=True,
        )
        ref_indices = ref_indices.to(torch.int32)
        invalid = ref_scores == float('-inf')
        ref_indices = ref_indices.masked_fill(invalid, -1)
        recall, mass_recall = recall_and_mass(merged_indices, ref_indices, ref_scores)

        assert fused_scores.shape == ref_page_scores.shape
        assert fused_indices.shape == ref_page_indices.shape
        assert calc_diff(fused_scores.masked_fill(~torch.isfinite(ref_page_scores), 0),
                         ref_page_scores.masked_fill(~torch.isfinite(ref_page_scores), 0)) < 1e-6
        flat_fused_indices = fused_indices.reshape(fused_indices.size(0), -1)
        gathered_page_scores = torch.where(
            flat_fused_indices >= 0,
            baseline_logits.gather(1, flat_fused_indices.clamp_min(0).to(torch.int64)),
            torch.full_like(flat_fused_indices, float('-inf'), dtype=fused_scores.dtype),
        ).reshape_as(fused_scores)
        assert calc_diff(
            gathered_page_scores.masked_fill(~torch.isfinite(ref_page_scores), 0),
            ref_page_scores.masked_fill(~torch.isfinite(ref_page_scores), 0),
        ) < 1e-6
        assert (
            (merged_indices[merged_indices >= 0] < max_model_len).all().item()
        ), 'Merged page survivor index out of range'

        print(
            f" > VAR={int(is_varlen):1d}, PAGE_KV={block_kv:2}, "
            f"BSZ={raw_batch_size:3}, NextN={raw_next_n:2}, "
            f"H={num_heads:2}, D={head_dim:3}, L={avg_kv:5}, "
            f"page_slots={fused_scores.size(-1):3}, "
            f"recall@{topk}={recall:.4f}, mass={mass_recall:.4f}"
        )

        del (
            q,
            q_fp8,
            kv_cache,
            kv_fp8,
            weights,
            base_context_lens,
            context_lens_nextn,
            max_ctx_len_per_seq,
            num_blocks_per_query,
            block_table,
            block_idx_pool,
            baseline_schedule,
            baseline_logits,
            fused_scores,
            fused_indices,
            ref_page_scores,
            ref_page_indices,
            gathered_page_scores,
            merged_scores,
            merged_indices,
            ref_scores,
            ref_indices,
        )
        if is_varlen:
            del tokens_per_seq, indices, offsets_within_seq
        torch.cuda.empty_cache()
    print()


if __name__ == '__main__':
    torch.manual_seed(0)
    random.seed(0)

    test_gemm_skip_head_mid()
    test_mqa_logits()
    test_paged_mqa_logits()
    test_paged_mqa_survivor_prototype()
    test_paged_mqa_page_survivor()
