# Paged MQA Page Survivor Handoff

## Scope of This Handoff


This handoff is for continuing development inside `DeepGEMM`, not inside `vllm`.

For the broader background and mental model, see `docs/paged_mqa_page_survivor_background.md`.

Current state:

- the stage-1 fused page-survivor artifact exists here
- it is tested for fixed-grid page mode
- it has a benchmark harness
- the public helper now prefers a clustered `split_kv=128`, `cluster_dim=2` implementation on even-`num_sms` SM100 systems
- the long single-request case is materially improved, but the fused survivor kernel is still slower than pure paged QK
- latest benchmark snapshot is roughly `0.98-1.04 ms` survivor kernel vs `0.55 ms` pure paged QK on the hot single-request shapes

## Supported Behavior Today

The public helper is:

```python
deep_gemm.fp8_paged_mqa_page_survivor(
    q,
    kv_cache,
    weights,
    context_lens,
    block_table,
    schedule_meta=None,
    max_context_len=None,
    indices=None,
)
```

Supported today:

- `SM100`
- FP8 Q
- fused FP8 KV-cache layout used by existing paged MQA kernels
- paged mode
- 2D `context_lens`
- fixed-grid batching

Not supported today:

- varlen `indices`
- FP4 Q/KV
- non-paged mode
- arbitrary page or split sizes

## Legacy Stage-1 Parameters

- `page_kv = 64`
- `split_kv = 256`
- `splits_per_chunk = 16`
- `chunk_kv = 4096`
- `survivors_per_page = 2`
- `survivors_per_chunk = 128`

These are the original stage-1 assumptions.

Current default public path still keeps:

- `page_kv = 64`
- `chunk_kv = 4096`
- `survivors_per_page = 2`
- `survivors_per_chunk = 128`

But the current preferred implementation uses:

- `split_kv = 128`
- `splits_per_chunk = 32`
- `cluster_dim = 2`

## Main Files

Kernel and scheduler:

- `deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh`
- `deep_gemm/include/deep_gemm/scheduler/sm100_paged_mqa_logits.cuh`

Host runtime and API:

- `csrc/jit_kernels/impls/sm100_mqa_logits.hpp`
- `csrc/apis/attention.hpp`

Python surface and helpers:

- `deep_gemm/attention_survivor.py`
- `deep_gemm/__init__.py`

Tests and benchmark:

- `tests/test_attention.py`
- `scripts/bench_paged_mqa_page_survivor.py`

## What Was Verified

### Static checks

```bash
/home/yiliu7/workspace/vllm/.venv/bin/python -m py_compile \
  deep_gemm/attention_survivor.py \
  tests/test_attention.py \
  scripts/bench_paged_mqa_page_survivor.py
```

### Functional tests

```bash
/home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_survivor_prototype or paged_mqa_page_survivor' -v
```

Observed result:

- `2 passed, 4 deselected`

### Benchmark

```bash
/home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 5 \
  --warmup 2 \
  --topk 128 \
  --trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt \
  --trace-limit 2
```

Key outcome:

- the fused survivor path is functionally working
- the recall and mass-recall are meaningful
- the current kernel is far slower than dense logits on large single-request cases

## Why Varlen Was Disabled

The stage-1 Python entrypoint now rejects `indices`.

This was done on purpose because:

- the earlier varlen specialization hit a very slow NVCC/CICC path
- stage 1 is supposed to lock down fixed-grid page mode first
- the benchmark and correctness loop are already sufficient for next-stage kernel work

If varlen support becomes important later, it should be added after the epilogue-local survivor design is stable.

## Current Performance Diagnosis

The bad performance is not evidence that funnel-style survivors are a dead end.

The original stage-1 implementation paid too much reducer overhead:

- scalar token scores are materialized into shared memory for all 256 split positions
- math threads synchronize with named barriers around the reducer
- each 64-token page is rescanned from shared memory to pick top-2

That keeps the QK core structure, but it does not preserve dense-kernel-class throughput.

### What Was Tried After Stage 1

#### Try 1: warp-local top-2 plus 2-warp page merge

The first follow-up rewrite kept the same QK/TMEM flow but changed the reducer:

- each math warp reduced its own 32 token scores to local top-2 in registers
- only warp-local top-2 partials were spilled
- each 64-token page merged 4 candidates instead of rescanning 64 token scores

This removed the split-wide token-score materialization and kept the stage-1 output contract.

Observed benchmark snapshot with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.028 ms` | `0.069 ms` |
| `synthetic_1x8192_8k` | `0.551 ms` | `13.706 ms` |

Interpretation:

- this was a real improvement over the original `~73 ms` long single-request case
- reducer materialization was one major bottleneck
- but the kernel is still nowhere near dense-kernel-class throughput

#### Try 2: page-local 64-thread named barriers

The next follow-up kept the warp-local reducer but replaced the `256`-thread reducer barrier with `4` independent `64`-thread page-team barriers.

Observed benchmark snapshot with the same benchmark command:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.790 ms` | `3.158 ms` |
| `synthetic_1x8192_8k` | `0.551 ms` | `13.500 ms` |

Interpretation:

- narrowing the barrier scope did not materially improve the long single-request case
- the small batched synthetic case regressed badly
- the page-local barrier variant should not be kept as the best-known version

#### Try 3: hoist the paired-warp merge out of the per-row loop

The next follow-up kept the same 2-warp page ownership, but changed when the merge happens:

- each warp still reduces its own 32-token half-page to local top-2
- lane 0 spills those warp partials for all rows in the split into compact shared scratch
- the 2-warp page merge happens once per split instead of once per row
- the full-math-thread reducer barriers therefore drop from `2 * BLOCK_Q` per split to `2` per split

Observed benchmark snapshot with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.024 ms` | `0.066 ms` |
| `synthetic_1x8192_8k` | `0.563 ms` | `13.213 ms` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `39,679,248 ns` across `6` instances, avg `6,613,208 ns`
- `sm100_paged_mqa_logits`: total `1,636,191 ns` across `6` instances, avg `272,698 ns`

Interpretation:

- this confirms the per-row barrier traffic was not free; hoisting the merge did buy a small win
- the gain is only about `3-4%` on the important long single-request case
- the survivor kernel is still overwhelmingly dominant in the trace
- reducing barrier frequency alone is still not enough to close the gap to dense QK

#### Try 4: warp-leader serial top-2 scan over per-lane shared scratch

The next experiment tried to remove the warp-wide shuffle tree from the hot path:

- each lane wrote its scalar score and token index to warp-private shared scratch
- lane 0 scanned the 32 per-lane candidates serially to produce the warp-local top-2
- the split-wide paired-warp merge from try 3 stayed the same

Expected benefit:

- avoid the large number of `SHFL.DOWN` instructions generated by `warp_reduce_top2`
- trade them for one warp-private shared write per lane plus a single-lane serial scan

Observed result:

- the kernel hit `CUDA_ERROR_ILLEGAL_ADDRESS` in the survivor kernel path
- the experiment was reverted and is not the active baseline

Interpretation:

- the basic idea may still be worth revisiting later with a cleaner scratch layout or a CUTE/TMEM-partitioned implementation
- but this exact shared-scratch rewrite is not a safe incremental change in the current kernel

#### Try 5: shrink survivor split geometry to 128 KV / 1 math warpgroup

The next experiment changed the survivor kernel geometry to be more page-local without rewriting the TMEM consumer:

- `split_kv: 256 -> 128`
- `splits_per_chunk: 16 -> 32`
- `num_math_threads: 256 -> 128`
- `chunk_kv` and output contract stayed unchanged at `4096` tokens and `128` survivor slots per chunk

Motivation:

- each split would now cover only 2 pages instead of 4
- the survivor math side would use only one warpgroup
- this looked like the smallest geometry step toward a more page-native work unit

Observed benchmark snapshot after rebuilding the extension and rerunning `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.028 ms` | `0.431 ms` |
| `synthetic_1x8192_8k` | `0.552 ms` | `307.459 ms` |

Compiled-kernel resource check on the long-prefill instantiation:

- previous working `256`-KV split survivor kernel: `REG=168`
- `128`-KV split survivor kernel: `REG=224`

Interpretation:

- the smaller split geometry is a major regression
- halving the math warpgroup count in this implementation sharply increases register pressure
- the occupancy/resource story does become real for this geometry, even though it was not the main issue for the original working survivor kernel
- this variant should not be kept; the repo is reverted to the better `256`-KV split baseline

#### Try 6: page-team 64-thread barriers on the hoisted split merge

After try 3 moved the paired-warp merge out of the per-row loop, I retried narrow barriers in a more favorable place:

- keep the working `256`-KV split geometry
- keep the split-wide hoisted paired-warp merge from try 3
- replace the 2 full `256`-thread split barriers with page-team `64`-thread barriers
- each 2-warp page team now synchronizes only with its partner page warp

Observed benchmark snapshots with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.030 ms` | `0.072 ms` |
| `synthetic_1x8192_8k` | `0.550 ms` | `13.187 ms` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `39,501,264 ns` across `6` instances, avg `6,583,544 ns`
- previous try-3 reference point: avg `6,613,208 ns`

Interpretation:

- the narrower barrier scope does help a little on the important long single-request case
- the gain is very small, roughly another sub-`1%` step
- it does not change the overall diagnosis: the kernel is still nowhere near dense QK
- this is acceptable as the current best-known micro-variant, but it is not a path to the real target on its own

#### Try 7: precompute row metadata once per Q-block

The next follow-up kept the try-6 kernel structure and removed some repeated scheduler/context-lens work from the hot loop:

- precompute `row_indices[i] = scheduler.get_logits_row(q_block_idx, i)` once per Q-block
- precompute `row_context_lens[i] = scheduler.get_row_context_len(q_block_idx, i)` once per Q-block
- reuse those cached values inside the split loop for validity checks and survivor output addressing

Why this mattered:

- before this, the survivor path reloaded row context lengths for every split and every valid row
- it also recomputed row ids again during the page-survivor writeback path
- those are small integer-side operations, but they are on a very hot inner path unique to the survivor kernel

Observed benchmark snapshots with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.029 ms` | `0.062 ms` |
| `synthetic_1x8192_8k` | `0.550 ms` | `13.110 ms` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `39,279,313 ns` across `6` instances, avg `6,546,552 ns`
- previous try-6 reference point: avg `6,583,544 ns`

Interpretation:

- this is another real but still modest gain
- it is larger than the barrier-scope tweak by itself, which suggests the survivor kernel is sensitive to repeated scalar-side bookkeeping in the inner loop
- even with this improvement, the kernel remains far from dense QK on the long single-request case

Current best-known micro-variant therefore combines:

- warp-local top-2 plus paired-warp page merge
- merge hoisted out of the per-row loop
- page-team `64`-thread barriers
- row metadata cached once per Q-block

#### Try 8: vectorize survivor scratch/global stores as pairs

The next micro-optimization kept the try-7 structure and changed only how survivor pairs are written:

- spill warp-local top-2 into shared scratch with one `float2` store plus one `int2` store
- write final page survivors to global with one `float2` store plus one `int2` store
- keep the same page-team merge logic and cached row metadata

Motivation:

- the survivor path always writes values in fixed pairs
- scalar stores were doing four independent writes for each warp partial and each final page result
- pairing them should reduce store-side instruction overhead a bit without changing the algorithm

Observed benchmark snapshots with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.036 ms` | `0.068 ms` |
| `synthetic_1x8192_8k` | `0.551 ms` | `13.022 ms` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `39,062,830 ns` across `6` instances, avg `6,510,472 ns`
- previous try-7 reference point: avg `6,546,552 ns`

Interpretation:

- this is another small but consistent win on the long single-request case
- it suggests the survivor path is still sensitive to store-side scalar overhead in addition to its control/reduction overhead
- the overall gap to dense QK is still enormous, so this remains a micro-optimization rather than a path to parity

Updated best-known micro-variant:

- warp-local top-2 plus paired-warp page merge
- merge hoisted out of the per-row loop
- page-team `64`-thread barriers
- row metadata cached once per Q-block
- paired `float2` / `int2` survivor stores

#### Try 9: merge shared warp partials as packed pairs

The next optimization kept the try-8 structure and changed how the 2-warp page merge reads shared scratch:

- warp-local top-2 partials are still written as packed pairs
- the page merge now reads each warp partial as one packed `float2` and one packed `int2`
- a small helper merges the 2 packed pairs instead of scalar-loading four separate `(score, index)` values

Why this helped more than expected:

- the survivor kernel still executes this page merge for every valid row of every split
- after earlier optimizations, the shared-load and merge microcode was becoming a larger fraction of the remaining non-TMEM work
- pairing the loads cut part of that scalar/shared-memory overhead directly on the hot merge path

Observed benchmark snapshots with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.025 ms` | `0.073 ms` |
| `synthetic_1x8192_8k` | `0.548 ms` | `11.545 ms` |

Another run from the same benchmark:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.024 ms` | `0.060 ms` |
| `synthetic_1x8192_8k` | `0.548 ms` | `11.533 ms` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `34,519,924 ns` across `6` instances, avg `5,753,321 ns`
- previous try-8 reference point: avg `6,510,472 ns`

Interpretation:

- this is the first post-stage-1 follow-up that materially moves the long single-request case again
- the kernel is still far slower than dense QK, but the gap is now much smaller than the `13+ ms` plateau of earlier micro-variants
- the result reinforces that the remaining bottleneck is not one single issue; once the worst reducer path was removed, several layers of scalar/shared-memory control overhead still remained

Current best-known micro-variant now combines:

- warp-local top-2 plus paired-warp page merge
- merge hoisted out of the per-row loop
- page-team `64`-thread barriers
- row metadata cached once per Q-block
- paired `float2` / `int2` survivor stores
- packed-pair shared loads in the page merge

#### Try 10: precompute row output base addresses

One more small follow-up tried to hoist the final survivor row-address multiply:

- precompute `row_output_base[i] = row_indices[i] * survivor_row_stride` once per Q-block
- precompute the split-local chunk offset once per split
- use `row_output_base[i] + split_chunk_offset` at final survivor store time

Observed benchmark snapshot with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.025 ms` | `0.062 ms` |
| `synthetic_1x8192_8k` | `0.550 ms` | `11.617 ms` |

Interpretation:

- this slightly regressed the long single-request case relative to try 9
- the additional register footprint / changed codegen appears to outweigh the saved integer arithmetic
- the change was reverted, and try 9 remains the active best-known version

#### Try 11: pack the warp-local shuffle exchange in `warp_reduce_top2`

The next micro-experiment targeted the remaining shuffle-heavy part of the hot path:

- keep the try-9 reducer structure unchanged
- inside `warp_reduce_top2`, pack `(best0, best1)` and `(idx0, idx1)` into 64-bit pairs
- replace the four scalar `__shfl_down_sync` operations per offset with two packed shuffles

Motivation:

- the SASS diff still showed a large amount of shuffle/control traffic in the survivor path
- this looked like the smallest way to reduce warp-local exchange count without changing the reducer algorithm

Observed benchmark snapshot with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.026 ms` | `0.068 ms` |
| `synthetic_1x8192_8k` | `0.550 ms` | `11.603 ms` |

Interpretation:

- this was not a clear win over try 9 on the important long single-request case
- the result is slightly worse than the `~11.53-11.55 ms` try-9 reference window
- the extra pack/unpack work or changed codegen appears to cancel out the saved shuffle count
- the packed-shuffle change was reverted

#### Try 12: row-tile the page merge scratch to shrink split-local survivor state

The first concrete stage-2 bridge experiment tried to move toward a more epilogue-local reducer without changing the TMEM consumer layout yet:

- keep the try-9 page-team structure and packed shared merge
- shrink split scratch from `BLOCK_Q * num_math_warps * 2` survivor pairs to an `8`-row tile
- process each split as a sequence of small row tiles instead of materializing all rows for the full split
- merge and write each page team after every row tile

Expected benefit:

- less split-local shared scratch footprint
- shorter lifetime for spilled warp partials
- less second-pass walking over a large per-split scratch region

Observed benchmark snapshot with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.053 ms` | `0.080 ms` |
| `synthetic_1x8192_8k` | `0.550 ms` | `13.563 ms` |

Interpretation:

- this is a clear regression
- reducing scratch size did not compensate for reintroducing more page-team synchronization points
- even tile-granular merge frequency is still too expensive when the TMEM consumer mapping remains 32-row warp slices
- the row-tiled bridge experiment was reverted, and the working baseline remains the try-9 family

Updated conclusion after tries 11 and 12:

- small shuffle-count tweaks are no longer enough to move the long-prefill case materially
- reducing scratch alone is not useful if it adds more per-tile page-team barriers
- the next real step still has to change how TMEM results are consumed, not just how the current 2-warp page merge is staged

#### Try 13: parallelize the page merge across lanes instead of lane-0 serial merge

The next follow-up kept the try-9 reducer structure but removed one remaining serial piece from the hot path:

- keep the same warp-local top-2 reduction
- keep the same packed shared spill and packed 2-warp page merge inputs
- keep the same 64-thread page-team barriers
- change the final page merge so lane `i` of the even warp merges row `i`, instead of lane 0 looping over all rows serially

Why this mattered:

- after try 9, the hot page-merge path was still effectively single-lane for each page team
- `BLOCK_Q` is only up to `16` here, so one even warp can cheaply assign one row merge per active lane
- this preserves the current TMEM consumer layout while removing a surprisingly large amount of serialized scalar work

Observed benchmark snapshots with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.032 ms` | `0.059 ms` |
| `synthetic_1x8192_8k` | `0.552 ms` | `10.382 ms` |

Another run from the same benchmark:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.044 ms` | `0.073 ms` |
| `synthetic_1x8192_8k` | `0.550 ms` | `10.376 ms` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `31,024,924 ns` across `6` instances, avg `5,170,820 ns`
- previous try-9 reference point: avg `5,753,321 ns`

Interpretation:

- this is another real, material win on the important long single-request case
- the survivor kernel is still much slower than dense QK, but the gap narrowed again from `~11.54 ms` to `~10.38 ms`
- the result shows the serial lane-0 page merge was still a meaningful bottleneck even after packed shared loads
- this is the new active best-known micro-variant

Updated best-known micro-variant now combines:

- warp-local top-2 plus paired-warp page merge
- merge hoisted out of the per-row loop
- page-team `64`-thread barriers
- row metadata cached once per Q-block
- paired `float2` / `int2` survivor stores
- packed-pair shared loads in the page merge
- lane-parallel per-row page merge in the even warp

#### Try 14: split the page merge rows across both page-team warps

The next follow-up tried to use the odd warp as well during the final page merge:

- keep the try-13 lane-parallel row merge
- assign the first half of rows to the even warp and the second half to the odd warp
- keep the same shared partial layout and the same 64-thread page-team barriers

Motivation:

- try 13 still left one of the two page-team warps mostly idle during the final merge/write step
- in principle, using both warps should cut the row-merge work in half again

Observed result after fixing an initial indexing bug:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.025 ms` | `0.063 ms` |
| `synthetic_1x8192_8k` | `0.556 ms` | `10.373 ms` |

Interpretation:

- this is effectively flat relative to try 13
- once try 13 had already parallelized the merge across active lanes of one warp, the extra warp did not buy a measurable additional win
- the added indexing complexity is not justified by the result
- the change was reverted

#### Try 15: replace shuffle-tree top-2 with hardware warp reductions

The next experiment tried a more radical warp-local reducer rewrite:

- replace the shuffle-tree `warp_reduce_top2` with a 2-pass `reduce_max + reduce_min + ballot` scheme
- select the top score with hardware warp reduction
- remove the winning lane, then repeat to get the second score

Expected benefit:

- much lower shuffle traffic than the manual top-2 tree
- a cleaner warp-local primitive if Blackwell lowers the reductions efficiently

Observed result:

- the kernel compiled, but correctness failed badly
- page-survivor scores diverged from the reference and recall collapsed to about `2-3%`
- an example benchmark snapshot showed:

| Case | Dense kernel | Survivor kernel | Recall@128 | Mass Recall |
| --- | ---: | ---: | ---: | ---: |
| `synthetic_4x8_8k` | `0.047 ms` | `0.823 ms` | `0.0220` | `0.0248` |
| `synthetic_1x8192_8k` | `0.574 ms` | `2.109 ms` | `0.0238` | `0.0311` |

Interpretation:

- this rewrite is not correct in its current form
- the attractive runtime numbers are invalid because the survivor set is wrong
- the experiment was reverted immediately

#### Try 16: ping-pong shared scratch to remove the second page-team barrier

The next experiment tried to reduce page-team synchronization without changing the TMEM consumer mapping yet:

- double the shared scratch so two split buffers can coexist
- index warp partials by split-buffer parity
- keep the first 64-thread page-team barrier after warp partial spill
- remove the second 64-thread page-team barrier after the final page merge/writeback

Expected benefit:

- let the odd warp move on sooner instead of waiting for the even warp to finish merging and storing survivors
- cut one page-team barrier from the hot split loop

Observed result:

- the kernel hit `CUDA_ERROR_ILLEGAL_ADDRESS` during both the focused test and the benchmark
- this indicates the ping-pong scratch scheme was not sufficient to prevent reuse hazards in the current control flow

Interpretation:

- simply double-buffering the scratch does not make the current page-team pipeline safe
- the removed post-merge barrier was still enforcing a real lifetime constraint, not just unnecessary synchronization
- the experiment was reverted immediately

#### Try 17: use one full-width TMEM load per row instead of split half-loads

The next consumer-side cleanup tried to simplify the TMEM read path itself:

- replace the split half-load sequence for `kNumHeads=16/32/64`
- issue one `SM100_TMEM_LOAD_32dp32b{kNumHeads}x`-class load per row instead
- keep the same row loop, reducer, and page-survivor merge structure

Motivation:

- the current survivor kernel still executes a large number of TMEM load and fence instructions
- the direct full-width load path looked like the most natural consumer-side simplification before a full remap

Observed benchmark snapshots with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.019 ms` | `0.063 ms` |
| `synthetic_1x8192_8k` | `0.551 ms` | `10.380 ms` |

Another run from the same benchmark:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.025 ms` | `0.064 ms` |
| `synthetic_1x8192_8k` | `0.554 ms` | `10.385 ms` |

Interpretation:

- this is effectively indistinguishable from try 13 on the important long single-request case
- the manual split-load sequence does not appear to be the primary remaining consumer-side cost
- because the benchmark coverage here is still only the existing FP8 survivor path shape, and there is no clear win, the change was reverted

#### Try 18: row-tile the TMEM consumer so one load covers multiple Q rows

The next experiment pushed the consumer remap one step further without changing the survivor contract:

- keep the try-13 reducer and page-merge structure
- for small `kNumHeads`, load multiple adjacent Q rows from TMEM with one wider load
- on the benchmarked `kNumHeads=8` case, this means consuming `2` Q rows per TMEM load instead of `1`
- reduce each row from the larger register tile and then feed the same warp-local top-2 path

Expected benefit:

- fewer TMEM load instructions and fewer `fence_view_async_tmem_load` points in the hot inner loop
- a first step toward a more tile-native TMEM consumer without immediately rewriting the whole mapping

Observed benchmark snapshot with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.031 ms` | `0.093 ms` |
| `synthetic_1x8192_8k` | `0.550 ms` | `33.749 ms` |

Interpretation:

- this is a massive regression
- the wider row tile sharply increases live-register pressure in the consumer hot path
- any reduction in TMEM load count is overwhelmed by the resulting codegen / occupancy collapse
- the experiment was reverted immediately

#### Try 19: keep the even warp's half-page top-2 in registers and spill only the odd warp

The next bridge experiment tried to cut shared partial traffic without changing the current 2-warp page ownership:

- keep the try-13 warp-local top-2 and lane-parallel final page merge
- have the even warp keep its own half-page top-2 pair in registers, one row per active lane
- spill only the odd warp's `(best0, idx0, best1, idx1)` partials to shared memory
- after the page-team barrier, have the even warp merge its register-resident pair with the odd warp's shared pair and write survivors directly

Why this looked attractive:

- try 13 still spills both warp halves even though only the odd warp's result actually needs to cross a warp boundary
- in principle, this should cut the shared spill/load work for the page merge almost in half
- it also moves one side of the page-local survivor state closer to the intended stage-2 epilogue-local ownership model

Important implementation detail discovered while testing:

- `warp_reduce_top2` leaves the final top-2 only in lane `0`; the result is not broadcast to the rest of the warp
- the first draft incorrectly assumed all lanes held the final pair, which broke correctness
- fixing that required extra `__shfl_sync(..., 0)` broadcasts before each lane could capture its row-local even-warp pair

Observed benchmark snapshot with `--iters 3 --warmup 1 --topk 128` after the correctness fix:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.028 ms` | `0.068 ms` |
| `synthetic_1x8192_8k` | `0.551 ms` | `10.605 ms` |

Observed focused test result:

- `1 passed, 5 deselected`

Interpretation:

- the concept is correct once the lane-0 broadcast issue is handled
- but the extra broadcast shuffles are more expensive than the shared spill/load work they replace in the current layout
- the long single-request case regressed relative to the restored try-13 baseline (`10.355 ms`)
- the experiment was reverted

Updated lesson:

- partial progress toward page-local register ownership is not enough by itself if it still inherits the current warp-local reducer contract
- as long as `warp_reduce_top2` remains the primitive, removing one side of the shared spill just shifts cost into additional shuffle/broadcast work
- the next real step still has to change the TMEM-consume / page-ownership contract, not just where one half-page partial happens to live

#### Try 20: replace the shuffle-tree warp top-2 with hardware reductions plus exact tie-break

The next experiment revisited the hardware-reduction path, but with a different correctness strategy from the failed try 15:

- keep the try-13 page-team merge structure and packed shared spill/load path unchanged
- replace the manual `SHFL.DOWN` top-2 tree inside `warp_reduce_top2`
- use `__reduce_max_sync` to find the best score across the warp
- use `__reduce_min_sync` on matching lanes to recover the exact tie-broken token index
- remove the winning `(score, index)` pair and repeat once to get the second survivor

Why this is materially different from try 15:

- the reducer now preserves the original contract exactly:
  - higher score wins
  - on equal score, smaller valid token index wins
- the second winner excludes only the exact first winner pair instead of trying to mask the whole winning score class
- the reducer result is broadcast to all lanes automatically by the hardware reduction path, which simplifies follow-on experiments

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshots:

With `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.023 ms` | `0.064 ms` |
| `synthetic_1x8192_8k` | `0.550 ms` | `1.697 ms` |

With `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.025 ms` | `0.059 ms` |
| `synthetic_1x8192_8k` | `0.543 ms` | `1.688 ms` |

Trace replay snapshot with `--trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt --trace-limit 2 --iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel | Dense e2e | Survivor e2e | Recall@128 | Mass recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trace_single_req_8192x2048` | `0.546 ms` | `1.674 ms` | `1.005 ms` | `1.818 ms` | `0.2593` | `0.9456` |
| `trace_single_req_8192x4096` | `0.548 ms` | `1.697 ms` | `1.363 ms` | `1.833 ms` | `0.6260` | `0.9498` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `4,936,064 ns` across `6` instances, avg `822,677 ns`
- previous try-13 reference point: avg `5,170,820 ns`

Interpretation:

- this is the largest single improvement so far by a wide margin
- the long single-request kernel time dropped from about `10.35 ms` to about `1.69 ms`
- the survivor path is still slower than dense paged QK, but it is now within roughly `3x` on the hot kernel instead of `~19x`
- the result shows the warp-local shuffle tree was still the dominant remaining consumer-side cost after try 13
- this is the new active baseline

Updated best-known kernel now combines:

- warp-local top-2 via hardware reductions with exact tie-break
- merge hoisted out of the per-row loop
- page-team `64`-thread barriers
- row metadata cached once per Q-block
- paired `float2` / `int2` survivor stores
- packed-pair shared loads in the page merge
- lane-parallel per-row page merge in the even warp

#### Try 21: revisit the one-sided spill after try 20

The next follow-up retried the try-19 idea on top of the new reducer:

- keep try 20's hardware-reduction warp top-2
- keep the even warp's half-page top-2 in registers, one row per active lane
- spill only the odd warp partials to shared memory
- merge the even-warp register pair with the odd-warp shared pair after the page-team barrier

Why it was worth retrying:

- try 19 lost because `warp_reduce_top2` only finalized in lane `0`, forcing extra broadcasts
- try 20 now returns the final pair to every lane already
- that removes the main overhead that made the first one-sided-spill attempt unattractive

Observed benchmark snapshot with `--iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.031 ms` | `0.070 ms` |
| `synthetic_1x8192_8k` | `0.552 ms` | `1.800 ms` |

Observed focused test result:

- `1 passed, 5 deselected`

Interpretation:

- correctness is fine on top of try 20
- but even after the reducer broadcast issue is removed, the saved shared traffic is still smaller than the extra live register pressure and codegen cost
- the long single-request case regressed relative to try 20 (`1.688-1.697 ms`)
- the change was reverted

Updated lesson after tries 20 and 21:

- the warp-local reducer really was the dominant remaining cost in the try-13 family
- once that reducer cost is removed, the current page merge is much less catastrophic than it looked before
- further wins now likely require a cleaner page-team ownership change or a lighter final merge/store path, not just deleting one side of the existing shared spill

#### Try 22: specialized merge for two already-sorted warp top-2 pairs

The next follow-up targeted the final page merge itself:

- keep try 20's hardware-reduction warp top-2 unchanged
- keep the same shared spill layout and page-team barriers
- replace the generic 4-candidate `update_top2_pair` sequence in the final page merge
- use a specialized merge for two already-sorted top-2 pairs:
  - first winner is `max(even.best0, odd.best0)` with the normal tie-break
  - second winner is `max(winner_side.best1, loser_side.best0)`

Why this is valid:

- each warp-local pair is already sorted by the same `(score desc, index asc)` rule
- the two page halves are disjoint token sets, so the winners are unique by index
- that means the page merge can exploit the sorted structure instead of replaying four generic candidate updates

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshots:

With `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.026 ms` | `0.070 ms` |
| `synthetic_1x8192_8k` | `0.544 ms` | `1.651 ms` |

Trace replay snapshot with `--trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt --trace-limit 2 --iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel | Dense e2e | Survivor e2e | Recall@128 | Mass recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trace_single_req_8192x2048` | `0.547 ms` | `1.636 ms` | `1.005 ms` | `1.779 ms` | `0.2593` | `0.9456` |
| `trace_single_req_8192x4096` | `0.550 ms` | `1.657 ms` | `1.363 ms` | `1.799 ms` | `0.6260` | `0.9498` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `4,821,056 ns` across `6` instances, avg `803,509 ns`
- previous try-20 reference point: avg `822,677 ns`

Interpretation:

- this is a smaller gain than try 20, but it is still real and repeatable
- the long single-request kernel time improved from about `1.69 ms` to about `1.65 ms`
- the trace replay cases improved in the same direction
- the result supports the updated diagnosis: after the reducer rewrite, the remaining page merge path is large enough that local simplification there still matters

This is the new active baseline.

#### Try 28: simplify the final two-half merge using page-half ordering instead of generic tie-break checks

The next micro-experiment tried to exploit one more structural property of the current page merge:

- keep try 25's reducer, scratch layout, barriers, and final store path unchanged
- specialize `merge_top2_sorted_pairs` for the current survivor kernel's exact merge domain:
  - `a_*` always comes from the lower 32-token half-page
  - `b_*` always comes from the upper 32-token half-page
- use that ordering to resolve equal-score ties by side instead of calling the generic `is_better_candidate(...)` helper for every comparison

Why this looked plausible:

- the current page merge already relies on each warp partial being locally sorted
- cross-half index ordering is also fixed, so some generic score+index comparisons looked redundant
- after try 25, the final page merge is one of the few remaining small scalar blocks in the hot path

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshots:

With `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.030 ms` | `0.050 ms` |
| `synthetic_1x8192_8k` | `0.544 ms` | `1.630 ms` |

Trace replay snapshot with `--trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt --trace-limit 2 --iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel | Dense e2e | Survivor e2e | Recall@128 | Mass recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trace_single_req_8192x2048` | `0.546 ms` | `1.875 ms` | `1.216 ms` | `2.011 ms` | `0.2593` | `0.9456` |
| `trace_single_req_8192x4096` | `0.550 ms` | `1.632 ms` | `1.363 ms` | `1.768 ms` | `0.6260` | `0.9498` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `4,744,541 ns` across `6` instances, avg `790,757 ns`
- previous try-25 reference point: avg `790,320 ns`

Interpretation:

- the long synthetic case was effectively flat, but the trace replay and Nsight summary were slightly worse
- the generic comparison helper was not the right remaining target
- the experiment was reverted

#### Try 30: compress shared warp-partial indices to local 16-bit offsets

The next micro-experiment tried to cut shared scratch bandwidth and footprint for the page merge:

- keep try 25's reducer, merge structure, and barriers unchanged
- keep storing warp-partial scores as one `float2`
- replace shared `int2` absolute token indices with one packed `uint32` holding two local 16-bit offsets
- reconstruct absolute indices during the final page merge from:
  - `page_token_base`
  - the warp-half (`+0` or `+32`)
  - the packed local offsets

Why this looked plausible:

- within one warp half, the top-2 indices always lie in a 32-token window
- storing full 32-bit absolute indices in shared scratch is overkill for that intermediate state
- this looked like a targeted way to reduce scratch traffic without changing the survivor contract

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.030 ms` | `0.091 ms` |
| `synthetic_1x8192_8k` | `0.543 ms` | `1.735 ms` |

Interpretation:

- correctness held, but the long synthetic case regressed sharply relative to try 25 (`1.630 ms`)
- the extra reconstruction logic and changed shared layout cost more than the smaller scratch footprint saved
- the experiment was reverted

#### Try 31: use ballot + lane ordering instead of `reduce_min` to recover the top-2 indices

The next reducer experiment tried to shave more cost off the now-dominant hardware-reduction path:

- keep try 25's two `reduce_max` passes for the best and second-best scores
- replace the two `reduce_min` tie-break recoveries with:
  - `__ballot_sync` on matching lanes
  - `__ffs()` to select the earliest matching lane
  - `__shfl_sync` to fetch the winner index from that lane

Why this looked plausible:

- within one warp-half, token indices are monotonic with lane id
- on equal scores, the earliest matching lane is therefore also the smallest valid token index
- in principle, this could replace two hardware `reduce_min` operations with lighter ballot/shuffle logic

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.026 ms` | `0.083 ms` |
| `synthetic_1x8192_8k` | `0.543 ms` | `2.137 ms` |

Interpretation:

- correctness held, but the long synthetic case regressed badly relative to try 25 (`1.630 ms`)
- the two `reduce_min` instructions are not the main cost inside the new reducer
- the added ballot/ffs/shuffle sequence made the warp-local hot path worse, not better
- the experiment was reverted

#### Try 32: lower the survivor-path warpgroup register allocation from 224 to 208

The next experiment tried a resource-tuning pass instead of another reducer rewrite:

- keep the active try-25 kernel logic unchanged
- reduce the survivor-path `warpgroup_reg_alloc<kNumMathRegisters>()` budget from `224` to `208`
- leave the dense paged-QK path unchanged

Why this looked plausible:

- the survivor kernel has been simplified substantially since stage 1
- the explicit register allocation hint may now be looser than necessary
- if the live range is already below `224`, lowering the allocation could improve scheduling pressure or occupancy without changing the algorithm

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.018 ms` | `0.050 ms` |
| `synthetic_1x8192_8k` | `0.543 ms` | `1.638 ms` |

Interpretation:

- correctness held, but the long synthetic case regressed slightly relative to the try-25 baseline (`1.626-1.630 ms`)
- the current survivor hot path does not benefit from a smaller explicit register allocation budget at `208`
- the experiment was reverted

#### Try 33: let `lane_idx == row_idx` spill the row-local warp partial instead of lane 0

The next micro-experiment changed only which lane writes each row's warp-local top-2 scratch record:

- keep the try-25-family reducer, merge, scratch layout, and barriers unchanged
- keep the per-row scratch indexing as `(row_idx, warp_idx, survivor_slot)`
- replace the spill guard:
  - from `if (lane_idx == 0)`
  - to `if (lane_idx == row_idx)`

Why this looked plausible:

- each row already owns a dedicated shared scratch record
- spreading the writes across lanes looked like a cheap way to reduce repeated lane-0 store pressure
- it was a minimal test before attempting the larger stage-2 ownership rewrite

Observed focused test result after restoring `lane_idx == 0`:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128` after the restore:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.035 ms` | `0.058 ms` |
| `synthetic_1x8192_8k` | `0.543 ms` | `1.628 ms` |

Interpretation:

- the `lane_idx == row_idx` variant was not worth keeping
- restoring lane-0 spill brings the long synthetic case back to the expected try-25-family window at about `1.63 ms`
- this is another sign that tiny writer-lane reshuffles are no longer the path to a meaningful win

#### Try 34: keep only odd-warp page partials in shared scratch and let even row-owner lanes keep their side in registers

The next structural experiment tested the first real one-sided page merge contract:

- keep the try-25 reducer and barriers unchanged
- shrink the shared scratch so it stores only the odd-warp half-page partials
- let each even warp lane `lane_idx == row_idx` keep that row's even-half top-2 pair live in registers across the page
- merge those even registers with the odd shared partial after the page-team barrier

Why this looked promising:

- it removes half of the warp-partial shared stores
- it removes all even-side shared reloads in the final page merge
- it is the smallest concrete step toward page-owned survivor state without remapping the TMEM consumer yet

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.023 ms` | `0.053 ms` |
| `synthetic_1x8192_8k` | `0.544 ms` | `1.653 ms` |

Interpretation:

- correctness held, but the long synthetic case regressed relative to try 25 (`1.628-1.630 ms`)
- removing the even-side spills as well was too aggressive in this form
- the extra odd/even split in the spill contract cost more than the saved shared traffic
- the experiment was reverted

#### Try 35: keep the even page partial live in registers, but keep the baseline shared spill contract

The next follow-up kept the same one-sided-merge idea, but avoided changing the scratch contract itself:

- preserve the baseline shared spill layout and scratch size
- keep lane-0 shared partial writes for both warps exactly as in try 25
- additionally let each even warp lane `lane_idx == row_idx` capture that row's even-half top-2 pair in registers
- during the final page merge, use those even-side registers directly and only reload the odd-side pair from shared scratch

Why this was more plausible than try 34:

- it keeps the producer side identical to the known-good baseline
- it removes only the even-side shared reloads from the final merge
- it still moves one side of the page survivor state online longer, which is the key stage-2 direction

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.018 ms` | `0.050 ms` |
| `synthetic_1x8192_8k` | `0.543 ms` | `1.267 ms` |

Trace replay snapshot with `--trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt --trace-limit 2 --iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel | Dense e2e | Survivor e2e | Recall@128 | Mass recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trace_single_req_8192x2048` | `0.547 ms` | `1.266 ms` | `0.995 ms` | `1.411 ms` | `0.2593` | `0.9456` |
| `trace_single_req_8192x4096` | `0.552 ms` | `1.280 ms` | `1.362 ms` | `1.428 ms` | `0.6260` | `0.9498` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `3,711,136 ns` across `6` instances, avg `618,523 ns`
- previous try-25 reference point: avg `790,320 ns`

Interpretation:

- this is the first structural page-merge change after try 25 that produces a clear win on the hot long-context path
- the long synthetic case moved from about `1.628-1.630 ms` to about `1.267 ms`
- the trace replay cases improved in the same direction, to about `1.27-1.28 ms`
- Nsight confirms the hot survivor kernel itself dropped by about `22%`
- the gain comes from keeping one side of the page merge online longer without disturbing the producer-side contract

This is the new active baseline.

#### Try 36: parity-buffer only the odd-warp scratch and remove the second page-team barrier

The next follow-up tried to convert the try-35 one-sided merge win into an actual barrier removal:

- keep the try-35 even-side register-cached merge
- store only the odd-warp partials in shared scratch
- double-buffer that odd-side scratch by `kv_split_idx` parity
- remove the second `64`-thread page-team barrier after the final merge/store

Why this looked plausible:

- try 35 already proved the even side no longer needs shared reloads
- odd-only parity buffering fits in the same scratch footprint as the old full shared scratch
- if the post-merge barrier was only protecting scratch reuse, this is the smallest version that should make it unnecessary

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.023 ms` | `0.060 ms` |
| `synthetic_1x8192_8k` | `0.544 ms` | `1.454 ms` |

Interpretation:

- correctness held, so the odd-only parity-buffered contract itself is viable
- but the long synthetic case regressed substantially relative to try 35 (`1.267 ms`)
- the removed post-merge barrier still does not pay for the extra parity-buffered scratch/control complexity in the current pipeline
- the experiment was reverted

#### Try 37: keep try-35 merge behavior but stop spilling the even warp to shared scratch

The next micro-follow-up isolated just the dead even-side shared stores:

- keep try 35's even-side register-cached final merge
- keep the original shared scratch layout, sizing, and both page-team barriers unchanged
- change the spill so only the odd warp still writes shared scratch
- leave the even warp using only its row-owner registers plus the odd shared reload at merge time

Why this was worth isolating:

- in try 35, the even-side shared spill is no longer consumed by the final merge
- this looked like a chance to remove dead producer-side shared traffic without touching the synchronization contract

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.022 ms` | `0.080 ms` |
| `synthetic_1x8192_8k` | `0.544 ms` | `1.460 ms` |

Interpretation:

- correctness held, but the long synthetic case again regressed sharply relative to try 35
- simply removing the apparently dead even-side shared spill hurts codegen or warp scheduling enough to outweigh the saved stores
- this suggests the current fast path is sensitive to producer-side symmetry, not just final-merge load count
- the experiment was reverted

#### Try 38: swap the page-owner warp so the odd warp keeps its partial live and reloads the even side from shared

The next structural variant kept the same one-sided merge idea as try 35, but changed which sibling warp owns the page epilogue:

- preserve the baseline shared spill contract for both warps
- let the odd warp lane `lane_idx == row_idx` keep that row's odd-half top-2 pair live in registers
- perform the final page merge and store from the odd warp instead of the even warp
- reload only the even-side shared pair during the final merge

Why this looked worth testing:

- try 35 proved that one-sided register-cached merge is a real win
- it was still unclear whether the win depended on specifically choosing the even warp as page owner
- the odd-owner variant is a minimal ownership remap that does not disturb the producer-side symmetry that try 37 lost

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshots:

With `--iters 10 --warmup 3 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.082 ms` | `0.213 ms` |
| `synthetic_1x8192_8k` | `0.541 ms` | `1.262 ms` |

Trace replay snapshot with `--trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt --trace-limit 2 --iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel | Dense e2e | Survivor e2e | Recall@128 | Mass recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trace_single_req_8192x2048` | `0.544 ms` | `1.262 ms` | `1.005 ms` | `1.406 ms` | `0.2593` | `0.9456` |
| `trace_single_req_8192x4096` | `0.558 ms` | `1.282 ms` | `1.362 ms` | `1.418 ms` | `0.6260` | `0.9498` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `3,658,144 ns` across `6` instances, avg `609,691 ns`
- previous try-35 reference point: avg `618,523 ns`

Interpretation:

- the long synthetic case improved slightly relative to try 35 (`1.264-1.267 ms`)
- the Nsight hot-kernel average also improved slightly, from about `618.5 us` to about `609.7 us`
- the small batched case remained noisy and was worse in this run, so the gain is narrow rather than broad
- still, this is a real directional win on the important long single-request path and is worth keeping as the new baseline

This is the new active baseline.

#### Try 39: keep the odd warp as page owner, but stop spilling the dead odd-side shared partial

The next mirror of try 37 tested whether the kept try-38 baseline could drop the now-dead owner-side shared spill:

- keep try 38's odd-owner register-cached page merge
- keep the original shared scratch layout, sizing, and both page-team barriers unchanged
- stop writing the odd warp's shared partials
- leave the even warp still spilling to shared for the final odd-owner merge reload

Why this looked plausible:

- in try 38, the odd-owner registers already replace the odd-side shared reload
- that makes the odd shared spill look dead on the consumer side
- unlike try 36, this does not alter scratch layout or barrier structure

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.018 ms` | `0.057 ms` |
| `synthetic_1x8192_8k` | `0.543 ms` | `1.457 ms` |

Interpretation:

- correctness held, but the long synthetic case regressed badly relative to try 38 (`1.262-1.267 ms`)
- this mirrors try 37's lesson on the even-owner baseline: deleting the apparently dead owner-side spill hurts more than it helps
- the current fast path is still sensitive to producer-side symmetry or codegen shape, not just consumer-visible traffic
- the experiment was reverted

#### Try 40: keep try-38 ownership, but let only the even warp use `lane_idx == row_idx` for the shared spill

The next narrower writer-lane experiment targeted only the side that the odd-owner merge still reloads:

- keep try 38's odd-owner register-cached page merge unchanged
- keep the odd warp on the original `lane_idx == 0` shared spill path
- change only the even warp shared spill writer from `lane_idx == 0` to `lane_idx == row_idx`

Why this was worth isolating:

- try 33 showed that broad writer-lane reshuffles do not help on their own
- but in try 38 the even-side shared partial is the only side that is still consumed by the final merge
- this made the even-side writer lane worth testing separately from the dead odd-side spill path

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.022 ms` | `0.051 ms` |
| `synthetic_1x8192_8k` | `0.543 ms` | `1.354 ms` |

Interpretation:

- correctness held, but the long synthetic case still regressed relative to try 38
- narrowing the writer-lane change to just the reloaded even side is less bad than try 39, but still not a win
- this suggests the remaining bottleneck is not the specific spill lane used for the shared side
- the experiment was reverted

#### Try 41: defer the second shared-side candidate load in the odd-owner final merge

The next merge-path experiment tried to reduce the reloaded side's shared traffic without changing ownership or producer symmetry:

- keep try 38's odd-owner register-cached page merge
- keep both warps spilling shared partials exactly as in the baseline
- in the final odd-owner merge, load only the even side's top-1 candidate first
- load the even side's second candidate only in the branch where it is actually needed for the exact top-2 result

Why this looked plausible:

- try 38 leaves only one shared side in the final merge
- if the owner side already dominates, the reloaded side's second candidate is often irrelevant
- this offered a way to reduce shared loads without deleting spills or changing barriers

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshots:

With `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.021 ms` | `0.059 ms` |
| `synthetic_1x8192_8k` | `0.543 ms` | `1.262 ms` |

With `--iters 10 --warmup 3 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.016 ms` | `0.051 ms` |
| `synthetic_1x8192_8k` | `0.665 ms` | `1.458 ms` |

Trace replay snapshot with `--trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt --trace-limit 2 --iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel | Dense e2e | Survivor e2e | Recall@128 | Mass recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trace_single_req_8192x2048` | `0.544 ms` | `1.264 ms` | `0.997 ms` | `1.415 ms` | `0.2593` | `0.9456` |
| `trace_single_req_8192x4096` | `0.550 ms` | `1.278 ms` | `1.366 ms` | `1.418 ms` | `0.6260` | `0.9498` |

Interpretation:

- correctness held, but the deferred second-candidate load did not produce a stable real win over try 38
- the short `5`-iteration synthetic long case looked flat, but the longer `10`-iteration run regressed materially
- the trace replay cases were effectively flat to slightly worse
- the extra branch/control complexity appears to offset the occasional skipped shared load
- the experiment was reverted

#### Try 42: compact the remaining cross-warp exchange to even-only shared scratch on the odd-owner baseline

The next structural variant tried to shrink the remaining shared exchange itself, not just its merge code:

- keep try 38's odd-owner register-cached page merge
- keep only the even warp's partials in shared scratch, using a compact `(row_idx, page_in_split)` layout
- reduce the extra survivor scratch allocation accordingly
- keep both page-team barriers unchanged

Why this looked plausible:

- on try 38, only the even side is actually reloaded during the final merge
- compacting the scratch to just that reloaded side is the smallest direct way to reduce the surviving cross-warp exchange footprint
- unlike try 36, this keeps the post-merge barrier and does not introduce parity buffering

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.023 ms` | `0.051 ms` |
| `synthetic_1x8192_8k` | `0.544 ms` | `1.470 ms` |

Interpretation:

- correctness held, but the long synthetic case regressed materially relative to try 38 (`1.262-1.267 ms`)
- simply compacting the surviving shared side is not enough; the asymmetry still hurts codegen or scheduling more than it saves scratch traffic
- this reinforces the current diagnosis that the remaining cost is in the cross-warp exchange contract itself, not just the scratch footprint
- the experiment was reverted

#### Try 43: retune the survivor-path warpgroup register allocation to 216 on the try-38 baseline

The next retry revisited the explicit warpgroup register budget after the newer odd-owner merge redesign:

- keep the try-38 odd-owner register-cached page merge unchanged
- reduce the survivor-path `warpgroup_reg_alloc<kNumMathRegisters>()` hint
  - from `224`
  - to `216`
- leave the dense paged-QK path unchanged

Why this was worth retrying:

- try 32 tested `208` on the older try-25 family and regressed only slightly
- the newer try-38 path changed register live ranges around the page merge
- that made it plausible that a different explicit register budget might now schedule better

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.020 ms` | `0.081 ms` |
| `synthetic_1x8192_8k` | `0.531 ms` | `1.272 ms` |

Interpretation:

- correctness held, but the long synthetic case did not improve relative to the try-38 baseline (`1.262-1.267 ms`)
- lowering the explicit survivor-path register allocation hint to `216` is not a win on the new baseline either
- the experiment was reverted

#### Try 44: alternate the page-owner warp by page index instead of forcing odd-owner for every page

The next ownership experiment tested whether the best owner warp might depend on which page in the split is being processed:

- keep the one-sided register-cached page merge design from try 38
- keep both warps spilling shared partials exactly as in the baseline
- choose the page-owner warp by `page_in_split` parity instead of always using the odd warp
  - even pages keep the odd-owner behavior
  - odd pages switch to even-owner behavior

Why this looked plausible:

- try 35 and try 38 showed that owner choice matters, but only weakly
- pages `0/1` and `2/3` live in different warpgroup neighborhoods inside the split
- an alternating owner policy was the smallest way to test whether the better owner depends on page position rather than one global choice

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.060 ms` | `0.084 ms` |
| `synthetic_1x8192_8k` | `0.544 ms` | `1.269 ms` |

Interpretation:

- correctness held, but the long synthetic case was slightly worse than the try-38 baseline (`1.262-1.267 ms`)
- the small batched case also regressed noticeably in this run
- page-position-dependent owner choice is not a win in the current consumer layout
- the experiment was reverted

#### Try 45: parity-buffer only the remaining even-side scratch on the odd-owner baseline and remove the second page-team barrier

The next structural follow-up retried barrier removal with the newer one-sided merge contract:

- keep try 38's odd-owner register-cached page merge
- keep only the even warp as the shared producer for the surviving cross-warp exchange
- parity-buffer that even-side scratch by `kv_split_idx` parity
- remove the second `64`-thread page-team barrier after the final merge/store

Why this looked like the most plausible barrier-removal variant so far:

- try 38 already proved the odd owner side no longer needs shared reloads
- try 42 showed that shrinking the scratch footprint alone is not enough
- this variant uses parity buffering only for the one shared side that still matters, while avoiding the broader odd/even asymmetry changes that hurt earlier tries

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.022 ms` | `0.082 ms` |
| `synthetic_1x8192_8k` | `0.543 ms` | `1.477 ms` |

Interpretation:

- correctness held, but the long synthetic case regressed sharply relative to try 38 (`1.262-1.267 ms`)
- even the most targeted parity-buffered second-barrier removal variant is still not paying off
- this further supports the conclusion that the remaining bottleneck is not the post-merge barrier in isolation
- the experiment was reverted

#### Try 46: use the idle upper half of the owner warp to preload peer scratch and shuffle it down for the final merge

The next experiment tried to exploit a fixed property of the current support matrix:

- with the supported head counts, `BLOCK_Q = 128 / num_heads`, so only up to `16` rows are active in the final page merge
- in the odd-owner baseline, owner lanes `0..kNumValidTokens-1` do the merge while owner lanes `16..31` are idle

The rewrite therefore tried to split the final merge work inside the owner warp:

- keep try 38's odd-owner register-cached merge contract
- have owner lanes `16..(16 + kNumValidTokens - 1)` load the even-side shared partials
- shuffle those peer values down to owner lanes `0..kNumValidTokens-1`
- let the lower owner lanes perform the exact final merge and store

Why this looked plausible:

- it keeps the same cross-warp dataflow and exactness contract
- it moves the shared loads off the active output lanes
- it uses otherwise idle owner-warp lanes instead of changing barriers or scratch layout

Observed result:

- the focused pytest and benchmark processes stopped making progress and had to be killed
- reverting the change restored normal correctness and benchmark execution immediately

Interpretation:

- this upper-half-lane preload/shuffle variant introduced a real execution hazard in the current kernel shape
- the idea is not safe as an incremental optimization in the present owner-warp merge path
- the experiment was reverted immediately

#### Try 47: fix the upper-half owner-warp preload idea by making all owner lanes participate in the shuffle

The next retry repaired the undefined-lane issue from try 46 instead of abandoning the concept entirely:

- keep try 38's odd-owner register-cached page merge contract
- use owner lanes `16..(16 + kNumValidTokens - 1)` to load the even-side shared partials
- make all odd-warp lanes participate in the `__shfl_sync` calls so the source lanes are active
- let only owner lanes `0..kNumValidTokens-1` consume the shuffled peer values for the exact final merge and store

Why this was still worth checking:

- the original try 46 failure was caused by an invalid shuffle participation pattern, not by the preload idea itself
- the owner warp still has an idle upper half for all supported head counts
- if the corrected version worked, it would move the shared loads off the active output lanes without touching barriers or scratch layout

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.033 ms` | `0.070 ms` |
| `synthetic_1x8192_8k` | `0.544 ms` | `1.460 ms` |

Interpretation:

- correctness held after fixing the shuffle participation bug
- but the corrected upper-half preload/shuffle design still regressed badly relative to try 38 (`1.262-1.267 ms`)
- moving the remaining shared loads onto the idle upper lanes does not help once the extra shuffle/control cost is included
- the experiment was reverted

#### Try 48: reduce page-team barrier participants to only the actual spill/merge lanes

The next experiment revisited the barrier contract directly instead of the merge code:

- keep try 38's odd-owner register-cached page merge unchanged
- keep the shared scratch layout unchanged
- change the page-team named barriers from the full `64`-thread page team to only the lanes that actually participate
  - even warp: only `lane_idx == 0`
  - odd owner warp: only `lane_idx < kNumValidTokens`
- intended barrier count: `kNumValidTokens + 1`

Why this looked plausible:

- on the active support matrix, only one even-warp lane produces the shared side that survives to the final merge
- only `kNumValidTokens <= 16` odd-owner lanes actually consume that side and write survivors
- if the named barrier cost scales materially with participant count, this is the narrowest way to test it without changing ownership or scratch lifetime

Observed result:

- the first implementation did not compile
- the reduced participant-count symbol was not in scope at the survivor barrier sites
- NVCC failed with `identifier "kPageParticipantCount" is undefined`

Interpretation:

- this attempt never reached correctness or performance validation
- the failed patch was reverted immediately, restoring the original `64`-thread page-team barriers from try 38
- more importantly, even if this variant compiles later, it is still only a barrier-contract tweak rather than the deeper ownership remap the kernel now appears to need

#### Try 49: split final page ownership by row range so both sibling warps participate in the page epilogue

The next structural experiment finally changed the page-epilogue ownership pattern instead of only trimming barriers or scratch:

- keep try 38's shared spill layout and both page-team barriers
- keep `lane_idx == row_idx` register-cached local top-2 state, but no longer force a single odd-warp page owner
- split the active rows by range:
  - even warp owns low rows `0 .. ceil(kNumValidTokens / 2) - 1`
  - odd warp owns high rows `ceil(kNumValidTokens / 2) .. kNumValidTokens - 1`
- after the barrier, each warp merges its owned rows with the peer warp's shared partials and writes survivors directly

Why this looked worth testing:

- try 38 still leaves only one sibling warp doing the final page merge and store
- if the remaining cost partly comes from skewed owner-lane activity or the forced odd-owner epilogue shape, row-range ownership is the smallest real remap that exercises both sibling warps
- unlike the deeper TMEM-consumer rewrite, this variant preserves the current half-page producer mapping and is easy to validate

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshots:

With `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.018 ms` | `0.052 ms` |
| `synthetic_1x8192_8k` | `0.543 ms` | `1.273 ms` |

With `--iters 10 --warmup 3 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.023 ms` | `0.062 ms` |
| `synthetic_1x8192_8k` | `0.540 ms` | `1.273 ms` |

Interpretation:

- correctness held, so the row-range ownership split is a valid kernel shape
- but it does not improve the important long single-request path relative to the try-38 family baseline (`~1.268 ms` on the same rerun cadence)
- this suggests the remaining cost is not mainly that only one sibling warp performs the final merge/store; keeping the same half-page producer mapping still leaves essentially the same bottleneck
- the experiment was reverted

#### Try 50: use one even warp plus `SM100_TMEM_LOAD_32dp32b16x` to consume a full 64-token page directly

The next prototype finally changed the TMEM-consumer shape rather than only the post-load ownership:

- specialize only the active `kNumHeads == 8` case
- let only the even warp in each page team perform the survivor reduction
- replace the per-row `8x` TMEM load with one `16x` TMEM load so one warp can read `16` FP32 accum values per lane
- interpret that as one warp owning the full `64`-token page and eliminate the cross-warp page merge on that path

Why this was the right next test:

- with `num_heads == 8`, a `16x` TMEM load exposes exactly `2` token-worths of accumulators per lane
- that is the first kernel change that plausibly lets one warp consume both `32`-token halves of a page directly
- if the layout mapping were straightforward, this would remove the surviving cross-warp exchange entirely for the main benchmark case

What happened:

- the kernel compiled and ran
- the direct single-warp page path was close enough to produce plausible survivor outputs
- but it was not exact, and the focused pytest failed page-survivor score equality

Two mapping guesses were tried for the second token lane:

- `kv_offset` plus `32`
- adjacent token-pair ownership derived from `kv_offset + lane_idx`

Observed result:

- both variants failed correctness with page-survivor score mismatch around `~0.03`
- the wrong path still produced structured, near-correct survivors instead of garbage or execution failure

Interpretation:

- this is the strongest evidence so far that a true single-warp full-page consumer path is feasible on the active `num_heads == 8` case
- the blocker is not the high-level idea; the blocker is the exact value/index layout exposed by `SM100_TMEM_LOAD_32dp32b16x`
- the second half-page values are not laid out in the naive contiguous or naive adjacent-token interpretation
- the experiment was reverted, restoring the try-38 baseline

Next implication:

- the next step is to decode the exact `16x` TMEM value-to-token mapping, likely via `make_tmem_copy` / `Copy_Traits<SM100_TMEM_LOAD_32dp32b16x>` rather than more guess-and-check index arithmetic
- if that mapping can be recovered, this remains the most credible path toward eliminating the remaining cross-warp survivor exchange on the main benchmark shape

### TMEM `16x` mapping milestone

The follow-up helper now exists at `scripts/inspect_sm100_tmem_load16x.cu`.

It compiles with:

```bash
/usr/local/cuda/bin/nvcc -std=c++20 \
  -I/home/yiliu7/workspace/mm-msa/python/fmha_sm100/cutlass/include \
  -I/home/yiliu7/workspace/mm-msa/python/fmha_sm100/cutlass/tools/util/include \
  scripts/inspect_sm100_tmem_load16x.cu \
  -o /tmp/inspect_sm100_tmem_load16x
```

Observed mapping on the active `kNumHeads == 8` accumulator fragment:

- `SM100_TMEM_LOAD_32dp32b8x`:
  - one lane owns one token row
  - each load group returns one Q row worth of `8` heads for that token
  - example for lane `0`: group `0` is `(token 0, row 0, heads 0..7)`, group `1` is `(token 0, row 1, heads 0..7)`
- `SM100_TMEM_LOAD_32dp32b16x`:
  - one lane still owns the same token row
  - each load group returns `2` adjacent Q rows for that same token, not a second token
  - example for lane `0`: group `0` is `(token 0, row 0, heads 0..7)` plus `(token 0, row 1, heads 0..7)`

Interpretation:

- the wider `16x` load expands along the row/head (`N`) dimension, not the token (`M`) dimension
- try 50 failed because the second `8` values are not "token `+32`" or "adjacent token pair"; they are the next Q row at the same token lane
- this invalidates the simplest one-warp full-`64`-token page idea based only on swapping `8x` for `16x`
- a true page-owned single-consumer path now clearly needs a deeper `M`-dimension remap, not just a wider TMEM load opcode

### TMEM source-walk milestone

The helper was then extended to inspect `partition_S` as well as `partition_D`.

This exposed the missing live-kernel detail:

- for `8x`, one successive load group advances the source token while the destination row advances by `1`
- for `16x`, one successive load group still advances the source token, while the destination row advances by `2`

Concrete lane-0 examples from the helper:

- `8x`
  - group `0` source: `(token 0, row 0, heads 0..7)`
  - group `1` source: `(token 1, row 0, heads 0..7)`
  - group `0` destination: `(token 0, row 0, heads 0..7)`
  - group `1` destination: `(token 0, row 1, heads 0..7)`
- `16x`
  - group `0` source: `(token 0, rows 0..1, heads 0..7)`
  - group `1` source: `(token 1, rows 0..1, heads 0..7)`
  - group `0` destination: `(token 0, rows 0..1, heads 0..7)`
  - group `1` destination: `(token 0, rows 2..3, heads 0..7)`

Interpretation:

- the failed row-pair kernel in try 51 was not just using the wrong increment constant
- the next `16x` load at the natural source walk does not mean "same token, next row pair"
- it means "next token, same source row pair", while the destination fragment advances to later rows
- so a row-pair `16x` path cannot be repaired with a small address tweak on the current consumer contract
- this sharply strengthens the case that the next useful redesign must change `M`-dimension ownership, not just load width

### TMEM warp-partition milestone

The helper was then extended one step further with `make_tmem_warp_partitioner(tacc)`.

Observed warp-level partitioning of the active accumulator fragment:

- warp `0` covers tokens `0..31`
- warp `1` covers tokens `32..63`
- warp `2` covers tokens `64..95`
- warp `3` covers tokens `96..127`

Interpretation:

- the sibling-warp page teams in the live kernel are not an accidental bookkeeping choice
- they are exactly how the current TMEM accumulator tile is partitioned in the `M` dimension
- for the active `page_kv=64` shape, one page naturally spans two adjacent warp partitions
- this means the remaining survivor bottleneck is tied directly to the warp-level TMEM partition, not just to the later top-2 merge code
- the next real optimization has to either:
  - change that warp-level `M` partition itself, or
  - introduce a different page-team ownership contract on top of it that is cheaper than the current shared top-2 exchange

#### Try 51: use the decoded `16x` mapping as a row-pair consumer while keeping the try-38 merge path

The next narrow experiment used the helper result directly instead of guessing another page-half mapping:

- specialize only the active `kNumHeads == 8` case
- keep the try-38 odd-owner merge and all page-team barrier behavior unchanged
- replace two consecutive row-wise `8x` TMEM loads with one `16x` TMEM load
- reduce two adjacent Q rows from that single load, using the decoded `(same token, next row)` layout

Why this was worth trying immediately:

- it is the cheapest kernel that exploits the now-known `16x` layout without touching page ownership
- if correct, it would cut TMEM load/fence traffic in half for the main benchmark shape
- it directly tests whether TMEM-consume frequency is still a major part of the remaining gap

Observed focused test result:

- `1 failed, 5 deselected`
- page-survivor score diff jumped to about `0.4309`

Observed benchmark snapshot before revert:

| Case | Dense kernel | Survivor kernel | Recall@128 | Mass recall |
| --- | ---: | ---: | ---: | ---: |
| `synthetic_4x8_8k` | `0.017 ms` | `0.052 ms` | `0.3042` | `0.3817` |
| `synthetic_1x8192_8k` | `0.554 ms` | `1.115 ms` | `0.3092` | `0.4991` |

Interpretation:

- the raw kernel-time signal is encouraging, but the path is not exact and cannot be kept
- the decoded helper mapping is still not sufficient to make `16x` a drop-in replacement for two live-kernel `8x` row consumes
- the later source-walk helper result explains why: the natural `16x` load progression advances token, not "same-token next row-pair"
- the experiment was reverted, restoring the try-38 baseline

Next implication:

- the helper is still valuable, because it disproved both the naive token-pair interpretation and the later row-pair repair idea
- the next serious TMEM-consumer attempt should stop treating `16x` as a local substitution for two `8x` row consumes
- the higher-value next path is an explicit `M`-dimension remap across sibling warps or page teams

#### Try 29: revisit per-row cached `row_output_base[]` after the reducer rewrite

The next retry revisited an older address-hoisting idea on top of the much faster try-25 baseline:

- keep try 25's reducer, merge, and TMEM consumer cleanup unchanged
- add `row_output_bases[i] = row_indices[i] * survivor_row_stride` once per Q-block
- use `row_output_bases[row_idx] + split_output_base` for the final survivor store

Why it was worth retrying:

- the original stage-1-era version of this idea regressed badly, but that was before the large try-20 reducer win
- after tries 20, 22, 24, and 25, the final survivor store path is a much larger fraction of the remaining kernel time

Observed result:

- correctness still held
- the long synthetic case regressed back to about `1.69 ms`

Interpretation:

- even on the new baseline, the extra per-row cached 64-bit base state costs more than the saved multiply in the final store path
- this repeats the earlier lesson from try 10 rather than overturning it
- the retry was reverted, and the active baseline remains try 25

#### Try 27: interleave shared scratch as one packed `(float2, int2)` struct per warp partial

The next micro-experiment tried to reduce shared-memory traffic in the page merge by changing the scratch layout itself:

- keep try 25's reducer, merge logic, and barriers unchanged
- replace the separate `split_scores_smem` and `split_indices_smem` arrays
- use one `alignas(16)` packed scratch record per warp partial:
  - `float2 scores`
  - `int2 indices`
- write one packed struct per warp-local top-2 result
- load one packed struct per warp partial during the final page merge

Why this looked plausible:

- the final page merge still performs two shared loads per partial: one for scores and one for indices
- a packed struct looked like a way to encourage one wider shared transaction and reduce scratch addressing overhead
- this is a much smaller change than altering the page-team ownership model

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.021 ms` | `0.068 ms` |
| `synthetic_1x8192_8k` | `0.545 ms` | `1.640 ms` |

Interpretation:

- correctness held, but the packed scratch layout slightly regressed the long single-request case relative to try 25 (`1.630 ms`)
- the changed shared layout and codegen did not produce the hoped-for load/store simplification
- the experiment was reverted

#### Try 26: skip TMEM consume and reduction for warp-half pages that are fully out of range

The next experiment tried to exploit the fact that many rows in the synthetic long-prefill benchmark have short random context lengths:

- keep try 25's reducer, merge, and store path unchanged
- compute the warp-half token span once per split:
  - `warp_kv_base = kv_offset - lane_idx`
  - `warp_kv_end = warp_kv_base + 31`
- if `row_context_len <= warp_kv_base`, skip the TMEM load and weighted reduction entirely for that row/warp half
- if `row_context_len > warp_kv_end`, treat the whole warp half as fully valid and skip the per-lane validity compare
- otherwise fall back to the existing per-lane `kv_offset < row_context_len` validity path

Why this looked promising:

- the `synthetic_1x8192_8k` case does not use monotonic causal lengths; it samples many row context lengths uniformly below the request maximum
- that means a large fraction of later split/warp-half work is logically out of range for many rows
- if those warp halves could bypass both TMEM consume and weighted reduction, the survivor path might recover a significant amount of unnecessary compute

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.021 ms` | `0.051 ms` |
| `synthetic_1x8192_8k` | `0.543 ms` | `1.690 ms` |

Interpretation:

- correctness held, but the long single-request case regressed relative to try 25 (`1.630 ms`)
- the extra warp-uniform control flow and partial-validity branching cost more than the skipped TMEM/reduction work in the current kernel
- this suggests the consumer path is now sensitive to added control complexity even when it skips real arithmetic
- the experiment was reverted

#### Try 25: hoist TMEM row address increment and move the TMEM-empty arrive out of the row loop

The next follow-up targeted the remaining scalar/control work inside the per-row consumer loop:

- keep try 24's reducer, merge, and store path unchanged
- replace `tmem_stage_idx * UMMA_N + row_idx * kNumHeads` with one running `tmem_row_addr` that increments by `kNumHeads`
- remove the `if (i == kNumValidTokens - 1)` branch from the hot row loop
- issue `tcgen05_before_thread_sync()` plus `empty_tmem_barriers[tmem_stage_idx].arrive()` once after the row loop instead

Why this looked plausible:

- after tries 20, 22, and 24, more of the remaining overhead is scalar/control rather than heavy reduction work
- the old code still did a branch test on every row just to trigger one final TMEM barrier arrive
- the TMEM address arithmetic also repeated the same stage-base multiply every row

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshots:

With `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.019 ms` | `0.052 ms` |
| `synthetic_1x8192_8k` | `0.544 ms` | `1.630 ms` |

Trace replay snapshot with `--trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt --trace-limit 2 --iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel | Dense e2e | Survivor e2e | Recall@128 | Mass recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trace_single_req_8192x2048` | `0.547 ms` | `1.631 ms` | `1.006 ms` | `1.769 ms` | `0.2593` | `0.9456` |
| `trace_single_req_8192x4096` | `0.553 ms` | `1.631 ms` | `1.363 ms` | `1.775 ms` | `0.6260` | `0.9498` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `4,741,919 ns` across `6` instances, avg `790,320 ns`
- previous try-24 reference point: avg `795,712 ns`

Interpretation:

- this is a very small gain, but it is consistent across the synthetic long case and the Nsight kernel summary
- the hot kernel moved from about `1.631-1.647 ms` to about `1.630-1.635 ms`
- the result is exactly the kind of tail cleanup expected once the big reducer cost is already gone

This is the new active baseline.

#### Try 23: double-buffer the page scratch and remove the second page-team barrier

The next experiment revisited the old barrier-removal idea on top of the try-22 baseline:

- double-buffer the split scratch by `kv_split_idx` parity
- keep the first `64`-thread page-team barrier after warp partial spill
- remove the second `64`-thread page-team barrier after the final merge/store

Motivation:

- try 22 made the page merge lighter, so the post-merge barrier looked even more exposed
- the parity-buffered scratch should, in principle, let the next split write a different buffer while the even warp finishes reading the current one

Observed result:

- the focused test/benchmark path hit `CUDA_ERROR_ILLEGAL_ADDRESS`
- the failure surfaced during downstream survivor merge, consistent with survivor scratch corruption or an unresolved lifetime hazard

Interpretation:

- even with parity-buffered scratch, the removed post-merge barrier is still protecting a real dependency in the current page-team control flow
- this repeats the core lesson from try 16: the second page-team barrier is not merely incidental bookkeeping
- the experiment was reverted immediately

#### Try 24: hoist the split-local output base out of the per-row survivor store

The next follow-up targeted one of the last remaining scalar address-generation steps in the hot final store path:

- keep try 22's hardware-reduction warp top-2 and specialized page merge unchanged
- precompute the split-local output base once per warp per split:
  - `chunk_idx * survivor_chunk_stride + slot_base + page_in_split * 2`
- keep only the row-stride multiply in the per-row store path

Why retry this class of idea now:

- an earlier address-hoist attempt regressed badly before the reducer rewrite
- after tries 20 and 22, the reducer and merge are much lighter, so the relative cost of scalar address math is larger
- this version is also narrower than the old attempt: it hoists only the split-local invariant part and does not add a per-row cached output-base array

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshots:

With `--iters 5 --warmup 2 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.020 ms` | `0.051 ms` |
| `synthetic_1x8192_8k` | `0.547 ms` | `1.631 ms` |

Trace replay snapshot with `--trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt --trace-limit 2 --iters 3 --warmup 1 --topk 128`:

| Case | Dense kernel | Survivor kernel | Dense e2e | Survivor e2e | Recall@128 | Mass recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `trace_single_req_8192x2048` | `0.607 ms` | `1.858 ms` | `1.212 ms` | `2.002 ms` | `0.2593` | `0.9456` |
| `trace_single_req_8192x4096` | `0.549 ms` | `1.643 ms` | `1.364 ms` | `1.774 ms` | `0.6260` | `0.9498` |

Nsight kernel summary from a one-iteration profile:

- `sm100_paged_mqa_page_survivor`: total `4,774,271 ns` across `6` instances, avg `795,712 ns`
- previous try-22 reference point: avg `803,509 ns`

Interpretation:

- this is another small but real win on the synthetic long single-request case
- the hot kernel moved from about `1.651 ms` to about `1.631 ms`
- the Nsight kernel summary improved in the same direction
- the 2048 trace replay case was noisy/regressed in this run, but the 4096 trace replay case improved and the synthetic long case remains the most stable comparison axis here

This is the new active baseline.

### Compiled-Kernel Resource Check

`cuobjdump -res-usage` on the current FP8 long-prefill benchmark instantiations shows:

- dense paged QK: `REG=168`, `STATIC SHARED=1024`, `LOCAL=0`
- survivor kernel: `REG=168`, `STATIC SHARED=1024`, `LOCAL=0`

Interpretation:

- the large survivor slowdown is not explained by higher register count
- it is not explained by static shared-memory growth either
- the bottleneck is therefore in executed instruction mix / synchronization / TMEM-consumer behavior, not simple occupancy collapse from compile-time resources

### Compiled-SASS Clue

A quick `cuobjdump -sass` comparison is consistent with the reducer being instruction-heavy even after the split-wide materialization rewrite:

- dense kernel matched only about `115` lines for `BAR|MBAR|SHFL|DEPBAR`
- survivor kernel matched about `693`

This is not a precise performance model, but it does reinforce the current diagnosis:

- the survivor hot path is still paying for a lot more consumer-side scalar/control work than dense QK
- barrier trimming helps only slightly because the remaining instruction burden is still much larger

### Updated Diagnosis

The first reducer rewrite proved that split-wide shared-memory score materialization was a large cost, the third try shows that per-row reducer barriers also matter somewhat, and the resource check shows this is not mainly an occupancy problem. The remaining gap is still not mainly a barrier-count problem.

The deeper remaining problem is:

- TMEM consumers are still organized around 32-row warp slices
- a 64-token page naturally spans 2 warps in the current consumer mapping
- survivor maintenance still happens after per-token scalarization instead of as a page-native epilogue

In other words, the kernel is now better than stage 1, but it is still structurally “token-first, then reduce,” not “page-first epilogue.”

### Concrete Constraint Found While Exploring Stage 2

The natural next idea was a one-warp-per-page epilogue, but the current TMEM load shape blocks a clean implementation in the existing consumer layout:

- the current `SM100_TMEM_LOAD_32dp32b*x` path is fundamentally a 32-row warp load
- in the current MQA layout, one warp owns 32 token rows at TMEM-consume time
- a 64-token page therefore spans 2 warps, not 1

That means a true one-warp-per-page epilogue is not a small reducer edit. It requires changing how TMEM results are partitioned and consumed, not just how candidates are merged.

## Recommended Next Step

The next kernel should fuse survivor maintenance deeper into the QK epilogue instead of treating it as a post-pass reducer.

Desired properties:

- keep page-local state online while accumulators are still hot
- avoid split-wide shared-memory score materialization
- avoid barrier-heavy reducer structure
- emit only survivor slots, not dense logits
- change the TMEM consumer mapping if needed; barrier tuning alone is not enough

The mental target is:

- same DeepGEMM tiled QK engine
- different epilogue contract
- page-local top-2 state update per token or per small tile

## Concrete Stage-2 Work Plan

1. Preserve the best-known reducer variant as the current baseline.
   - keep the warp-local top-2 plus 2-warp page merge path
   - do not keep the page-local barrier variant as the active baseline

2. Redesign TMEM consumption around page-native work units.
   - the next real step is not another barrier tweak
   - it needs a consumer mapping that does not force each page to span 2 independent warp slices

3. Define the new epilogue-local survivor state layout.
   - likely per row, per page: `(best0_score, best0_idx, best1_score, best1_idx)`
   - keep this state register-resident for as long as possible

4. Keep the stage-1 output contract initially.
   - continue writing `[rows, num_chunks, 128]`
   - do not change the Python/test harness until the kernel is better

5. Reuse the same benchmark and recall harness after each iteration.

## Baseline Restored Before Stage 2

The repo briefly entered another broken intermediate state during the try-48 barrier-participant attempt. That has been repaired, and the active baseline remains the try-38 family:

- the try-20 hardware warp reduction is still active
- the try-22 specialized two-pair merge is still active
- the try-24 split-local output-base hoist is still active
- the try-25 TMEM row-address and post-loop TMEM-empty cleanup is still active
- the try-38 odd-owner register-cached page merge is now active

Re-validated with:

```bash
cd /home/yiliu7/workspace/DeepGEMM
/home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

/home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 5 \
  --warmup 2 \
  --topk 128
```

Observed result after the latest restore:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.054 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.268 ms`

Restore detail:

- the failed try-48 patch changed both the intended barrier participant count and the set of lanes that reached the barrier
- restoring only the participant count would deadlock because only `1 + kNumValidTokens` lanes would still call a `64`-thread named barrier
- the fix was to restore the original try-38 contract completely: all `64` page-team lanes reach both page barriers

This is the correct point to branch the next stage-2 redesign from.

## Concrete Redesign Sketch

The next kernel should not be framed as "the current reducer, but with fewer instructions." It should be framed as "a different TMEM consumer contract that happens to emit the same survivor tensor."

### 1. Ownership model

Use one logical consumer team per `64`-token page:

- today: one page is split across 2 independent 32-row warp slices, then merged
- target: one page team owns all survivor maintenance for that page from TMEM-consume to final store

For the current `split_kv=256` geometry, that means:

- `4` page teams per split
- each page team owns exactly one `PAGE_KV=64` region
- each team updates `BLOCK_Q` row states for that page only

The important change is not the number of threads. The important change is that the page team becomes the unit of survivor ownership, not an after-the-fact merge domain.

### 2. Epilogue-local state

For each active Q row in the block, keep page-local survivor state as:

- `best0_score`
- `best0_index`
- `best1_score`
- `best1_index`

This state should live in registers for the lifetime of one page team's work on one page.

Practical scope for the first implementation:

- do not try to keep all `4` pages of the split live at once
- process one page's rows, flush survivors, then move to the next page in the split

That limits register growth while still eliminating the current 2-warp merge path.

### 3. Consumer loop shape

The current kernel is effectively:

1. load one token-row worth of TMEM data
2. reduce that token to one scalar
3. do a warp-local top-2 over 32 tokens
4. spill warp partials
5. merge the 2 warps for the page

The stage-2 target should instead be:

1. assign a page team to one `64`-token page
2. consume TMEM rows that belong only to that page
3. reduce each token immediately to a scalar score
4. update that page's `(best0, best1)` state online
5. write the two survivors directly once the page is complete

That removes:

- split-wide survivor scratch indexed by math warp
- the paired-warp page merge
- the page-team barrier pair used only to protect shared partials

### 3a. First concrete post-helper checkpoint

The helper work changed the immediate plan twice:

- first, it showed that `16x` is not a naive second-token expansion
- then try 51 plus the later `partition_S` source-walk dump showed that the natural `16x` progression still advances the source token rather than "same-token next row pair"

So the cheap row-pair repair path is now ruled out.

The next practical kernel experiment should therefore be a real ownership remap:

- keep the active support matrix unchanged
- keep `8x` TMEM loads for the first implementation
- stop treating the sibling warps as "32-token producer A" plus "32-token producer B" that merge later
- instead make the sibling warps cooperate to give one logical page owner visibility over both `32`-token halves before survivor state is finalized

The most credible concrete version now is:

- one page team still spans `2` warps
- one warp keeps producing the low `32` tokens, the other the high `32`
- but survivor ownership moves to row subsets or page subsets that can observe both halves without the current shared top-2 pair exchange
- if any shared exchange remains, it should be earlier and more structured than the current final top-2 scratch merge

This is now grounded by the helper result, not just by guesswork:

- `make_tmem_warp_partitioner` shows that the live TMEM tile already partitions the `M` dimension exactly as `32`-token warp slices
- so for `page_kv=64`, the page boundary is exactly a 2-warp boundary in the current fragment layout

Why this is now the right checkpoint:

- the helper disproved the idea that wider TMEM loads alone can collapse the two half-pages into one local consumer
- try 51 showed a tempting kernel-time drop, but the address walk was fundamentally incompatible with exact row-pair substitution
- that means the remaining opportunity is in consumer ownership, not in swapping one TMEM opcode for another

The sharper implication now is:

- a true page-owned redesign requires an explicit `M`-dimension remap across the sibling warps or page team
- that is a larger consumer-contract rewrite, not a load-width substitution

### 4. Shared-memory contract

The first stage-2 version should aggressively minimize new shared state:

- keep existing Q / KV / scale staging unchanged
- do not introduce a new split-wide score buffer
- allow only tiny shared scratch if TMEM consumer reordering needs metadata exchange

If any new shared structure appears, it should be page-team-local and constant-size, not proportional to `BLOCK_Q * num_math_warps`.

### 5. Barrier target

The current survivor path needs two `64`-thread barriers per split-page because warp partials are exchanged through shared memory.

The stage-2 target should be:

- no barrier whose only purpose is reducer scratch visibility
- barriers only where the TMEM / TMA pipeline itself requires them

This is the concrete performance reason to change ownership mapping instead of continuing with merge micro-optimizations.

### 6. Safe implementation sequence

Implement the redesign in narrow checkpoints:

1. keep the current scheduler, output tensor shape, and support matrix unchanged
2. create a page-team-local online top-2 update path for one page without shared partial spill
3. wire that path for one split page while leaving the rest of the split on the old path if needed
4. once correct, expand it to all `4` pages in the split
5. only after that, revisit wider TMEM-consume changes or page-pipelining

This keeps the next attempt debuggable. A full consumer remap and a deeper pipeline rewrite in one jump will be too hard to validate.

## 2026-07-12 Checkpoint: helper restored and fresh device-time gap

Two practical cleanups happened before the next stage-2 rewrite:

- `scripts/inspect_sm100_tmem_load16x.cu` is back to a compilable state
- the failed scalar-TMEM `make_tmem_copy` experiment was backed out after the CUTE static assertion
  - `"The memory pointed to by AtomTVLayout does not exist in the DataLayout."`
- this keeps the helper usable for the fragment-layout investigation without leaving a known-bad local patch in place

Focused correctness still holds on the active try-38 family:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v
```

Observed result:

- `1 passed, 5 deselected`

Fresh benchmark snapshot on the current worktree:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result:

- `synthetic_4x8_8k`: `dense_kernel=0.016 ms`, `survivor_kernel=0.064 ms`
- `synthetic_1x8192_8k`: `dense_kernel=0.540 ms`, `survivor_kernel=1.468 ms`

Because the Python-side benchmark still drifts run to run, the more useful source of truth for the redesign is isolated device kernel time from Nsight Systems.

Commands used:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 nsys profile --force-overwrite=true -t cuda \
  -o /tmp/paged_mqa_dense \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'PY'
import torch
import deep_gemm
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

torch.manual_seed(0)
case = _synthetic_case(name='synthetic_1x8192_8k', batch_size=1, next_n=8192, avg_kv=8192, topk=128, seed=0)
for _ in range(3):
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
    torch.cuda.synchronize()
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
torch.cuda.synchronize()
PY

CUDA_VISIBLE_DEVICES=2 nsys profile --force-overwrite=true -t cuda \
  -o /tmp/paged_mqa_survivor \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'PY'
import torch
import deep_gemm
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

torch.manual_seed(0)
case = _synthetic_case(name='synthetic_1x8192_8k', batch_size=1, next_n=8192, avg_kv=8192, topk=128, seed=0)
for _ in range(3):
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
    torch.cuda.synchronize()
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
torch.cuda.synchronize()
PY

nsys stats --report cuda_gpu_kern_sum --format csv /tmp/paged_mqa_dense.nsys-rep
nsys stats --report cuda_gpu_kern_sum --format csv /tmp/paged_mqa_survivor.nsys-rep
```

Observed device-kernel result on the hot long-context case:

- pure paged QK `sm100_paged_mqa_logits`
  - `4` instances
  - avg `538,352 ns`
- fused survivor `sm100_paged_mqa_page_survivor`
  - `4` instances
  - avg `1,215,575 ns`

Direct implication:

- the fused survivor kernel is still about `2.26x` the pure paged-QK kernel on the exact case that matters
- the extra cost is about `677 us`, which is larger than the full pure-QK kernel itself
- this is strong evidence that the remaining gap is not going to close through more scratch-layout micro-tweaks
- the next serious attempt should target the consumer ownership contract directly, because the current page-epilogue exchange is still dominating the delta

#### Try 52: replace the final cross-warp top2-pair merge with a page-local `64`-score shared scratch scan

The next concrete stage-2 attempt finally stopped doing the old "two warp-local top2 pairs, then merge" contract.

What changed:

- keep the current TMEM producer and `8x` consumer loads unchanged
- keep the page-team barrier structure unchanged for the first try
- replace the split-wide `(row_idx, warp_idx) -> float2/int2` partial scratch with a page-local score scratch
- have each lane write its page-local scalar score into a `[page_in_split][row_idx][token_in_page]` shared tile
- then let the odd page-owner row lanes scan all `64` token scores for that row and form the final page top-2 directly

Why this looked worth testing:

- it is the first implementation that actually makes survivor ownership page-local at the row-owner boundary
- it removes the existing final `merge_top2_sorted_pairs()` path entirely
- it replaces the "top2 over `32`, top2 over `32`, merge two sorted pairs" contract with one page-local `64`-token scan

What happened:

- the kernel compiled
- launch failed at runtime with `CUDA_ERROR_ILLEGAL_ADDRESS`
- the failure reproduced under `CUDA_LAUNCH_BLOCKING=1`
- the crash happened inside `deep_gemm.fp8_paged_mqa_page_survivor(...)`, before the reference-page comparison ran

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 CUDA_LAUNCH_BLOCKING=1 \
  /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v
```

Observed result:

- `RuntimeError: CUDA driver error ... CUDA_ERROR_ILLEGAL_ADDRESS`

Interpretation:

- this does not invalidate the high-level ownership direction
- but it does show that the naive full-page shared-score tile is not a safe drop-in replacement for the current reducer contract
- the first likely trouble spots are the new shared-scratch contract and its interaction with the page-team / TMEM-stage pipeline, not the page-local top-2 scan itself

Disposition:

- the experiment was reverted
- the active kernel remains the validated try-38 baseline

Fresh re-validation after revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.061 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.261 ms`

Immediate implication for the next redesign:

- keep the page-local ownership target
- do not jump straight to a full `[row][64-token]` shared score tile again
- the safer next variant should move ownership earlier while keeping the exchanged state compact, instead of replacing the final merge with a large new scratch surface in one jump

#### Try 53: replace the `32`-lane half-page reducer with `16`-lane token-group partials, then page-owner scan `8` candidates

The next compact stage-2 attempt tried to move ownership earlier without introducing the full `64`-score tile from try 52.

What changed:

- keep the TMEM producer, `8x` loads, page-team barriers, and final survivor output layout unchanged
- split each warp's `32` token half-page into two `16`-lane token groups
- reduce each `16`-lane token group to an exact top-2 pair
- spill those token-group pairs to shared scratch
- let the odd page-owner row lanes scan the resulting `8` candidates for the page
  - `2` groups per warp
  - `2` warps per page
  - `8` total score/index candidates per row after expansion

Why this looked promising:

- it preserves the existing pipeline and compact scratch discipline
- it moves the final owner merge one step earlier than try 38
- it avoids the unsafe full-page score surface from try 52
- it potentially cuts the hot reducer width from `32` lanes to `16` lanes before the final page-local merge

What happened:

- the kernel compiled
- runtime failed with `CUDA_ERROR_ILLEGAL_ADDRESS`
- the failure reproduced both in the focused pytest and in the standalone benchmark

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result:

- both runs failed with illegal-address follow-on errors
- the failure happened inside `deep_gemm.fp8_paged_mqa_page_survivor(...)`, so this variant never reached a trustworthy correctness or performance measurement

Interpretation:

- the direction is still more sensible than try 52: the exchanged state stayed compact and page-local ownership moved earlier
- but the first concrete `16`-lane token-group implementation is not yet safe in the live kernel contract
- the likely problem is in the new shared partial contract or its owner-side addressing, not in the high-level idea of using smaller token groups

Disposition:

- the experiment was reverted
- the active kernel remains the validated try-38 baseline

Fresh re-validation after revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.047 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.260 ms`

Immediate implication:

- the next ownership rewrite should probably stay compact like try 53 rather than wide like try 52
- but it needs much stronger invariants around shared partial indexing and page-owner visibility before it is safe to benchmark

#### Try 54: pack each warp partial into one `16`-byte shared tuple instead of separate `float2` and `int2` arrays

After the two illegal-address ownership rewrites, the next safe incremental attempt targeted the surviving shared exchange itself rather than the ownership contract:

- keep the validated try-38 reducer and page-owner flow unchanged
- replace the split scratch from two arrays
  - `float2` scores
  - `int2` indices
- with one packed `alignas(16)` tuple per `(row_idx, warp_idx)` partial
- store and reload the even-side partial through that packed tuple

Why this looked plausible:

- the logical scratch footprint is unchanged
- it gives the compiler a simpler single-object load/store shape for the only surviving cross-warp partial exchange
- if the current path is instruction-heavy around shared traffic, one packed tuple was the cheapest possible cleanup

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 10 --warmup 3 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.019 ms` | `0.056 ms` |
| `synthetic_1x8192_8k` | `0.539 ms` | `1.261 ms` |

Interpretation:

- correctness held
- the long single-request case was effectively flat to slightly worse relative to the active try-38 baseline window (`~1.260 ms`)
- packing the remaining shared partial into one tuple does not buy a meaningful real win
- the remaining gap is therefore not just about how the even-side partial is represented in shared memory

Disposition:

- the experiment was reverted
- the active kernel remains the validated try-38 baseline

### Scratch-contract helper checkpoint

To make the next ownership rewrite less guess-driven, a small modeling helper now exists:

- `scripts/check_paged_mqa_survivor_contract.py`

It currently checks:

- the live try-38 shared slot indexing
- the try-53 compact `16`-lane token-group slot indexing
- row-owner lane visibility for the current support matrix

Run with:

```bash
cd /home/yiliu7/workspace/DeepGEMM
python3 scripts/check_paged_mqa_survivor_contract.py
```

Observed result:

- all modeled slot/index invariants passed for `num_heads = 8, 16, 32, 64`

Practical implication:

- the try-53 illegal address is not explained by a trivial modeled shared-slot overlap or obvious out-of-bounds index formula
- the next debugging pass should focus on live-kernel synchronization / warp-collective semantics or unmodeled addressing assumptions, not just on the integer slot formulas

#### Try 55: reduce page-team named-barrier participants to the actual spill/merge lanes

The next experiment finally ran the reduced-participant barrier idea that earlier only failed at compile time.

What changed:

- keep the validated try-38 dataflow and shared scratch contract unchanged
- keep both page-team barriers in place
- reduce barrier callers and barrier count to only the lanes that actually participate in the page epilogue
  - even warp: only `lane_idx == 0`
  - odd warp: only `lane_idx < kNumValidTokens`
  - barrier count: `kNumValidTokens + 1`

Why this looked worth checking:

- it is the narrowest possible test of whether the current `64`-thread named barriers are over-synchronizing the hot page merge path
- unlike the earlier parity-buffer tries, it does not change scratch lifetime or page-owner logic
- unlike the failed ownership rewrites, it does not change the reducer contract itself

What happened:

- the first patch was fixed so it compiled
- runtime then failed with `CUDA error: an illegal instruction was encountered`
- the failure reproduced in both the focused pytest and the standalone benchmark

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result:

- both runs failed after launch with illegal-instruction follow-on errors

Interpretation:

- this is stronger evidence than the earlier compile-only failure
- the page-team named barrier on this path is not just a logical arrival count; the live contract appears to require the original full-lane participation pattern
- reducing the caller set is not a safe incremental optimization here, even when the barrier count matches the intended participants

Disposition:

- the experiment was reverted
- the active kernel remains the validated try-38 baseline

Fresh re-validation after revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.050 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.259 ms`

Immediate implication:

- the next stage-2 rewrite should treat page-barrier participation as a hard live-kernel invariant unless the ownership contract itself is redesigned
- this pushes the next debugging pass even more toward consumer-ownership changes or different synchronization structure, not smaller named-barrier counts

#### Try 56: retry the compact `16`-lane token-group ownership rewrite with shuffle-based subwarp reduction

The next retry revisited try 53's compact token-group idea, but replaced the subgroup reduction primitive itself.

What changed:

- keep the same compact ownership concept as try 53
  - split each warp's `32` token half-page into two `16`-lane groups
  - spill one top-2 pair per token group
  - let the page owner scan the resulting `8` candidates
- replace the failed subgroup `__reduce_*` logic with explicit `__shfl_down_sync(..., width=16)` reduction inside each `16`-lane group

Why this was the right retry:

- the new slot-model helper already ruled out the obvious shared-slot overlap / OOB indexing bug
- that left warp-collective semantics as a prime suspect in try 53
- the shuffle-width version is the most direct way to test that theory without changing the compact ownership mapping itself

What happened:

- the kernel compiled
- runtime still failed with `CUDA_ERROR_ILLEGAL_ADDRESS`
- the failure reproduced in both the focused pytest and the standalone benchmark

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result:

- both runs failed with illegal-address follow-on errors

Interpretation:

- this sharply narrows the try-53 diagnosis
- the failure is not just the subgroup `__reduce_*` primitive choice
- the compact ownership mapping itself, or its interaction with the live TMEM/page-team synchronization contract, is still unsafe in the current form

Disposition:

- the experiment was reverted
- the active kernel remains the validated try-38 baseline

Fresh re-validation after revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.062 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.265 ms`

Immediate implication:

- the next ownership rewrite should not spend more cycles swapping subgroup reduction primitives inside the same try-53 mapping
- if compact page-local ownership is still the target, the next step has to change the synchronization / dataflow structure around that mapping, not just the local reduction instruction sequence

#### Try 57: relayout the shared warp partials to page-local `[page][row][warp-in-page]` slots

After the barrier and compact-ownership failures, the next low-risk attempt targeted the shared partial layout itself while keeping the validated try-38 algorithm.

What changed:

- keep try-38's exact reducer, odd-owner merge, and both `64`-thread page barriers unchanged
- keep the same total scratch footprint
- relayout the shared partials from split-wide `(row_idx, warp_idx)` indexing to page-local `(page_in_split, row_idx, warp_in_page)` indexing
- use page-local contiguous slots for both the spill and the odd-owner reload

Why this looked plausible:

- it preserves correctness-critical behavior while changing the address generation and locality of the only surviving cross-warp exchange
- unlike try 42, it keeps both shared sides and keeps producer-side symmetry
- if the current path were paying avoidable cost in indexing or scratch layout, this was the safest way to test it

Observed focused test result:

- `1 passed, 5 deselected`

Observed benchmark snapshot with `--iters 10 --warmup 3 --topk 128`:

| Case | Dense kernel | Survivor kernel |
| --- | ---: | ---: |
| `synthetic_4x8_8k` | `0.082 ms` | `0.114 ms` |
| `synthetic_1x8192_8k` | `0.541 ms` | `1.274 ms` |

Interpretation:

- correctness held
- the long single-request case regressed relative to the try-38 baseline window (`~1.260 ms`)
- page-local relayout alone is therefore not the missing optimization; it likely hurts codegen or shared access behavior more than it helps

Disposition:

- the experiment was reverted
- the active kernel remains the validated try-38 baseline

Fresh re-validation after revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.063 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.260 ms`

Immediate implication:

- simple page-local relayout of the current shared exchange is not enough
- the next real win still has to come from changing ownership/synchronization structure, not just rearranging the surviving try-38 scratch

## Stage-2 Redesign Milestone: page-team paired-lane contract

After the try-52 through try-57 failures, the next step was to stop guessing and prove what the live TMEM consumer layout actually gives us for one `64`-token page team.

### Helper evidence gathered

Two helper scripts are now the concrete design gate before the next live-kernel rewrite:

- `scripts/inspect_sm100_tmem_load16x.cu`
- `scripts/check_paged_mqa_survivor_contract.py`

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
/usr/local/cuda/bin/nvcc -std=c++20 \
  -I/home/yiliu7/workspace/mm-msa/python/fmha_sm100/cutlass/include \
  -I/home/yiliu7/workspace/mm-msa/python/fmha_sm100/cutlass/tools/util/include \
  scripts/inspect_sm100_tmem_load16x.cu \
  -o /tmp/inspect_sm100_tmem_load16x

/tmp/inspect_sm100_tmem_load16x

python3 scripts/check_paged_mqa_survivor_contract.py
```

Observed helper outputs:

- `inspect_sm100_tmem_load16x` confirms the page-team token ownership is exactly contiguous by adjacent warps
  - page `0`: warp `0` owns tokens `[0, 31]`, warp `1` owns `[32, 63]`
  - page `1`: warp `2` owns tokens `[64, 95]`, warp `3` owns `[96, 127]`
  - adjacent warp pairs therefore form clean contiguous `64`-token page views
- the same helper also makes the paired-lane relationship explicit
  - page `0` lane pairs: `(0, 32)`, `(1, 33)`, ..., `(31, 63)`
  - page `1` lane pairs: `(64, 96)`, `(65, 97)`, ..., `(95, 127)`
- `check_paged_mqa_survivor_contract.py` now models a candidate stage-2 page-team reducer contract
  - for `num_heads=8`, try-38 scratch is `2048` bytes of packed top-2 pairs
  - a page-team score-only contract would need `8192` bytes
  - the same contract with explicit indices would need `16384` bytes
  - the modeled slot ownership and token coverage invariants pass for `num_heads = 8, 16, 32, 64`

### What this changes in the redesign

This gives a concrete next stage-2 ownership plan:

- keep the existing Q load, KV load, UMMA issue, and TMEM staging unchanged
- keep the full `64`-thread page barriers for now
- stop reducing both warps to top-2 pairs independently
- instead, treat the adjacent-warp page team as `32` lane-pairs over one `64`-token page

Concretely:

- the even warp spills only its raw per-token scalar page scores for each active row
- the odd warp keeps its own raw per-token scalar scores live in registers
- odd warp lane `l` reloads even score `l`, pairs it with its own token `l + 32`, and reconstructs both token indices from page base plus lane id
- each odd warp lane therefore starts with the local sorted pair for exactly two page-local tokens
- one final `warp_reduce_top2` across the odd warp then produces the exact page top-2 for all `64` tokens

Why this is materially different from try-38:

- try-38 does `warp_reduce_top2` in both warps, then merges two top-2 pairs
- the new contract would remove the even-warp reduction entirely
- it would also remove the final cross-warp packed-pair merge
- the cross-warp exchange becomes one score reload per lane instead of one top-2 pair reload per row-owner lane
- token indices on the even side do not need to be spilled because they are fully reconstructible from `(page_in_split, lane_idx)`

### Current tradeoff and expected kernel touch points

This is not a free win. The main tradeoff is:

- more shared scratch for even-side raw scores
- less warp-collective reduction work and less cross-warp merge logic

The score-only version is the only plausible next attempt:

- storing both scores and indices makes the scratch growth too large for no benefit
- storing only even-side scores keeps the new state compact enough to be realistic

If implemented, the next live-kernel touch points should be:

- `deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh`
  - replace the try-38 survivor hot path with the paired-lane page-team reducer
- `csrc/jit_kernels/impls/sm100_mqa_logits.hpp`
  - resize survivor scratch for the new score-only page-team contract

Immediate implication:

- the next kernel try should be this paired-lane page-team rewrite, not another variant of compact `16`-lane groups, shared-slot relayout, or barrier narrowing
- the helper evidence is now strong enough to justify a structural kernel attempt against the validated try-38 baseline

#### Try 58: first live paired-lane page-team reducer rewrite

The first real stage-2 attempt implemented the paired-lane ownership plan directly in the kernel.

What changed:

- keep the existing Q/KV/TMEM pipeline and full `64`-thread page barriers
- replace try-38's "both warps reduce to top-2, then odd warp merges two pairs" reducer
- even warp now spills one raw scalar score per lane for each active row
- odd warp keeps its own raw scalar scores live in registers
- after the page barrier, odd warp lane `l` pairs the spilled even token `l` with its own token `l + 32`
- reconstruct indices from `kv_offset` and page-local lane position instead of spilling indices
- run two warp reductions on the odd warp to recover page top-1 and top-2

Scratch sizing changed accordingly during the attempt:

- try-38 scratch: packed top-2 pairs per warp / row
- try-58 scratch: score-only page-local `32`-lane spill per page / row

Why this was the right next attempt:

- it is the direct kernel realization of the helper-proven page-team paired-lane contract
- it removes the even-warp top-2 reduction completely
- it also removes the final cross-warp packed-pair merge from try-38

What happened:

- the kernel compiled
- focused pytest failed at runtime with `CUDA_ERROR_ILLEGAL_ADDRESS`
- replacing raw shared loads/stores with `ptx::ld_shared` / `ptx::st_shared` and using a fixed-size local odd-score array did not change the failure
- the attempt was reverted back to the validated try-38 baseline

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 1 --warmup 0 --topk 128
```

Observed result for the live try:

- runtime failed with `CUDA_ERROR_ILLEGAL_ADDRESS`

Interpretation:

- this is the strongest evidence so far that the remaining problem is not just slot math or the old shared-pair layout
- even a helper-backed paired-lane ownership rewrite still violates some live-kernel invariant in the current TMEM/page-team consumer contract
- the failure surviving both normal shared accesses and explicit `ptx::ld_shared` / `ptx::st_shared` strongly suggests the root issue is structural synchronization / ownership, not the obvious scratch mechanics

Disposition:

- the attempt was reverted
- the active kernel remains the validated try-38 baseline

Fresh re-validation after revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.055 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.330 ms`

Immediate implication:

- the next redesign likely needs a different ownership boundary than "odd warp consumes paired even spill after the existing page barrier"
- helper-side evidence is still useful, but it is no longer enough on its own to justify a live TMEM-consumer rewrite unless the synchronization contract changes more substantially

## Compiler/SASS Milestone After Try 58

After the paired-lane failure, the next step was to inspect compiled survivor code against pure paged QK instead of guessing from source alone.

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
DG_JIT_CACHE_DIR=/tmp/dg_sass \
DG_JIT_DUMP_SASS=1 \
DG_JIT_PTXAS_VERBOSE=1 \
CUDA_VISIBLE_DEVICES=2 \
/home/yiliu7/workspace/vllm/.venv/bin/python \
scripts/bench_paged_mqa_page_survivor.py --iters 1 --warmup 0 --topk 128
```

Key PTXAS findings on the important `tokens_per_request=8192` instantiation:

- pure paged QK
  - `Used 168 registers, used 9 barriers`
  - `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`
- fused survivor baseline
  - `Used 168 registers, used 16 barriers`
  - `80 bytes stack frame, 4 bytes spill stores, 28 bytes spill loads`

Key SASS-level differences for the same `8192` instantiation:

- pure paged QK counts
  - `STS: 2`
  - `LDS: 37`
  - `BAR.SYNC: 2`
  - `ISETP: 65`
  - `SEL: 19`
  - no `LDL` / `STL`
- fused survivor baseline counts
  - `STS: 34`
  - `LDS: 39`
  - `BAR.SYNC: 4`
  - `ISETP: 296`
  - `SEL: 276`
  - `LDL: 8`
  - `STL: 5`

Interpretation:

- the remaining survivor overhead is not primarily more shuffle traffic; both kernels still show only `9` `SHFL` instructions
- the fused path pays far more shared-store traffic, predicate/select control flow, and named-barrier activity
- the survivor kernel also uniquely carries local-memory traffic on the long-context instantiation

This made the row-metadata caches a concrete next target.

#### Try 59: remove both cached row metadata arrays to eliminate local memory

What changed:

- stop caching `row_indices[BLOCK_Q]`
- stop caching `row_context_lens[BLOCK_Q]`
- recompute row id and row context length directly from the scheduler at use sites

Why this looked plausible:

- the PTXAS/SASS comparison showed the survivor kernel alone carrying stack frame / local-memory traffic
- these two row-metadata arrays were the clearest survivor-only local state that pure paged QK does not keep

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

DG_JIT_CACHE_DIR=/tmp/dg_sass_try59 \
DG_JIT_DUMP_SASS=1 \
DG_JIT_PTXAS_VERBOSE=1 \
CUDA_VISIBLE_DEVICES=2 \
/home/yiliu7/workspace/vllm/.venv/bin/python \
scripts/bench_paged_mqa_page_survivor.py --iters 1 --warmup 0 --topk 128
```

Observed result:

- correctness held
- PTXAS for the `8192` survivor kernel dropped to:
  - `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`
- benchmark regressed:
  - `synthetic_1x8192_8k`: `survivor_kernel=1.811 ms`

Interpretation:

- eliminating local memory alone is not enough
- the saved scheduler-side integer work from the caches is worth more than the removed stack/local-memory traffic
- a "no local memory at any cost" direction is not a viable optimization target by itself

Disposition:

- reverted

#### Try 60: keep only cached row context lengths

The next follow-up tried the more selective version of try 59.

What changed:

- keep `row_context_lens[BLOCK_Q]`
- recompute `row_indices` only at final store time

Why this was the right refinement:

- row-context validity checks run on the hot inner path for every row of every split
- row-index lookup is only needed at final survivor store time
- if one cache is worth keeping, row context length is the more likely winner

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

DG_JIT_CACHE_DIR=/tmp/dg_sass_try60 \
DG_JIT_DUMP_SASS=1 \
DG_JIT_PTXAS_VERBOSE=1 \
CUDA_VISIBLE_DEVICES=2 \
/home/yiliu7/workspace/vllm/.venv/bin/python \
scripts/bench_paged_mqa_page_survivor.py --iters 1 --warmup 0 --topk 128
```

Observed result:

- correctness held
- PTXAS for the `8192` survivor kernel dropped to:
  - `8 bytes stack frame, 4 bytes spill stores, 24 bytes spill loads`
- benchmark still regressed relative to baseline:
  - `synthetic_1x8192_8k`: `survivor_kernel=1.437 ms`

Interpretation:

- keeping only row-context caching recovers part of the try-59 loss, but not enough
- the full try-38 row-metadata caching is still better than either partially or fully recomputing scheduler metadata
- local-memory traffic is therefore a real symptom, but not the highest-value optimization target among the currently exposed survivor-only costs

Disposition:

- reverted

Fresh re-validation after both reverts:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.055 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.261 ms`

Immediate implication:

- the next survivor redesign should keep the useful row-metadata caches unless a broader dataflow rewrite removes the need for them entirely
- the next real target is still the survivor-specific shared-store / control / barrier path, not scheduler-metadata recomputation

#### Try 61: double-buffer warp partial scratch to remove the second page-team barrier

The next experiment targeted the most obvious survivor-only synchronization cost left in SASS: the extra page-team barrier after the odd-warp merge/store.

What changed:

- keep the validated try-38 ownership and reduction logic
- keep the first `64`-thread page barrier that makes even-warp partials visible to the odd warp
- double-buffer the compact warp-partial scratch with `2` merge stages
- write split `n` into `scratch[n & 1]`
- read the same phase back for the odd-warp merge
- remove the second `64`-thread page barrier, relying on the next split writing the alternate scratch phase

Why this looked plausible:

- the second barrier exists only to stop the next split from overwriting the same scratch slots too early
- with two scratch phases, split `n + 1` writes a different phase than split `n`
- this keeps the existing live ownership contract while directly attacking the survivor-only barrier overhead

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result:

- runtime failed with `CUDA_ERROR_ILLEGAL_ADDRESS`
- the failure reproduced in both focused pytest and the standalone benchmark

Interpretation:

- simply alternating scratch phases is not enough to make the second page-team barrier removable
- some additional live ordering constraint still exists between adjacent survivor splits, even when they do not reuse the same compact scratch addresses immediately
- this reinforces the earlier diagnosis that the barrier/synchronization contract is tighter than the obvious scratch-lifetime story suggests

Disposition:

- reverted

Fresh re-validation after revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.061 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.261 ms`

Immediate implication:

- the second page-team barrier is currently another hard live-kernel invariant, not just a scratch slot lifetime guard
- the next structural win still has to change ownership/consumer ordering more deeply than "same logic, more scratch phases, fewer barriers"

#### Try 62: spill only the even warp partials that the odd warp actually reloads

The next micro-optimization targeted an obvious redundancy in the validated try-38 path.

What changed:

- keep the existing try-38 reducer, barriers, and merge contract unchanged
- keep odd-warp row-owner partials live in registers exactly as before
- stop writing odd-warp top-2 pairs to shared scratch
- spill only even-warp lane-0 partials, because the final page merge reloads only the even side from shared memory

Why this looked plausible:

- the odd-warp partials are already preserved in registers as `odd_best_*` / `odd_index_*`
- the odd-warp shared stores are not consumed by the active merge path
- this should reduce survivor-only shared-store traffic without touching synchronization or ownership

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result:

- correctness held
- performance regressed:
  - `synthetic_4x8_8k`: `survivor_kernel=0.051 ms`
  - `synthetic_1x8192_8k`: `survivor_kernel=1.451 ms`

Interpretation:

- the odd-warp shared stores look redundant at the source level, but removing them makes codegen worse
- the likely explanation is changed scheduling/register pressure/control flow around the existing merge path
- this is another example where a seemingly obvious source-level cleanup is not aligned with the actual hot-kernel bottleneck

Disposition:

- reverted

Fresh re-validation after revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.061 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.261 ms`

Immediate implication:

- the remaining survivor overhead cannot be read directly from source-level redundancy alone
- reducing shared-store count in the current try-38 shape is not sufficient unless the resulting codegen also improves

#### Try 63: replace both row-metadata arrays with per-lane cached scalars plus warp shuffle

The next follow-up revisited the row-metadata stack issue from a different angle.

What changed:

- remove both `row_indices[BLOCK_Q]` and `row_context_lens[BLOCK_Q]`
- each lane `l < kNumValidTokens` caches only its own row metadata once per Q-block
- per-row context length is recovered inside the hot loop with `__shfl_sync(..., row_idx)`
- final survivor store uses the odd row-owner lane's cached row index directly

Why this looked plausible:

- it keeps the "cache once per Q-block" property that helped try-38
- unlike try 59, it avoids recomputing scheduler metadata at every hot use site
- it directly attacks the survivor-only stack / local-memory footprint without changing ownership or barriers

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

DG_JIT_CACHE_DIR=/tmp/dg_sass_try63 \
DG_JIT_DUMP_SASS=1 \
DG_JIT_PTXAS_VERBOSE=1 \
CUDA_VISIBLE_DEVICES=2 \
/home/yiliu7/workspace/vllm/.venv/bin/python \
scripts/bench_paged_mqa_page_survivor.py --iters 1 --warmup 0 --topk 128
```

Observed result:

- correctness held
- PTXAS for the `8192` survivor kernel dropped to:
  - `8 bytes stack frame, 4 bytes spill stores, 24 bytes spill loads`
- benchmark still regressed:
  - `synthetic_1x8192_8k`: `survivor_kernel=1.370 ms`

Interpretation:

- replacing the arrays with lane-local metadata plus shuffle is better than full recomputation
- but the added per-row shuffle/control cost is still worse than the validated try-38 baseline
- reducing stack/local-memory pressure alone remains insufficient when it adds warp-side control overhead

Disposition:

- reverted

#### Try 64: keep cached row context lengths, but replace row-index array with per-lane cached row id

The next refinement split the row metadata by hotness.

What changed:

- keep `row_context_lens[BLOCK_Q]` cached as an array
- remove `row_indices[BLOCK_Q]`
- each odd row-owner lane caches only its own row index once per Q-block and uses it at final store time

Why this was the right refinement:

- row context lengths are consulted in the hot inner loop for every row of every split
- row indices are only needed on the final survivor write path
- this isolates the more likely useful cache while still testing whether the row-index array was the real source of stack pressure

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

DG_JIT_CACHE_DIR=/tmp/dg_sass_try64 \
DG_JIT_DUMP_SASS=1 \
DG_JIT_PTXAS_VERBOSE=1 \
CUDA_VISIBLE_DEVICES=2 \
/home/yiliu7/workspace/vllm/.venv/bin/python \
scripts/bench_paged_mqa_page_survivor.py --iters 1 --warmup 0 --topk 128
```

Observed result:

- correctness held
- PTXAS for the `8192` survivor kernel was still:
  - `8 bytes stack frame, 4 bytes spill stores, 24 bytes spill loads`
- benchmark regressed further:
  - `synthetic_1x8192_8k`: `survivor_kernel=1.450 ms`

Interpretation:

- the row-index array is not the primary issue
- keeping only the hot-path context-length array is still worse than the validated try-38 baseline
- the full try-38 metadata caching remains the better codegen/performance point among the variants tried so far

Disposition:

- reverted

Fresh re-validation after both reverts:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.046 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.258 ms`

Immediate implication:

- metadata caching should stay exactly where the current try-38 baseline keeps it
- the next real optimization still needs to come from the survivor-specific reduction / synchronization dataflow, not from reshaping row metadata storage

#### Try 65: row-owner serial scan over even shared scores plus odd-warp shuffles

The next structural probe tried a different page-local ownership boundary without reviving the full `64`-score shared tile from try 52.

What changed:

- replace the try-38 "warp-local top2, then merge two pairs" reducer
- even warp writes one raw scalar score per token lane into compact page-local shared scratch
- odd warp keeps its raw scalar scores live in per-row registers
- after the existing first `64`-thread page barrier, each odd row-owner lane:
  - gathers the odd-warp half-page via `__shfl_sync`
  - reads the even-warp half-page from shared scratch
  - serially scans all `64` page-local token scores to form the final page top-2
- keep the existing two page-team barriers unchanged for this first attempt

Why this looked worth testing:

- it keeps the current live barrier contract intact
- it avoids the paired-lane warp-wide reduction shape that failed in try 58
- it also avoids storing the odd side to shared memory, so the exchanged state stays compact

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result:

- the kernel compiled
- runtime failed with `CUDA_ERROR_ILLEGAL_ADDRESS`
- the failure reproduced in both focused pytest and the standalone benchmark

Interpretation:

- this rules out another tempting explanation for try 58
- the problem is not just the paired-lane warp-wide reduction; even a row-owner serial scan over compact even-side shared state still violates the live contract
- the page-team consumer ordering remains the likely root issue, not simply how the final page top-2 arithmetic is arranged

Disposition:

- reverted

Fresh re-validation after revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.047 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.256 ms`

Immediate implication:

- the next structural attempt has to change the consumer-ordering contract more radically than "different page-local final scan over the same barrier skeleton"
- among the validated try-38-family baselines so far, this revert window is the best long-case result on record

#### Try 66: compress shared scratch indices to page-relative `uint16` pairs

The next micro-optimization targeted the survivor scratch footprint directly while preserving the validated try-38 algorithm.

What changed:

- keep the existing try-38 warp-local top-2 reduction, barriers, and final odd-warp merge unchanged
- keep score scratch as packed `float2`
- replace shared scratch `int2` absolute token indices with one packed `uint32` carrying two page-relative `uint16` indices
- reconstruct absolute even-warp indices at merge time from:
  - odd warp `kv_offset`
  - row-owner `lane_idx`
  - the decoded relative indices

Why this looked plausible:

- the survivor scratch currently pays `8` bytes for two even-warp indices that only need to address one `32`-token half-page
- compressing those indices should reduce shared footprint and survivor-only scratch traffic without touching synchronization or ownership

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result:

- correctness held
- performance regressed significantly:
  - `synthetic_4x8_8k`: `survivor_kernel=0.072 ms`
  - `synthetic_1x8192_8k`: `survivor_kernel=1.756 ms`

Interpretation:

- the smaller scratch encoding is not worth the added index reconstruction and packing/unpacking work
- this is another case where reducing obvious survivor scratch bytes does not correlate with better end-to-end kernel performance
- the dominant remaining cost is still not the raw scratch size by itself

Disposition:

- reverted

Fresh re-validation after revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.092 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.255 ms`

Immediate implication:

- compacting scratch indices inside the current try-38 reducer shape is not a productive path
- the current best-known long-case baseline window is now about `1.255 ms`, but the gap to pure paged QK is still overwhelmingly structural rather than representational

## SASS Analysis Helper Milestone

A new helper now exists to make future survivor-vs-QK assembly comparisons reproducible:

- `scripts/analyze_paged_mqa_sass.py`
- `scripts/map_paged_mqa_survivor_scratch.py`
- `scripts/inspect_sm100_tmem_load16x.cu` now also covers `32x` and `64x`

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
python3 scripts/analyze_paged_mqa_sass.py --bucket-size 0x400 \
  /tmp/dg_sass/cache/kernel.sm100_paged_mqa_logits.ac593866f41b548cc8286923f61f4134/kernel.sass \
  /tmp/dg_sass/cache/kernel.sm100_paged_mqa_page_survivor.53c16cff3196b12b43ac811e3189543c/kernel.sass
```

Key findings on the important `8192` instantiation:

- pure paged QK:
  - `STS: 2`
  - `LDS: 37`
  - `LDL/STL: 0/0`
  - `BAR.SYNC: 2`
  - dominant shared-address bucket: `0x1b400-0x1b7ff` with `32` references
- fused survivor baseline:
  - `STS: 34`
  - `LDS: 39`
  - `LDL/STL: 8/5`
  - `BAR.SYNC: 4`
  - new survivor-only shared-address buckets:
    - `0x1bc00-0x1bfff` with `12` references
    - `0x1c000-0x1c3ff` with `17` references
    - `0x1c400-0x1c7ff` with `8` references

Interpretation:

- the extra survivor-only shared-address regions line up with the compact warp-partial exchange, not with the main QK/TMEM consumer path
- this gives a more concrete target for future structural rewrites: remove or radically shrink the survivor-only shared bucket traffic, rather than continuing to polish metadata caches or scratch encodings inside the same reducer contract

The new scratch-layout helper makes the bucket mapping explicit for the active `num_heads=8` path:

- score scratch region: `0x1be00..0x1c1ff`
- index scratch region: `0x1c200..0x1c5ff`
- row `0..7` scores occupy `0x1be00..0x1bfff`
- row `8..15` scores occupy `0x1c000..0x1c1ff`
- row `0..7` indices occupy `0x1c200..0x1c3ff`
- row `8..15` indices occupy `0x1c400..0x1c5ff`

This exactly matches the survivor-only SASS buckets:

- `0x1bc00-0x1bfff`: lower half of the score scratch
- `0x1c000-0x1c3ff`: upper half of the score scratch plus lower half of the index scratch
- `0x1c400-0x1c7ff`: upper half of the index scratch

That is now the clearest assembly-side evidence in the project:

- the long-context survivor gap is tightly coupled to the compact warp-partial score/index exchange itself
- future structural rewrites should treat those three shared buckets as the main thing to delete, not just to compress or relayout

## TMEM Load Width Milestone

The TMEM inspection helper now covers `8x`, `16x`, `32x`, and `64x` loads.

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
/usr/local/cuda/bin/nvcc -std=c++20 \
  -I/home/yiliu7/workspace/mm-msa/python/fmha_sm100/cutlass/include \
  -I/home/yiliu7/workspace/mm-msa/python/fmha_sm100/cutlass/tools/util/include \
  scripts/inspect_sm100_tmem_load16x.cu \
  -o /tmp/inspect_sm100_tmem_load16x

/tmp/inspect_sm100_tmem_load16x
```

New findings from `32x` and `64x`:

- `32x` does not expose a larger token span within one warp
  - successive groups still walk source token while destination rows expand from `1` row to `4` rows
- `64x` likewise expands along row/head, not token
  - one group covers `8` destination rows for the same source token
- the warp-level partitions remain unchanged:
  - warp `0`: tokens `0..31`
  - warp `1`: tokens `32..63`
  - warp `2`: tokens `64..95`
  - warp `3`: tokens `96..127`

Interpretation:

- wider TMEM load variants do not provide a hidden "load both page halves into one warp" escape hatch
- they only aggregate more row/head payload for the same warp-local token partition
- this makes it even less likely that the survivor-only shared exchange can be removed by a simple TMEM load-width substitution

Immediate implication:

- do not spend more time on naive `32x` / `64x` load-width swaps as a path to page-team-local ownership
- the next successful redesign still needs a different consumer-ordering contract, not just a wider TMEM load primitive

Immediate implication:

- future kernel attempts should keep using this helper after each meaningful change
- the best next redesign candidate is still one that removes the survivor-only shared exchange contract altogether, not one that merely packs it more tightly

## Page-Serial Tile Contract Milestone

The contract helper now also models a more concrete stage-2 bridge path:

- `scripts/check_paged_mqa_survivor_contract.py` now covers a page-serial row-tile reducer contract
- this is not the final target kernel shape
- it is the narrowest live-kernel checkpoint that changes ownership meaningfully without jumping straight back into the failed full-block paired-lane rewrite

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
python3 scripts/check_paged_mqa_survivor_contract.py
```

Observed output summary:

- `num_heads=8`
  - `try38_pair_bytes=2048`
  - `stage2_score_only_bytes=8192`
  - `page_serial_row_tile=8`
  - `page_serial_even_score_bytes=4096`
  - `page_serial_barriers_per_split_page=4`
- `num_heads=16`
  - `try38_pair_bytes=1024`
  - `page_serial_row_tile=8`
  - `page_serial_even_score_bytes=4096`
  - `page_serial_barriers_per_split_page=2`
- `num_heads=32`
  - `try38_pair_bytes=512`
  - `page_serial_row_tile=4`
  - `page_serial_even_score_bytes=2048`
  - `page_serial_barriers_per_split_page=2`
- `num_heads=64`
  - `try38_pair_bytes=256`
  - `page_serial_row_tile=2`
  - `page_serial_even_score_bytes=1024`
  - `page_serial_barriers_per_split_page=2`

What this models:

- keep the existing TMEM producer and page-team warp partition unchanged
- process survivor state in row tiles instead of keeping the full `BLOCK_Q` page live at once
- even warp spills only raw low-half-page scores for the active tile
- odd warp lanes `0..row_tile-1` are the row owners for that tile
- final page top-2 is formed from:
  - raw even-half shared scores
  - raw odd-half scores that stay live until the tile finishes

Why this matters:

- it gives a live-kernel bridge path between try-38 and the failed full-block paired-lane rewrite
- it deletes shared index scratch from the modeled contract entirely
- it also makes the ownership boundary explicit: one page team owns one page tile, not one split-wide warp-partial array

What it also says clearly:

- this bridge path is not expected to be the final performance answer by itself
- on the important `num_heads=8` shape it still doubles scratch bytes versus try-38 and doubles barrier count per split-page
- so it should be treated as a correctness / ownership checkpoint first, not as the presumed end-state fast path

Concrete next implementation order:

1. implement the page-serial row-tile bridge path first
2. keep both full `64`-thread page barriers during bring-up
3. validate correctness and inspect SASS buckets
4. only if that contract is stable, replace the tile-final scan with the faster paired-lane page-team reducer

Immediate implication:

- the next live kernel attempt should not jump directly to another full-block scratchless rewrite
- the safest structural next try is a page-serial ownership bridge with explicit row-tiling, then a second step that removes the remaining tile-local score exchange

#### Try 67: first live page-serial row-tile bridge

The next live attempt implemented the row-tile bridge contract directly in the kernel.

What changed:

- keep the existing Q / KV / TMEM producer path unchanged
- keep the same `64`-thread page-team barriers
- replace try-38's packed warp-top2 scratch with page-team-local raw score exchange
- even warp spills only low-half-page raw scores into page-local shared scratch
- odd warp keeps the high-half-page raw scores live in per-lane tile registers
- odd row-owner lanes then scan the full `64` page scores to write the final top-2 survivors

The first live shape used the helper-backed row tile sizes:

- `num_heads=8`: `row_tile=8`
- `num_heads=16`: `row_tile=8`
- `num_heads=32`: `row_tile=4`
- `num_heads=64`: `row_tile=2`

Why this looked worth trying:

- it was the narrowest structural bridge between try-38 and the failed full-block paired-lane rewrite
- it removed shared index scratch entirely
- it also made page ownership explicit without immediately requiring a scratchless page-team reducer

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v
```

Observed result:

- the kernel compiled
- focused pytest failed at runtime with `CUDA_ERROR_ILLEGAL_ADDRESS`

Interpretation:

- this failure is more specific than the earlier helper-only reasoning
- the modeled row-tile contract is slot-safe, but the live kernel still cannot freely interleave page-team reducer barriers with partial TMEM-stage row consumption
- in other words, the next hard invariant is not just "shared slot math must be right"
- it is also that the current TMEM consumer contract appears to require consuming the whole live stage before inserting this kind of page-local synchronization / ownership handoff

Why this matters:

- it explains why the row-tile bridge can look coherent in the helper but still fail live
- it narrows the next redesign target further:
  - do not introduce page-team synchronization in the middle of one live TMEM-stage consume stream
  - if row tiling is revisited, it likely has to happen after a different TMEM-consumer remap, not just after a scratch-layout rewrite

Disposition:

- reverted

Fresh re-validation after revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.065 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.264 ms`

Immediate implication:

- the active kernel should stay on the validated try-38 baseline
- the next structural attempt should avoid mid-stage page-team barrier insertion entirely
- the most credible next direction is now a consumer-ordering remap that changes when page-local ownership becomes visible, not another row-tile scratch experiment

## Repro Harness Milestone

A focused single-case repro harness now exists at:

- `scripts/repro_paged_mqa_page_survivor_case.py`

Why this was added:

- the next stage-2 attempts are blocked less by benchmark coverage and more by iteration friction
- repeated inline Python blocks for Nsight or failure repro were already showing up in the handoff
- a one-command hot-case repro is the fastest way to debug the next illegal-address or correctness failure without touching the full benchmark loop

What it supports:

- select one concrete case by name
- choose one execution mode:
  - `dense`
  - `survivor`
  - `survivor_merge`
- run with configurable `--warmup` and `--iters`
- optionally include trace-backed single-request cases through the same loader path as the benchmark

Observed validation commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/repro_paged_mqa_page_survivor_case.py \
  --case synthetic_1x8192_8k \
  --mode survivor \
  --warmup 1 \
  --iters 1

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/repro_paged_mqa_page_survivor_case.py \
  --case synthetic_1x8192_8k \
  --mode dense \
  --warmup 1 \
  --iters 1
```

Observed result:

- both commands completed successfully
- the harness printed:
  - `repro case=synthetic_1x8192_8k mode=survivor warmup=1 iters=1 rows=8192 max_context_len=6720 topk=128`
  - `repro case=synthetic_1x8192_8k mode=dense warmup=1 iters=1 rows=8192 max_context_len=6720 topk=128`

Immediate implication:

- the next structural attempt no longer needs ad-hoc inline Python for one-case repro
- this should be the default entrypoint for:
  - `nsys`
  - future sanitizer-style tools if they become available on the host
  - focused failure reproduction on the hot `1x8192` synthetic case

## Prospective Scratch Mapping Milestone

The scratch-layout helper now covers both the active try-38 baseline and two prospective score-only contracts:

- `try38`
- full-stage page-score-only exchange
- page-serial row-tile score-only exchange

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
python3 scripts/map_paged_mqa_survivor_scratch.py
```

Most important new result on the hot `num_heads=8` shape:

- active try-38 compact scratch:
  - score region: `0x1be00..0x1c1ff`
  - index region: `0x1c200..0x1c5ff`
  - bucket coverage:
    - `0x1bc00-0x1bfff`: `512` bytes
    - `0x1c000-0x1c3ff`: `1024` bytes
    - `0x1c400-0x1c7ff`: `512` bytes
- full-stage page-score-only exchange:
  - score region: `0x1be00..0x1ddff`
  - bucket coverage expands to:
    - `0x1bc00-0x1bfff`: `512` bytes
    - `0x1c000-0x1c3ff`: `1024` bytes
    - `0x1c400-0x1c7ff`: `1024` bytes
    - `0x1c800-0x1cbff`: `1024` bytes
    - `0x1cc00-0x1cfff`: `1024` bytes
    - `0x1d000-0x1d3ff`: `1024` bytes
    - `0x1d400-0x1d7ff`: `1024` bytes
    - `0x1d800-0x1dbff`: `1024` bytes
    - `0x1dc00-0x1dfff`: `512` bytes
- page-serial row-tile score-only exchange:
  - score region: `0x1be00..0x1cdff`
  - bucket coverage expands to:
    - `0x1bc00-0x1bfff`: `512` bytes
    - `0x1c000-0x1c3ff`: `1024` bytes
    - `0x1c400-0x1c7ff`: `1024` bytes
    - `0x1c800-0x1cbff`: `1024` bytes
    - `0x1cc00-0x1cfff`: `512` bytes

Why this matters:

- the helper now quantifies the real shared-address expansion of the tempting score-only rewrites, not just their logical byte counts
- on the hot `num_heads=8` case, both score-only designs spread far beyond the three survivor-only buckets already seen in SASS
- the full-stage score-only path is especially large, extending across nine `0x400` buckets from `0x1bc00` through `0x1dfff`

Interpretation:

- any raw-score exchange rewrite now starts with a concrete handicap:
  - larger shared footprint
  - more shared-address buckets
  - likely more `STS/LDS` pressure even before considering barriers or owner-side scan cost
- this does not rule score-only designs out
- but it means they only make sense if they delete enough control/barrier/index-exchange overhead to pay back a much larger shared-memory surface

Immediate implication:

- future raw-score exchange attempts should be judged against this bucket expansion up front
- if a prospective redesign keeps the same barrier skeleton and merely swaps compact top2-pair scratch for raw-score scratch, it is now even less likely to win
- the highest-value next direction remains a consumer-ordering remap that reduces or avoids shared exchange entirely, not a wider raw-score scratch rewrite

## TMEM Warp-Slice Delta Milestone

The TMEM inspection helper now also prints the expected sibling-warp TMEM slice delta taken directly from the CUTLASS TMEM partitioner logic.

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
/usr/local/cuda/bin/nvcc -std=c++20 \
  -I/home/yiliu7/workspace/mm-msa/python/fmha_sm100/cutlass/include \
  -I/home/yiliu7/workspace/mm-msa/python/fmha_sm100/cutlass/tools/util/include \
  scripts/inspect_sm100_tmem_load16x.cu \
  -o /tmp/inspect_sm100_tmem_load16x

/tmp/inspect_sm100_tmem_load16x | rg \
  "expected sibling-warp TMEM slice delta|page-team summary|same-lane token pairs|warp 0:|warp 1:"
```

Observed result:

- for every inspected load width (`8x`, `16x`, `32x`, `64x`)
  - warp `0` still begins at tokens `0..31`
  - warp `1` still begins at tokens `32..63`
  - the helper reports:
    - `expected sibling-warp TMEM slice delta=2097152`

Why this matters:

- this is the first helper result that turns the sibling-warp page split into an explicit TMEM-address fact rather than only a logical token-partition fact
- the adjacent half-page is not just "owned by the sibling warp"
- it also sits at a fixed TMEM slice delta derived from:
  - `Int<32>{} * TMEM::DP<float>{}`
  - the same warp-partitioner logic used by CUTE for TMEM slicing

Interpretation:

- the failed `16x` substitution path is still ruled out
- but there is now a more concrete consumer-ordering remap to test:
  - keep `8x` loads
  - let one warp issue its normal TMEM load for the low half-page
  - then issue a second TMEM load from `tmem_row_addr + 2097152` for the sibling half-page
- if that live kernel path is legal and exact, it could remove the cross-warp survivor exchange without introducing the large shared scratch surfaces that the score-only designs need

Important caveat:

- this is still helper evidence, not a validated kernel rewrite
- it only proves that the sibling half-page has a fixed slice delta in the TMEM partitioning model
- it does not yet prove that reissuing the load from one warp against that second slice is legal or profitable in the live kernel

Immediate implication:

- the next structural attempt should prioritize a dual-`8x` same-row consumer probe before revisiting any wider raw-score scratch design
- this is now the most concrete live-kernel remap candidate that still aligns with the "avoid shared exchange expansion" evidence

#### Try 68: dual-`8x` same-row consumer probe using the sibling-warp TMEM slice delta

The next live attempt tried the most direct kernel realization of the new TMEM slice-delta evidence.

What changed:

- specialize only the active `kNumHeads == 8` survivor path
- keep the existing TMEM producer and page-team geometry unchanged
- keep the same row-wise `8x` TMEM load width
- let the even warp in each page team issue:
  - the normal low-half-page `8x` load at `tmem_row_addr`
  - a second `8x` load at `tmem_row_addr + 2097152`
- treat those two loads as the exact low/high `32`-token halves of one `64`-token page
- remove the cross-warp survivor exchange on that path
- have even-warp lane `0` serially scan the `32` per-lane top2 pairs from shuffles and write the final page top-2 directly

Why this looked like the right next probe:

- unlike the failed `16x` substitution path, it does not guess a different TMEM value layout
- it uses the same proven `8x` token-local load primitive on both half-pages
- it also avoids the large shared score surfaces that the score-only designs would introduce

What happened:

- the kernel compiled
- the focused pytest did not complete and had to be killed after sitting in the selected test with no compiler subprocesses active

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v
```

Observed result:

- test collection completed
- the run reached `tests/test_attention.py::test_paged_mqa_page_survivor`
- it then stopped making progress and had to be terminated manually

Interpretation:

- the dual-`8x` sibling-slice idea is still not a drop-in live-kernel remap
- the failure mode is different from the earlier illegal-address probes
- this attempt looks more like a deadlock or stalled TMEM-consumer contract than a simple bad shared address
- that strongly suggests one missing invariant is not just "which TMEM slice to read"
- it is also "which warp is allowed to read which slice under the existing live consumer synchronization contract"

Disposition:

- reverted

Fresh re-validation after revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 --warmup 3 --topk 128
```

Observed result after revert:

- `1 passed, 5 deselected`
- `synthetic_4x8_8k`: `survivor_kernel=0.048 ms`
- `synthetic_1x8192_8k`: `survivor_kernel=1.261 ms`

Immediate implication:

- the next live remap should not assume that a warp can freely reissue TMEM loads against its sibling slice under the current stage contract
- the highest-value next probe is probably a helper-backed consumer-ordering experiment that exposes the legal slice/warp ownership boundary more explicitly before another full kernel rewrite

## TMEM Owner Invariant Milestone

The next blocker is now source-backed instead of only symptom-backed.

While inspecting the CUTE SM100 TMEM load path, the critical ownership assertion showed up in `copy_traits_sm100.hpp`:

- `((threadIdx.x / 32) % 4) == (((tmem_addr >> 16) / 32) % 4)`

This is the live per-warp TMEM-owner invariant enforced by the CUTE TMEM load path.

The contract helper now models that invariant directly.

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
python3 scripts/check_paged_mqa_survivor_contract.py
```

Observed output summary:

- all support cases now report:
  - `tmem_sibling_slice_delta=2097152`
  - `tmem_owner_increment=1`

What this means:

- the sibling-warp half-page slice delta discovered by the TMEM helper is real
- but adding that delta also increments the required TMEM warp owner by `1`
- so for the active page team:
  - even warp owner `0` reissuing the sibling slice is asking to read owner `1`'s slice
  - even warp owner `2` reissuing the sibling slice is asking to read owner `3`'s slice

Why this matters:

- it explains the try-68 stall much more concretely than "some consumer-ordering issue"
- the dual-`8x` same-row probe was not just risky
- it directly violated the CUTE TMEM load ownership model
- that makes the hang/deadlock-style failure unsurprising

This is stronger than the earlier helper milestones because it joins three facts together:

1. sibling page halves sit at a fixed TMEM slice delta
2. warp partitioning still assigns those halves to adjacent warps
3. the CUTE TMEM load path asserts that warp ownership must match the slice owner

Immediate implication:

- do not spend another live-kernel try on "same warp reissues sibling slice" under the current TMEM load path
- the next viable redesign must either:
  - change which warp legally owns that slice before the load happens, or
  - avoid needing one warp to issue both half-page loads at all
- this also strengthens the case that the remaining win has to come from a deeper consumer-ordering remap, not from local address arithmetic on top of the current load primitive

## TMEM Alloc-Mode Invariance Milestone

The next obvious question was whether the current kernel could get a legal producer-side ownership remap just by switching the 1SM accumulator TMEM allocation mode.

The answer appears to be no for the current kernel shape.

Source-backed reason:

- the active survivor kernel hardcodes `UMMA_M = 128`
- in `cute::UMMA::tmem_frg<ValueType, StorageType, 1, TmemAlloc>::make()`, the `M_MMA == 128` path explicitly states:
  - all datapaths are occupied
  - `TmemAllocMode` does not change the allocation

Both helpers now expose that constraint directly.

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
python3 scripts/check_paged_mqa_survivor_contract.py

/usr/local/cuda/bin/nvcc -std=c++20 \
  -I/home/yiliu7/workspace/mm-msa/python/fmha_sm100/cutlass/include \
  -I/home/yiliu7/workspace/mm-msa/python/fmha_sm100/cutlass/tools/util/include \
  scripts/inspect_sm100_tmem_load16x.cu \
  -o /tmp/inspect_sm100_tmem_load16x

/tmp/inspect_sm100_tmem_load16x | rg \
  "alloc-mode comparison|same_layout_type|interleaved layout|non_interleaved layout"
```

Observed result summary:

- `check_paged_mqa_survivor_contract.py` now reports:
  - `current_umma_m=128`
  - `current_1sm_alloc_mode_changes_layout=0`
- `inspect_sm100_tmem_load16x.cu` now reports:
  - `alloc-mode comparison 1sm M=128 N=128: same_layout_type=yes`
  - identical printed layouts for `interleaved` and `non_interleaved`

What this means:

- the current survivor kernel does not have a hidden "flip one TMEM alloc-mode switch and let one warp own the whole page" option
- within the present `1SM`, `UMMA_M=128` accumulator contract, interleaved vs non-interleaved allocation is not a real redesign knob

Why this matters:

- it rules out the narrowest version of the producer-side ownership-remap idea before another kernel rewrite
- combined with the sibling-slice owner invariant, it means the current kernel is boxed in on both sides:
  - consumer-side same-warp sibling reload is illegal
  - producer-side 1SM alloc-mode retile is unavailable at `UMMA_M=128`

Immediate implication:

- do not spend a live-kernel try on a pure `TmemAllocMode` switch for the current paged-MQA survivor kernel
- if the next redesign still wants legal single-owner full-page visibility, it must change a deeper producer contract:
  - different MMA tile shape
  - different MMA family / ownership layout
  - or a design that no longer depends on one warp legally owning both half-pages
- this raises the bar for the next stage-2 attempt: another local TMEM addressing tweak is no longer a credible path

## 1SM M64 Tiler Milestone

The next question was whether staying inside the `1SM` family but moving to the `M_MMA == 64` producer shape could create a different warp-owner view.

The answer from the helper is: not in the way that matters for page ownership.

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
/usr/local/cuda/bin/nvcc -std=c++20 \
  -I/home/yiliu7/workspace/mm-msa/python/fmha_sm100/cutlass/include \
  -I/home/yiliu7/workspace/mm-msa/python/fmha_sm100/cutlass/tools/util/include \
  scripts/inspect_sm100_tmem_load16x.cu \
  -o /tmp/inspect_sm100_tmem_load16x

/tmp/inspect_sm100_tmem_load16x | rg \
  "alloc-mode comparison|same_layout_type|same_warp_tiler_type|interleaved layout|non_interleaved layout|interleaved warp tiler|non_interleaved warp tiler"
```

Observed result summary:

- for the current `1SM M=128 N=128` accumulator fragment:
  - `same_layout_type=yes`
  - `same_warp_tiler_type=yes`
  - both warp tilers print `_4:_1`
- for a staged `1SM M=64 N=128 outer=4` fragment:
  - `same_layout_type=no`
  - `same_warp_tiler_type=yes`
  - both warp tilers still print `_4:_1`

What this means:

- moving from `M=128` to `M=64` inside the `1SM` family does create a real alloc-mode layout difference once outer tiling exists
- but the warp-partitioner type does not change
- in other words, `M=64` non-interleaved rearranges outer tile placement, not the basic four-warp ownership partition that the survivor reducer cares about

Why this matters:

- it rules out another tempting near-term interpretation of the `M=64` source path:
  - "maybe `1SM + M=64 + non-interleaved` makes one warp see a whole page legally"
- the helper evidence says the meaningful change is in how multiple outer tiles are laid out, not in who owns one local TMEM slice

Immediate implication:

- if `M=64` is explored later, it should be for a broader kernel geometry rewrite, not as a presumed ownership fix by itself
- the next stage-2 redesign should not assume that switching to a `1SM M=64` producer shape automatically eliminates the page-team ownership problem

## 2x1SM Cluster-Contract Milestone

The next candidate to check was whether a `2x1SM` MMA family could provide the ownership remap that the current `1SM` path cannot.

Source inspection shows that this is not a narrow substitution for the current kernel.

Observed source-backed facts:

- the active survivor kernel is explicitly a `1SM` TMEM/MMA path:
  - `cute::TMEM::Allocator1Sm().allocate(...)`
  - `ptx::SM100_MMA_F8F6F4_SS::fma(...)`
  - `tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64`
- CUTLASS `2x1SM` MMA changes the contract materially:
  - `SM100_MMA_F8F6F4_2x1SM_SS` lowers to `tcgen05.mma.cta_group::2.kind::f8f6f4`
  - `cutlass/pipeline/sm100_pipeline.hpp` switches to:
    - `umma_arrive_multicast_2x1SM(...)`
    - peer-mask based TMEM synchronization
    - special `consumer_release_2x1SM(...)`
- the contract helper now reports this explicitly as:
  - `current_mma_sm_count=1`
  - `candidate_2sm_mma_sm_count=2`
  - `candidate_2sm_requires_cluster_sync=1`

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
python3 scripts/check_paged_mqa_survivor_contract.py
```

Observed result summary:

- all support cases now report:
  - `current_mma_sm_count=1`
  - `candidate_2sm_mma_sm_count=2`
  - `candidate_2sm_requires_cluster_sync=1`

What this means:

- a `2x1SM` remap is not just "swap one MMA opcode and keep the rest of the survivor kernel intact"
- it would require a different cluster/pipeline contract, not only a different TMEM layout
- the active `try-38` survivor path does not currently carry any of that peer-CTA multicast machinery

Why this matters:

- it rules out another tempting near-term probe:
  - "keep the current single-CTA survivor kernel and just upgrade the MMA family to `2x1SM`"
- combined with the earlier TMEM findings, the remaining structural space is now clearer:
  - same-warp sibling-slice reload is illegal
  - `1SM` alloc-mode flipping does not change the active layout
  - `2x1SM` is a deeper cluster rewrite, not a local producer tweak

Immediate implication:

- do not spend the next live-kernel try on a naive `2x1SM` port of the current paged-MQA survivor kernel
- if `2x1SM` is explored at all, it should be treated as a separate kernel family with:
  - cluster-level MMA synchronization
  - peer-mask multicast handling
  - different validation/risk profile than the current single-CTA `try-38` branch
- the next practical stage-2 probe should stay inside the current `1SM` family unless there is willingness to take on a much larger producer/pipeline rewrite

## 1SM Split128 Single-Warpgroup Milestone

The next obvious fallback inside the `1SM` family was:

- keep the same `UMMA_M = 128` producer family
- drop to one math warpgroup
- use `split_kv = 128`
- hope that this would make one warp own one full `64`-token page and delete the cross-warp survivor exchange

The current code and helper evidence say that this naive interpretation is wrong.

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
python3 scripts/check_paged_mqa_survivor_contract.py

rg -n "constexpr int split_kv = 256|const int num_math_threads = 2 \\* 128|DG_HOST_ASSERT\\(split_kv == 256|SPLIT_KV == kNumMathWarpGroups \\* UMMA_M|get_logits_col\\(.*math_thread_idx\\)|static constexpr uint32_t kNumPagesPerSplit = SPLIT_KV / PAGE_KV" \
  csrc/jit_kernels/impls/sm100_mqa_logits.hpp \
  deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh \
  deep_gemm/include/deep_gemm/scheduler/sm100_paged_mqa_logits.cuh
```

Observed result summary:

- the contract helper now reports for all support cases:
  - `candidate_split128_split_kv=128`
  - `candidate_split128_num_math_threads=128`
  - `candidate_split128_num_pages_per_split=2`
  - `candidate_split128_warps_per_page=2`
  - `candidate_split128_tokens_per_lane_for_single_warp_page=2`
  - `candidate_split128_requires_new_metadata_family=1`
- the live source still hardcodes the current family as:
  - metadata runtime: `constexpr int split_kv = 256`
  - paged logits runtime: `const int num_math_threads = 2 * 128`
  - paged survivor runtime: `const int num_math_threads = 2 * 128`
  - paged survivor runtime: `DG_HOST_ASSERT(split_kv == 256)`
  - device kernels: `SPLIT_KV == kNumMathWarpGroups * UMMA_M`
  - scheduler: `get_logits_col(..., math_thread_idx) = split_base * SPLIT_KV + math_thread_idx`
  - scheduler geometry: `kNumPagesPerSplit = SPLIT_KV / PAGE_KV`

What this means:

- even if the kernel family were rewritten to one math warpgroup with `split_kv = 128`, one `64`-token page would still cover `64` consecutive thread indices
- with normal `32`-lane warps, that is still `2` warps per page, not `1`
- so a plain `split_kv = 128` / `128`-thread rewrite does **not** automatically create a one-warp-per-page exact reducer

What it would actually require:

- a new metadata/runtime family, because the current paged metadata and paged survivor launchers are hardwired to `split_kv = 256`
- and, even after that, a different consumer contract where one warp processes `2` page tokens per lane if it wants to own a full `64`-token page by itself

Why this matters:

- it rules out another tempting "smaller 1SM" near-term probe before spending a live kernel try on it
- it also clarifies the minimum complexity of any exact `1SM` path that still targets page-local ownership:
  - changing split geometry alone is not enough
  - a real redesign must also change the token-per-lane consume pattern or the producer ownership layout

Immediate implication:

- do not spend the next live-kernel try on a naive `split_kv = 128` / one-math-warpgroup port of the current survivor kernel
- if a `1SM split128` family is explored later, it should be treated as a separate kernel/scheduler family with a new consumer mapping, not as a cheap parameter flip
- the remaining credible paths are now even narrower:
  - a deeper producer/ownership retile
  - or a new serial-per-lane page consumer contract built deliberately for `64`-token pages

## 2x1SM Fragment Partition Milestone

After the earlier source-level `2x1SM` contract check, the next useful question was more concrete:

- if a `2x1SM` accumulator fragment is materialized directly, does the local warp partition actually expose a `64`-token page to one warp?

The updated TMEM inspection helper now answers that directly.

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
/usr/local/cuda/bin/nvcc -std=c++20 \
  -Ithird-party/cutlass/include \
  scripts/inspect_sm100_tmem_load16x.cu \
  -o /tmp/inspect_sm100_tmem_load16x

/tmp/inspect_sm100_tmem_load16x | rg \
  "fragment summary|warp token summary|warp [0-3] tokens|alloc-mode comparison 1sm M=128|alloc-mode comparison 1sm M=64"
```

Observed result summary:

- `1sm M=128 N=128`
  - warp tiler: `_4:_1`
  - local summary:
    - `local_unique_tokens=128`
    - `local_pages_of_64=2`
    - `max_token_duplication=1`
  - warp token ownership:
    - warp `0`: `[0,31]`
    - warp `1`: `[32,63]`
    - warp `2`: `[64,95]`
    - warp `3`: `[96,127]`
- `2x1sm M=128 N=128`
  - fragment shape: `((_64,(_64,_2)),_1,_1)`
  - warp tiler: `(_2,_2):(_1,_2)`
  - local summary:
    - `local_unique_tokens=64`
    - `local_pages_of_64=1`
    - `max_token_duplication=2`
  - warp token ownership:
    - warp `0`: `[0,31]`
    - warp `1`: `[32,63]`
    - warp `2`: `[0,31]`
    - warp `3`: `[32,63]`
- `2x1sm M=256 N=128`
  - warp tiler: `_4:_1`
  - local summary:
    - `local_unique_tokens=128`
    - `local_pages_of_64=2`
    - `max_token_duplication=1`
  - warp token ownership:
    - warp `0`: `[0,31]`
    - warp `1`: `[32,63]`
    - warp `2`: `[64,95]`
    - warp `3`: `[96,127]`

What this means:

- `2x1SM M=128` does change the fragment layout
- but it does **not** create a local one-warp `64`-token page owner
- instead, it duplicates the two `32`-token half-pages across another warp pair:
  - warps `0` and `2` both see `0..31`
  - warps `1` and `3` both see `32..63`
- importantly, that same `2x1SM M=128` fragment is also the first inspected producer shape whose **local unique token extent is exactly one `PAGE_KV=64` page**
- `2x1SM M=256` falls back to the same visible `32`-token warp slices as the `1SM M=128` case

Why this matters:

- it sharpens the earlier `2x1SM` conclusion from "cluster rewrite required" to a more specific ownership fact
- even after paying the cluster/pipeline complexity cost, the obvious `2x1SM` fragment shapes still do not hand one warp a full `64`-token page
- so `2x1SM` is not an automatic path to the desired page-owned online-top2 reducer
- but it also surfaces the first nontrivial positive signal for a future cluster rewrite:
  - `2x1SM M=128` naturally aligns one local CTA's unique token coverage with one page
  - the cost is duplication across a second local warp pair plus the full cluster contract

Immediate implication:

- do not treat `2x1SM M=128` as a hidden one-warp-page shortcut
- if `2x1SM` is ever revisited, the most credible reason is now:
  - `M=128` gives one-page local unique coverage per CTA
  - duplicated half-page visibility across local warp pairs may enable a new cluster-level page-owner contract
  - but that would still be a distinct 2-SM kernel family, not a local reducer patch on top of try-38

## 2x1SM M128 Cluster-Family Bound Milestone

The next question after the `2x1SM` fragment inspection was:

- if `2x1SM M=128` gives one page of local unique token coverage per CTA, how far is that from the current paged-MQA split contract?

The answer is: still structurally far, but now in a very specific way.

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
python3 scripts/check_paged_mqa_survivor_contract.py

rg -n "Allocator2Sm|cluster_sync_with_relaxed_arrive|umma_arrive_multicast_2x1SM|consumer_release_2x1SM|SPLIT_KV == kNumMathWarpGroups \\* UMMA_M|constexpr int split_kv = 256|DG_HOST_ASSERT\\(split_kv == 256" \
  deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh \
  deep_gemm/include/deep_gemm/impls/sm100_bf16_gemm.cuh \
  third-party/cutlass/include/cutlass/pipeline/sm100_pipeline.hpp \
  third-party/cutlass/include/cute/arch/tmem_allocator_sm100.hpp \
  deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh \
  csrc/jit_kernels/impls/sm100_mqa_logits.hpp
```

Observed result summary:

- the contract helper now reports:
  - `candidate_2x1sm_m128_local_unique_kv_per_cta=64`
  - `candidate_2x1sm_m128_cluster_unique_kv_upper_bound=128`
  - `candidate_2x1sm_m128_ctas_per_split256_lower_bound=4`
  - `candidate_2x1sm_m128_clusters_per_split256_lower_bound=2`
  - `candidate_2x1sm_m128_split128_matches_cluster_upper_bound=1`
  - `candidate_2x1sm_m128_requires_cluster_launch_family=1`
- working `2x1SM` kernels in the repo use the expected distinct cluster contract:
  - `cute::TMEM::Allocator2Sm`
  - cluster sync before and after TMEM allocation
  - `cutlass::arch::umma_arrive_multicast_2x1SM(...)`
  - `consumer_release_2x1SM(...)`
- the live paged-MQA family is still hardwired to:
  - `split_kv = 256`
  - `SPLIT_KV == kNumMathWarpGroups * UMMA_M`
  - one-CTA launch / one-CTA TMEM allocation contract

What this means:

- the positive signal from `2x1SM M=128` is real:
  - one local CTA naturally covers exactly one `64`-token page of unique tokens
- but the current paged-MQA split size is still `256`
- so a `2x1SM M=128` page-aligned family would imply at least:
  - `4` CTAs of page-owned consumer work per current `split_kv=256` chunk
  - or `2` full `2x1SM` clusters per current split
- equivalently, the cleanest geometry match is no longer `split_kv=256`
- it is a new `split_kv=128` cluster family, because one `2x1SM` cluster can cover at most `128` unique KV tokens under the inspected `M=128` layout

Why this matters:

- it finally turns the `2x1SM` option into a concrete family definition instead of a vague rewrite idea
- if we ever pursue it, the likely kernel family is:
  - cluster size `2x1`
  - `2x1SM M=128`
  - page-owned CTA-local reducer for one unique `64`-token page
  - new `split_kv=128` scheduler/metadata family
- that is materially narrower and more actionable than "maybe 2x1SM helps"

Immediate implication:

- the next serious cluster rewrite should not try to preserve the current `split_kv=256` one-CTA scheduler contract
- the credible `2x1SM` branch is now:
  - build a new `split_kv=128` clustered paged-MQA family
  - let one CTA own one page locally
  - use the existing `2x1SM` cluster synchronization primitives already proven in other kernels
- if we are not willing to add a new clustered scheduler/runtime family, then `2x1SM` should be treated as out of scope for the near term

## Cluster Launch Plumbing Milestone

Before spending effort on a `2x1SM` survivor kernel family, I checked whether the current DeepGEMM JIT/runtime stack can even launch clustered kernels.

The answer is yes: the launch plumbing already supports cluster dimensions.

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rg -n "struct LaunchArgs|cluster_dim|cudaLaunchAttributeClusterDimension|cudaLaunchKernelExC" \
  csrc/jit/kernel_runtime.hpp \
  csrc/jit/handle.hpp

rg -n "Allocator2Sm|cluster_sync_with_relaxed_arrive|umma_arrive_multicast_2x1SM|consumer_release_2x1SM" \
  deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_gemm_1d1d.cuh \
  deep_gemm/include/deep_gemm/impls/sm100_bf16_gemm.cuh \
  third-party/cutlass/include/cutlass/pipeline/sm100_pipeline.hpp \
  third-party/cutlass/include/cute/arch/tmem_allocator_sm100.hpp
```

Observed source-backed facts:

- the JIT launch path already carries a cluster dimension:
  - `LaunchArgs` has `cluster_dim`
  - `construct_launch_config(...)` emits `cudaLaunchAttributeClusterDimension` when `cluster_dim > 1`
  - kernel launch uses `cudaLaunchKernelExC(...)`
- working SM100 cluster kernels in this repo already use the full `2x1SM` contract:
  - `cute::TMEM::Allocator2Sm`
  - `comm::cluster_sync_with_relaxed_arrive()`
  - `cutlass::arch::umma_arrive_multicast_2x1SM(...)`
  - `consumer_release_2x1SM(...)`

What this means:

- a future clustered paged-MQA survivor kernel is **not** blocked by missing launch infrastructure
- the remaining work is kernel-family design, scheduler/metadata design, and correctness bring-up
- in other words, the `2x1SM` branch is expensive, but it is not infrastructure-blocked

Why this matters:

- it removes a potential false blocker from the design space
- if we decide to pursue the `2x1SM M=128` page-aligned family, the implementation burden is now clearer:
  - add a new clustered paged-MQA scheduler/runtime family
  - instantiate the kernel with `cluster_dim = 2`
  - port the producer/consumer synchronization skeleton from existing working cluster kernels
  - then solve the page-owned survivor logic on top of that

Immediate implication:

- the go/no-go decision for `2x1SM` should now be based on algorithmic complexity and expected performance payoff, not on fear that the JIT/runtime cannot launch clustered kernels

## Clustered Split128 Scheduler Blueprint Milestone

After confirming that clustered launch plumbing already exists, the next question was whether the scheduler/metadata side of a `2x1SM M=128` family can be described concretely.

The answer is yes, and the resulting shape is much more specific than the earlier "maybe a clustered family" framing.

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
python3 scripts/check_paged_mqa_survivor_contract.py

sed -n '1,240p' deep_gemm/include/deep_gemm/scheduler/sm100_paged_mqa_logits.cuh
sed -n '1,110p' csrc/jit_kernels/impls/sm100_mqa_logits.hpp
sed -n '330,430p' csrc/jit_kernels/impls/sm100_mqa_logits.hpp
```

Observed result summary:

- the helper now reports:
  - `candidate_2x1sm_m128_cluster_dim=2`
  - `candidate_2x1sm_m128_blueprint_split_kv=128`
  - `candidate_2x1sm_m128_blueprint_pages_per_split=2`
  - `candidate_2x1sm_m128_blueprint_local_pages_per_cta=1`
  - `candidate_2x1sm_m128_schedule_scope_is_cluster=1`
  - `candidate_2x1sm_m128_metadata_weight_per_split_matches_current_q_token_weight=1`
- the current paged metadata kernel still emits per-SM starts:
  - `schedule_meta[sm_idx * 2] = q_token_idx`
  - `schedule_meta[sm_idx * 2 + 1] = kv_split_idx`
- the current device scheduler still consumes those starts as per-SM ownership ranges
- the current paged runtime still hardcodes:
  - `split_kv = 256`
  - one-CTA launch geometry for paged MQA

What this means:

- the clustered `2x1SM M=128` family now has a concrete scheduler blueprint:
  - metadata emits per-**cluster** starts, not per-SM starts
  - `schedule_meta` should scale with `num_clusters + 1`, where `num_clusters = num_sms / 2`
  - launch should use `cluster_dim = 2`
  - launch grid should use `grid_dim.x = 2 * num_clusters`, because CUDA cluster launch still counts CTAs, not clusters
  - each cluster owns one `split_kv = 128` work unit
  - each CTA in the cluster owns one local `PAGE_KV = 64` page
  - CTA-local page ownership can be derived directly from `block_rank_in_cluster()`

Why the metadata weighting still works:

- the current metadata uses `num_kv_splits * num_q_tokens` as the per-request work proxy
- the clustered `split128` family still does one page-owned consumer update for every active Q token in every split
- so the same q-token-based work weighting remains valid at the split level
- what changes is the scheduling scope:
  - current family: per-SM split starts
  - clustered family: per-cluster split starts

Concrete implementation sketch implied by current evidence:

1. Metadata family:
   - fork the current paged metadata kernel to emit per-cluster starts
   - use `split_kv = 128`
   - size `schedule_meta` for `num_clusters + 1`
2. Launch family:
   - keep the existing JIT path, but set `LaunchArgs(..., cluster_dim=2, ...)`
   - launch `2 * num_clusters` CTAs
3. Device scheduler family:
   - index schedule ownership by `cluster_idx = blockIdx.x / 2`
   - derive `local_page_idx = block_rank_in_cluster()`
   - keep split traversal cluster-wide, page traversal CTA-local
4. Consumer family:
   - each CTA owns exactly one unique `64`-token page
   - page-local survivor state can stay CTA-local from TMEM consume to final store

Why this matters:

- it upgrades the `2x1SM` branch from a broad idea to an implementable family boundary
- more importantly, it shows that the scheduler rewrite is not open-ended:
  - we do not need page-level metadata
  - we do not need a different work denominator
  - we do need a new clustered split family and per-cluster schedule ownership

Immediate implication:

- if the next live implementation jump targets `2x1SM`, it should start from this clustered `split128` blueprint, not from the current per-SM `split256` scheduler
- if we are unwilling to fork metadata/scheduler/runtime at that granularity, then the `2x1SM` branch should again be treated as out of near-term scope

## Page-Owned Online Top2 Target Milestone

After ruling out:

- same-warp sibling-slice reload
- `1SM` alloc-mode flips
- naive `2x1SM`
- naive `1SM split128`
- and the half-page warp-local survivor experiment

the remaining credible fast path is now much clearer:

- one logical page owner
- `2` tokens per lane for one `64`-token page
- online exact top-2 update in registers
- no survivor-specific shared scratch
- no page-team barriers whose only purpose is reducer scratch visibility

The helpers now model that target shape explicitly so the next kernel rewrite can be judged against the right end state.

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
python3 scripts/check_paged_mqa_survivor_contract.py
python3 scripts/map_paged_mqa_survivor_scratch.py
```

Observed result summary:

- `check_paged_mqa_survivor_contract.py` now reports for all support cases:
  - `ideal_page_owner_warps=1`
  - `ideal_page_owner_lanes=32`
  - `ideal_tokens_per_lane=2`
  - `ideal_reducer_smem_bytes_per_page=0`
  - `ideal_reducer_barriers_per_split_page=0`
  - `ideal_requires_producer_retile=1`
- `map_paged_mqa_survivor_scratch.py` now prints a new modeled contract:
  - `[page_owned_online_top2]`
  - `page_owned_online_top2_scratch_bytes=0`
  - `reducer_smem=none`
  - `reducer_barriers_per_split_page=0`
  - `page_owner_warps=1`
  - `tokens_per_lane=2`

What this means:

- this is the first modeled contract that actually reaches the desired survivor-side shape:
  - no compact warp-partial scratch
  - no raw-score scratch surface
  - no survivor-only reducer barrier pair
- in other words, if the goal is to approach pure paged QK, this is the only current target that removes the survivor-only shared-store / shared-load / barrier stack instead of merely reshaping it

What it also makes explicit:

- this target is **not** reachable inside the current try-38 ownership layout
- the helper marks that directly as:
  - `ideal_requires_producer_retile=1`
- that is consistent with all current source-backed constraints:
  - the live TMEM consumer still exposes `32`-token warp slices
  - the live page boundary is still a `2`-warp boundary
  - the live runtime/scheduler family is still hardwired around `split_kv = 256`

Why this matters:

- it turns the remaining redesign problem into a crisp requirement instead of an open-ended search
- the next live kernel try should only be attempted if it can be argued as a step toward this exact page-owned online-top2 target
- local rewrites that still require scratch exchange or page-team reducer barriers are now even less interesting, because the helper shows the real end-state contract has neither

Immediate implication:

- the next serious implementation attempt should be a producer/consumer retile whose explicit success condition is:
  - one page owner warp sees both `32`-token halves legally
  - each lane handles `2` page tokens
  - top-2 is maintained online in registers
  - final survivor store is direct
- if a proposed try cannot plausibly move those four conditions forward, it is probably another dead-end local optimization rather than the missing redesign

## Recommended Commands For Next Iteration

## Half-Page Warp-Local Survivor Milestone

I also completed the first concrete stage-2 epilogue-local redesign that tried to remove the in-kernel cross-warp page merge entirely.

Kernel idea:

- keep the current `1SM` QK producer path
- stop merging even/odd page halves inside the kernel
- let each math warp emit its own local top-2 survivors directly to global memory
- increase the per-chunk survivor pool from `128` slots to `256` slots
- rely on the existing `merge_chunk_survivors_exact(...)` helper for the final chunk merge

The hope was straightforward:

- remove the survivor-only shared scratch merge
- remove the two `64`-thread page-team barriers
- trade that for a larger downstream merge pool

### Compile-fix milestone

The experimental path initially failed during JIT compilation with:

- `cannot determine which instance of function template "deep_gemm::sm100_paged_mqa_half_page_survivor" is intended`

Root cause:

- the generated JIT instantiation string still passed `page_kv` as a template argument
- but the new `sm100_paged_mqa_half_page_survivor(...)` kernel template had accidentally dropped the `PAGE_KV` template parameter from its declaration
- that left the generated specialization malformed and NVCC reported it as an ambiguous kernel-template selection

Fix applied during the experiment:

- restore `PAGE_KV` in the half-page kernel template declaration so the generated instantiation matches the kernel signature again

That was enough to get the experimental kernel compiling and runnable for measurement.

### Correctness result

This path is **not** exact after the external merge.

Observed focused test outcome before unhooking the experimental API:

- the baseline page-survivor path still passed
- the half-page path failed the exact top-k assertion against dense reference

Reason:

- once each `32`-token half-page keeps only local top-2 survivors, the pruning is already lossy
- the later chunk merge can only merge what survived; it cannot reconstruct exact dense top-k if a true winner was dropped inside a half-page

So this redesign is not an "exact but rearranged" survivor implementation. It is an approximate contract.

### Benchmark milestone

Measured hot case:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python - <<'PY'
import torch
import deep_gemm
from scripts.bench_paged_mqa_page_survivor import _synthetic_case, _bench, _masked_dense_logits, _recall_and_mass

case = _synthetic_case(name='synthetic_1x8192_8k', batch_size=1, next_n=8192, avg_kv=8192, topk=128, seed=1)

baseline_logits = _masked_dense_logits(
    case.q_fp8, case.kv_fp8, case.weights, case.context_lens,
    case.block_table, case.schedule_meta, case.max_context_len, case.indices,
)
ref_scores, ref_indices = torch.topk(baseline_logits, k=case.topk, dim=-1, largest=True, sorted=True)
ref_indices = ref_indices.to(torch.int32)
ref_indices = ref_indices.masked_fill(ref_scores == float('-inf'), -1)

page_scores, page_indices = deep_gemm.fp8_paged_mqa_page_survivor(
    q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
    context_lens=case.context_lens, block_table=case.block_table,
    schedule_meta=case.schedule_meta, max_context_len=case.max_context_len,
    indices=case.indices,
)
page_merged_scores, page_merged_indices = deep_gemm.merge_chunk_survivors_exact(page_scores, page_indices, topk=case.topk)
page_recall, page_mass = _recall_and_mass(page_merged_indices, ref_indices, ref_scores)

half_scores, half_indices = deep_gemm.fp8_paged_mqa_half_page_survivor(
    q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
    context_lens=case.context_lens, block_table=case.block_table,
    schedule_meta=case.schedule_meta, max_context_len=case.max_context_len,
    indices=case.indices,
)
half_merged_scores, half_merged_indices = deep_gemm.merge_chunk_survivors_exact(half_scores, half_indices, topk=case.topk)
half_recall, half_mass = _recall_and_mass(half_merged_indices, ref_indices, ref_scores)

warmup = 3
iters = 10
print('dense_kernel_ms', _bench(lambda: deep_gemm.fp8_fp4_paged_mqa_logits(
    q=(case.q_fp8, None), kv_cache=case.kv_fp8, weights=case.weights,
    context_lens=case.context_lens, block_table=case.block_table,
    schedule_meta=case.schedule_meta, max_context_len=case.max_context_len,
    clean_logits=False, logits_dtype=torch.float32, indices=case.indices,
), iters=iters, warmup=warmup))
print('page_kernel_ms', _bench(lambda: deep_gemm.fp8_paged_mqa_page_survivor(
    q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
    context_lens=case.context_lens, block_table=case.block_table,
    schedule_meta=case.schedule_meta, max_context_len=case.max_context_len,
    indices=case.indices,
), iters=iters, warmup=warmup))
print('half_kernel_ms', _bench(lambda: deep_gemm.fp8_paged_mqa_half_page_survivor(
    q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
    context_lens=case.context_lens, block_table=case.block_table,
    schedule_meta=case.schedule_meta, max_context_len=case.max_context_len,
    indices=case.indices,
), iters=iters, warmup=warmup))
print('page_e2e_ms', _bench(lambda: deep_gemm.merge_chunk_survivors_exact(
    *deep_gemm.fp8_paged_mqa_page_survivor(
        q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
        context_lens=case.context_lens, block_table=case.block_table,
        schedule_meta=case.schedule_meta, max_context_len=case.max_context_len,
        indices=case.indices,
    ), topk=case.topk,
), iters=iters, warmup=warmup))
print('half_e2e_ms', _bench(lambda: deep_gemm.merge_chunk_survivors_exact(
    *deep_gemm.fp8_paged_mqa_half_page_survivor(
        q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
        context_lens=case.context_lens, block_table=case.block_table,
        schedule_meta=case.schedule_meta, max_context_len=case.max_context_len,
        indices=case.indices,
    ), topk=case.topk,
), iters=iters, warmup=warmup))
print('page_recall', page_recall, 'page_mass', page_mass)
print('half_recall', half_recall, 'half_mass', half_mass)
print('page_slots', page_scores.size(-1), 'half_slots', half_scores.size(-1))
PY
```

Observed result:

- `dense_kernel_ms=0.541`
- `page_kernel_ms=1.264`
- `half_kernel_ms=1.603`
- `page_e2e_ms=1.467`
- `half_e2e_ms=1.858`
- `page_recall=0.5861`, `page_mass=0.9491`
- `half_recall=0.7598`, `half_mass=0.9810`
- `page_slots=128`
- `half_slots=256`

What this means:

- the half-page experiment improved recall because it kept a larger candidate pool
- but it was still approximate, not exact
- more importantly, it was **slower** than the validated try-38 page-survivor kernel, both kernel-only and end-to-end

The hoped-for barrier/scratch savings did not beat the added cost of:

- doubling the survivor traffic to global memory
- increasing downstream merge work
- keeping the same expensive QK producer core while not reducing its dominant structural overhead enough

### Decision

This is a **no-go** stage-2 direction.

Immediate implication:

- do not spend more live-kernel tries on the "warp-local half-page survivors" design
- it does not close the gap to pure paged QK
- it also weakens exactness, so it is strictly worse than the active baseline for the current goal

Action taken after measurement:

- the experimental half-page public API/test path was unhooked again
- the validated page-survivor path remains the live baseline
- the experiment is preserved here as a documented try, not as the recommended active implementation

Practical conclusion for the next redesign:

- the next serious attempt should target a deeper producer/ownership rewrite
- not another local epilogue tweak that only rearranges survivor emission after the same `1SM` QK producer contract
- the remaining win is unlikely to come from shaving one page-local merge if the producer/consumer ownership structure stays the same

Re-run only the focused tests:

```bash
cd /home/yiliu7/workspace/DeepGEMM
/home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_page_survivor' -v
```

Re-run the benchmark:

```bash
cd /home/yiliu7/workspace/DeepGEMM
/home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 10 \
  --warmup 3 \
  --topk 128 \
  --trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt \
  --trace-limit 4
```

If compile behavior needs inspection:

```bash
DG_JIT_PRINT_COMPILER_COMMAND=1 \
/home/yiliu7/workspace/vllm/.venv/bin/python \
scripts/bench_paged_mqa_page_survivor.py --iters 1 --warmup 0 --topk 128
```

For a focused hot-case repro without the full benchmark loop:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/repro_paged_mqa_page_survivor_case.py \
  --case synthetic_1x8192_8k \
  --mode survivor \
  --warmup 3 \
  --iters 1
```

## Milestone: clustered split128 metadata scaffold landed

The first concrete code scaffold for the `2x1SM`, `split_kv=128` redesign is now in-tree.

Scope of this milestone:

- keep the validated try-38 page-survivor kernel and public survivor path unchanged
- add a **parallel experimental metadata path** for clustered scheduling
- prove the per-cluster schedule contract in real code, not only in the Python helper model

What landed:

- `deep_gemm/include/deep_gemm/scheduler/sm100_paged_mqa_logits.cuh`
  - factor the existing metadata body into a shared implementation over generic schedule units
  - add `sm100_paged_mqa_logits_clustered_metadata<...>` that emits starts per cluster instead of per SM
- `csrc/jit_kernels/impls/sm100_mqa_logits.hpp`
  - add `SM100PagedMQAClusteredMetadataRuntime`
  - add `sm100_paged_mqa_clustered_metadata(...)` host launcher
- `csrc/apis/attention.hpp`
  - add `get_paged_mqa_clustered_split128_metadata(...)`
  - contract is currently explicit: `SM100`, `page_kv=64`, `split_kv=128`, `cluster_dim=2`
- `deep_gemm/__init__.py`
  - export the new experimental metadata helper
- `tests/test_attention.py`
  - add a focused metadata test that compares the live device helper against a Python reference model
- `scripts/inspect_paged_mqa_clustered_split128_schedule.py`
  - now checks the live device metadata helper against the same model and prints whether they match

What this proves:

- we now have a real runtime/JIT path that emits `schedule_meta[num_clusters + 1][2]`
- for `num_sms=148`, the clustered metadata helper emits shape `(75, 2)`
- the per-cluster work partition matches the earlier Python blueprint exactly on the inspected cases

Validation run:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rm -rf build && DG_USE_LOCAL_VERSION=0 /home/yiliu7/workspace/vllm/.venv/bin/python setup.py build

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/inspect_paged_mqa_clustered_split128_schedule.py \
  --topk 128
```

Observed result:

- build completed successfully
- focused pytest: `2 passed, 5 deselected`
- clustered helper:
  - `synthetic_4x8_8k`: `device_metadata_match=1`, `device_shape=(75, 2)`
  - `synthetic_1x8192_8k`: `device_metadata_match=1`, `device_shape=(75, 2)`
  - work balance remained even:
    - `synthetic_4x8_8k`: `min_cluster_work=25`, `max_cluster_work=26`
    - `synthetic_1x8192_8k`: `min_cluster_work=5867`, `max_cluster_work=5868`

Why this matters:

- the schedule contract is no longer hypothetical
- the next kernel can consume cluster-scoped metadata directly instead of re-deriving it in helpers
- this is the minimal safe branch point for a future clustered compute kernel without destabilizing the live survivor baseline

What this does **not** mean yet:

- no clustered survivor compute kernel exists yet
- no performance claim changed yet
- the active survivor hot path is still the validated try-38 family at about `1.26 ms` on `synthetic_1x8192_8k`

Immediate next implementation step:

- add an experimental clustered paged-MQA compute entry that launches with `cluster_dim=2`
- bind cluster rank to local page ownership (`rank0 -> page0`, `rank1 -> page1`)
- bring up exact page-local outputs first, then replace survivor scratch/barriers with the intended epilogue-local register-owned top-2 path

## Milestone: clustered split128 compute scaffold is exact and faster than try-38

The next step after metadata was to bring up a real clustered compute kernel without replacing the validated live path yet.

What landed:

- `deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh`
  - generalize the page-survivor core so the scheduler index can come from a cluster-scoped schedule unit
  - add an optional cluster-rank page filter:
    - schedule unit = `blockIdx.x / 2`
    - local page owner = `block_rank_in_cluster()`
    - only the owning CTA writes the page survivor pair for `page_in_split == local_page_owner`
  - add `sm100_paged_mqa_clustered_page_survivor<...>`
- `csrc/jit_kernels/impls/sm100_mqa_logits.hpp`
  - add clustered split128 survivor runtime
  - launch with:
    - `split_kv = 128`
    - `splits_per_chunk = 32`
    - `num_math_threads = 128`
    - `cluster_dim = 2`
- `csrc/apis/attention.hpp`
  - add `fp8_paged_mqa_clustered_split128_page_survivor(...)`
- `deep_gemm/attention_survivor.py`
  - add Python wrapper with auto-metadata via `get_paged_mqa_clustered_split128_metadata(...)`
- `tests/test_attention.py`
  - add focused correctness coverage for the clustered split128 survivor path

Important design note:

- this is **not** the final `2x1SM` producer/consumer rewrite yet
- each CTA still uses the existing `1SM` TMEM allocation and consumer structure
- but the work unit is now cluster-scoped and page ownership moves to CTA rank inside the cluster

That means this milestone is a real structural move toward stage 2, not just another local reducer tweak.

Validation run:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rm -rf build && DG_USE_LOCAL_VERSION=0 /home/yiliu7/workspace/vllm/.venv/bin/python setup.py build

CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v
```

Observed result:

- focused pytest: `3 passed, 5 deselected`
- clustered split128 path matches the exact page-survivor reference tensor
- merged top-k remains approximate in the same way as the existing page-survivor path

Hot benchmark snapshots from one-off repros:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python - <<'PY'
import torch
import deep_gemm
from scripts.bench_paged_mqa_page_survivor import _bench, _synthetic_case, _masked_dense_logits, _recall_and_mass

case = _synthetic_case(
    name='synthetic_1x8192_8k',
    batch_size=1,
    next_n=8192,
    avg_kv=8192,
    topk=128,
    seed=1,
)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens,
    case.kv_fp8.size(1),
    deep_gemm.get_num_sms(),
)
logits = _masked_dense_logits(
    case.q_fp8, case.kv_fp8, case.weights, case.context_lens,
    case.block_table, case.schedule_meta, case.max_context_len, case.indices,
)
ref_scores, ref_indices = torch.topk(logits, k=case.topk, dim=-1, largest=True, sorted=True)
ref_indices = ref_indices.to(torch.int32)
invalid = ref_scores == float('-inf')
ref_indices = ref_indices.masked_fill(invalid, -1)
clustered_scores, clustered_indices = deep_gemm.fp8_paged_mqa_clustered_split128_page_survivor(
    q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
    context_lens=case.context_lens, block_table=case.block_table,
    schedule_meta=clustered_schedule, max_context_len=case.max_context_len,
    indices=case.indices,
)
merged_scores, merged_indices = deep_gemm.merge_chunk_survivors_exact(clustered_scores, clustered_indices, topk=case.topk)
recall, mass = _recall_and_mass(merged_indices, ref_indices, ref_scores)
print('dense_kernel_ms', _bench(lambda: deep_gemm.fp8_fp4_paged_mqa_logits(
    q=(case.q_fp8, None), kv_cache=case.kv_fp8, weights=case.weights,
    context_lens=case.context_lens, block_table=case.block_table,
    schedule_meta=case.schedule_meta, max_context_len=case.max_context_len,
    clean_logits=False, logits_dtype=torch.float32, indices=case.indices,
), iters=3, warmup=1))
print('baseline_page_kernel_ms', _bench(lambda: deep_gemm.fp8_paged_mqa_page_survivor(
    q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
    context_lens=case.context_lens, block_table=case.block_table,
    schedule_meta=case.schedule_meta, max_context_len=case.max_context_len,
    indices=case.indices,
), iters=3, warmup=1))
print('clustered_kernel_ms', _bench(lambda: deep_gemm.fp8_paged_mqa_clustered_split128_page_survivor(
    q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
    context_lens=case.context_lens, block_table=case.block_table,
    schedule_meta=clustered_schedule, max_context_len=case.max_context_len,
    indices=case.indices,
), iters=3, warmup=1))
print('clustered_e2e_ms', _bench(lambda: deep_gemm.merge_chunk_survivors_exact(
    *deep_gemm.fp8_paged_mqa_clustered_split128_page_survivor(
        q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
        context_lens=case.context_lens, block_table=case.block_table,
        schedule_meta=clustered_schedule, max_context_len=case.max_context_len,
        indices=case.indices,
    ),
    topk=case.topk,
), iters=3, warmup=1))
print('clustered_recall', recall)
print('clustered_mass', mass)
PY
```

Observed result on `synthetic_1x8192_8k`:

- pure paged QK: `dense_kernel_ms = 0.559`
- current try-38 live page survivor: `baseline_page_kernel_ms = 1.312`
- clustered split128 experimental survivor: `clustered_kernel_ms = 1.025`
- clustered split128 end-to-end with exact merge: `clustered_e2e_ms = 1.233`
- recall unchanged: `0.5861`
- mass recall unchanged: `0.9491`

Small batched synthetic snapshot:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python - <<'PY'
import deep_gemm
from scripts.bench_paged_mqa_page_survivor import _bench, _synthetic_case

case = _synthetic_case(
    name='synthetic_4x8_8k',
    batch_size=4,
    next_n=8,
    avg_kv=8192,
    topk=128,
    seed=0,
)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens,
    case.kv_fp8.size(1),
    deep_gemm.get_num_sms(),
)
print('baseline_page_kernel_ms', _bench(lambda: deep_gemm.fp8_paged_mqa_page_survivor(
    q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
    context_lens=case.context_lens, block_table=case.block_table,
    schedule_meta=case.schedule_meta, max_context_len=case.max_context_len,
    indices=case.indices,
), iters=5, warmup=2))
print('clustered_kernel_ms', _bench(lambda: deep_gemm.fp8_paged_mqa_clustered_split128_page_survivor(
    q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
    context_lens=case.context_lens, block_table=case.block_table,
    schedule_meta=clustered_schedule, max_context_len=case.max_context_len,
    indices=case.indices,
), iters=5, warmup=2))
PY
```

Observed result on `synthetic_4x8_8k`:

- try-38 live page survivor: `0.059 ms`
- clustered split128 experimental survivor: `0.057 ms`

Interpretation:

- this is the first post-try-38 redesign that is both:
  - exact for the page-survivor tensor
  - materially faster than the live baseline on the hot long-prefill case
- the gap to pure paged QK improved from about `1.312 / 0.559 = 2.35x` to about `1.025 / 0.559 = 1.83x`
- recall and mass recall stayed unchanged because the output contract stayed identical

Why it likely helped:

- the split work unit is now `128` KV instead of `256`
- one CTA rank owns one page directly
- the final survivor write no longer needs one CTA to carry all pages in the split
- this gets the ownership model closer to the intended stage-2 end-state even though the TMEM producer is not yet the final `2x1SM` form

What is still missing:

- this is still not on par with pure paged QK
- the producer is still not a true `2x1SM` multicast/consumer contract
- survivor scratch and page barriers still exist inside each CTA

Practical next step from here:

- compare the clustered split128 experimental kernel against the live try-38 baseline in Nsight / SASS
- if the win holds across the standard benchmark set, promote this clustered path to become the new active baseline
- then continue from this branch toward removing the remaining intra-CTA survivor scratch/barrier overhead

## Milestone: clustered split128 path promoted as the default public survivor path

After the clustered split128 compute scaffold proved exact on the page-survivor tensor and faster on the hot long-prefill case, I checked it against the standard synthetic + trace benchmark set and then promoted it through the Python helper.

What changed:

- `deep_gemm/attention_survivor.py`
  - `fp8_paged_mqa_page_survivor(...)` now prefers the clustered split128 kernel on even-`num_sms` SM100 systems
  - it accepts legacy per-SM `schedule_meta`, but if the metadata shape does not match the clustered contract it silently regenerates clustered metadata from `context_lens`
  - the old per-SM `split_kv=256` path remains as the fallback only for odd-`num_sms` systems

Focused validation after the routing change:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v
```

Observed result:

- `3 passed, 5 deselected`

Benchmark after promotion:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 3 \
  --warmup 1 \
  --topk 128 \
  --trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt \
  --trace-limit 4
```

Observed result:

| Case | Dense kernel | Survivor kernel | Dense e2e | Survivor e2e | Recall@128 | Mass recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `synthetic_4x8_8k` | `0.022 ms` | `0.066 ms` | `0.111 ms` | `0.123 ms` | `0.6514` | `0.9733` |
| `synthetic_1x8192_8k` | `0.549 ms` | `1.039 ms` | `1.813 ms` | `1.254 ms` | `0.5861` | `0.9491` |
| `trace_single_req_8192x2048` | `0.546 ms` | `1.017 ms` | `0.997 ms` | `1.168 ms` | `0.2593` | `0.9456` |
| `trace_single_req_8192x4096` | `0.555 ms` | `1.039 ms` | `1.357 ms` | `1.177 ms` | `0.6260` | `0.9498` |
| `trace_single_req_8192x6144` | `0.550 ms` | `1.040 ms` | `1.645 ms` | `1.207 ms` | `0.7989` | `0.9589` |
| `trace_single_req_8192x8192` | `0.549 ms` | `1.039 ms` | `1.940 ms` | `1.213 ms` | `0.8772` | `0.9744` |

Interpretation:

- the public survivor helper now consistently runs near `~1.02-1.04 ms` on the long single-request shapes instead of the old `~1.26-1.31 ms` try-38 baseline
- that makes the fused survivor kernel about `1.9x` the pure paged-QK kernel on the main hot cases instead of about `2.3x`
- the downstream exact merge is now cheap enough that the fused survivor **end-to-end** path beats dense-e2e on the long trace-like cases, even though the kernel itself is still slower than pure paged QK

Why this matters:

- this is the first promoted baseline that materially improves the public path, not only an experimental side branch
- all further optimization work should now target the clustered split128 branch, not the older per-SM split256 branch

Remaining gap:

- kernel parity is still not achieved; we still owe about `~0.48 ms` on the hot `8192x8k` case relative to pure paged QK
- the remaining likely sources are still:
  - duplicated producer work across the two CTAs in the cluster
  - intra-CTA survivor scratch exchange
  - page-local barriers inside each CTA

### Try: skip non-owner page reduction inside the clustered CTA

The next follow-up tried to exploit the new clustered ownership more aggressively without changing the producer:

- keep the clustered `split_kv=128`, `cluster_dim=2` schedule
- shrink clustered scratch to one page-team worth of warp partials
- let only the local page-owner CTA do the per-row reduction and page barrier work for its page
- leave the producer / TMEM issue path unchanged

Motivation:

- each clustered CTA only writes one of the two pages in the split
- so the non-owner page warps looked like pure redundant reducer work
- this seemed like the cheapest way to reduce duplicated clustered work before a true `2x1SM` producer rewrite

Observed result after rebuilding and benchmarking the public path:

- `synthetic_4x8_8k`: public survivor kernel regressed to about `0.114 ms`
- `synthetic_1x8192_8k`: public survivor kernel regressed to about `1.128 ms`
- trace-like cases also regressed versus the previous clustered baseline

Interpretation:

- the non-owner reducer work looked redundant at source level, but removing it locally did not help the real kernel
- the clustered path is still dominated by the shared producer / synchronization contract enough that this local consumer-side pruning was not a win
- the scratch shrink also did not offset the regression

Action taken:

- the optimization was reverted
- the better clustered split128 baseline was kept

Current revalidated benchmark after the revert:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 3 \
  --warmup 1 \
  --topk 128 \
  --trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt \
  --trace-limit 4
```

Observed result:

| Case | Dense kernel | Survivor kernel | Dense e2e | Survivor e2e | Recall@128 | Mass recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `synthetic_4x8_8k` | `0.039 ms` | `0.089 ms` | `0.106 ms` | `0.137 ms` | `0.6514` | `0.9733` |
| `synthetic_1x8192_8k` | `0.555 ms` | `0.983 ms` | `1.819 ms` | `1.188 ms` | `0.5861` | `0.9491` |
| `trace_single_req_8192x2048` | `0.548 ms` | `0.970 ms` | `1.000 ms` | `1.116 ms` | `0.2593` | `0.9456` |
| `trace_single_req_8192x4096` | `0.548 ms` | `0.992 ms` | `1.359 ms` | `1.127 ms` | `0.6260` | `0.9498` |
| `trace_single_req_8192x6144` | `0.547 ms` | `0.983 ms` | `1.650 ms` | `1.148 ms` | `0.7989` | `0.9589` |
| `trace_single_req_8192x8192` | `0.549 ms` | `0.988 ms` | `1.956 ms` | `1.170 ms` | `0.8772` | `0.9744` |

Practical takeaway:

- the clustered split128 branch remains the right baseline
- but the next real win probably has to come from the producer / cluster contract itself, not from pruning one side of the existing reducer in-place

## Compiler/SASS Milestone On The Clustered Baseline

After promoting the clustered split128 path, the next step was to compare the current public survivor kernel against pure paged QK at the compiler and SASS level instead of guessing from source.

Observed command:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rm -rf /tmp/dg_sass_clustered && mkdir -p /tmp/dg_sass_clustered
DG_JIT_CACHE_DIR=/tmp/dg_sass_clustered \
DG_JIT_DUMP_SASS=1 \
DG_JIT_PTXAS_VERBOSE=1 \
CUDA_VISIBLE_DEVICES=2 \
/home/yiliu7/workspace/vllm/.venv/bin/python \
scripts/bench_paged_mqa_page_survivor.py --iters 1 --warmup 0 --topk 128
```

Important compiled kernels on the hot `tokens_per_request=8192` shape:

- pure paged QK:
  - `/tmp/dg_sass_clustered/cache/kernel.sm100_paged_mqa_logits.ae8edc904efa41f503d7b6172a886d84/kernel.sass`
- clustered split128 survivor:
  - `/tmp/dg_sass_clustered/cache/kernel.sm100_paged_mqa_clustered_split128_page_survivor.70501cb9238611b7981b49051fceb68a/kernel.sass`

Observed PTXAS findings:

- pure paged QK:
  - `Used 168 registers, used 9 barriers`
  - `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`
- clustered split128 survivor:
  - `Used 224 registers, used 16 barriers`
  - `64 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`

Observed SASS summary:

```bash
cd /home/yiliu7/workspace/DeepGEMM
python3 scripts/analyze_paged_mqa_sass.py --bucket-size 0x400 \
  /tmp/dg_sass_clustered/cache/kernel.sm100_paged_mqa_logits.ae8edc904efa41f503d7b6172a886d84/kernel.sass \
  /tmp/dg_sass_clustered/cache/kernel.sm100_paged_mqa_clustered_split128_page_survivor.70501cb9238611b7981b49051fceb68a/kernel.sass
```

Key counts on the hot `8192` instantiation:

- pure paged QK:
  - `STS: 2`
  - `LDS: 69`
  - `LDL/STL: 0/0`
  - `BAR.SYNC: 2`
  - `SHFL: 9`
  - `ISETP: 74`
  - `SEL: 19`
  - dominant shared bucket: `0x1b400-0x1b7ff` with `64` references
- clustered split128 survivor:
  - `STS: 34`
  - `LDS: 39`
  - `LDL/STL: 1/4`
  - `BAR.SYNC: 4`
  - `SHFL: 5`
  - `ISETP: 302`
  - `SEL: 249`
  - `FSEL: 32`
  - `FSETP: 6`
  - main survivor-only shared buckets:
    - `0x10c00-0x10fff` with `32` references
    - `0x11400-0x117ff` with `33` references
    - `0x11000-0x113ff` with `4` references

Interpretation:

- the clustered path already removed a lot of global-store work compared with the old reducer shape
  - only `2` `STG` remain in the clustered survivor kernel summary
- but the kernel is still carrying much higher:
  - barrier count
  - predicate/select control flow
  - survivor-only shared-memory traffic
  - explicit register footprint
- the remaining gap to pure paged QK therefore still looks structural, not arithmetic

The most defensible next target is now:

- not another local top-2 micro-optimization
- not another register-allocation hint tweak by itself
- but a producer/cluster rewrite that removes duplicated cluster-side synchronization and survivor-only shared exchange

### Try: lower clustered survivor warpgroup register allocation from 224 to 208

One quick follow-up tested whether the clustered kernel was simply over-allocating registers after the branch promotion.

What changed:

- reduce `kNumMathRegisters` from `224` to `208` only for the clustered page-survivor path

Why it was plausible:

- the clustered kernel still compiles at `224` registers plus a `64`-byte stack frame
- a lower explicit warpgroup register budget sometimes improves residency enough to offset extra integer/control work

Observed hot-case check:

```bash
cd /home/yiliu7/workspace/DeepGEMM
CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python - <<'PY'
import deep_gemm
from scripts.bench_paged_mqa_page_survivor import _bench, _synthetic_case
case = _synthetic_case(name='synthetic_1x8192_8k', batch_size=1, next_n=8192, avg_kv=8192, topk=128, seed=1)
print(_bench(lambda: deep_gemm.fp8_paged_mqa_page_survivor(
    q=case.q_fp8, kv_cache=case.kv_fp8, weights=case.weights,
    context_lens=case.context_lens, block_table=case.block_table,
    schedule_meta=case.schedule_meta, max_context_len=case.max_context_len,
    indices=case.indices,
), iters=3, warmup=1))
PY
```

Observed result:

- hot-case survivor kernel regressed to about `1.08 ms`

Disposition:

- reverted

Interpretation:

- the clustered baseline does not benefit from a lower explicit register-allocation hint at `208`
- the remaining slowdown is not explained by an obviously too-large math-warp register budget alone

## Try: first live 2SM clustered split128 producer scaffold

The next concrete attempt finally stopped treating the clustered split128 kernel as "two independent 1SM CTAs with cluster scheduling."

What changed in the experiment:

- add a new internal `sm100_paged_mqa_clustered_2sm_page_survivor<...>` kernel family scaffold
- thread the page-survivor core with a `kUse2SmMma` mode
- switch the experimental path to:
  - `cute::TMEM::Allocator2Sm()`
  - cluster sync around TMEM allocation / free
  - `ptx::SM100_MMA_F8F6F4_2x1SM_SS::fma(...)`
  - `cutlass::arch::umma_arrive_multicast_2x1SM(...)`
- change the clustered split128 consumer mapping for that mode so one CTA rank maps to one local `PAGE_KV=64` page and uses only the first local warp pair for page-top2 merge bookkeeping

Why this was the right next probe:

- the previous SASS/PTXAS comparison said the remaining gap is structural
- this is the first live code attempt that actually changes the producer contract instead of only changing the local reducer
- even a failed bring-up is useful here because it validates which parts of the `2x1SM` blueprint are source-trivial versus which parts still hide real runtime constraints

Observed bring-up sequence:

1. the extension still built successfully after adding the internal scaffold
2. the first direct Python bring-up of the experimental path on a small `1 x 128 x 1024` case hit:
   - `CUDA error: unspecified launch failure`
3. I then removed the accidental `kUse2SmMma` guard leak that had broken the baseline dense paged-QK JIT compile path
4. I also unhooked the experimental `2sm` API from the public Python surface so the repo does not expose a known-crashing entrypoint while the kernel family is still invalid

What this means:

- the low-level `2x1SM` scaffold is now partially in-tree as a source branch
- but the first live runtime version is **not** yet correct enough to expose
- the failure is now more concrete than the earlier paper design questions:
  - we are no longer blocked on launch plumbing or basic template instantiation
  - we are blocked on the exact live producer/consumer contract details of the `2x1SM` family

Most likely remaining gap in the failed scaffold:

- the cluster MMA / TMA / barrier contract is still incomplete, especially around:
  - distributed local-KV load semantics for the two CTA ranks
  - the exact consumer-release contract for TMEM stages
  - whether the local CTA view is being materialized with the right barrier ownership / completion semantics before the consumer reads it

Action taken:

- keep the internal scaffold work in source for the next `2x1SM` iteration
- do **not** expose it through the public helper yet
- revalidate the baseline public path before ending the turn

Revalidation after unhooking the failed public experiment:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rm -rf build && DG_USE_LOCAL_VERSION=0 /home/yiliu7/workspace/vllm/.venv/bin/python setup.py build

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 3 --warmup 1 --topk 128 \
  --trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt \
  --trace-limit 4
```

Observed revalidation result:

- focused tests: `3 passed, 5 deselected`
- benchmark:
  - `synthetic_4x8_8k`: `dense_kernel=0.036 ms`, `survivor_kernel=0.084 ms`
  - `synthetic_1x8192_8k`: `dense_kernel=0.550 ms`, `survivor_kernel=0.977 ms`, `survivor_e2e=1.181 ms`
  - `trace_single_req_8192x2048`: `0.973 ms`
  - `trace_single_req_8192x4096`: `0.984 ms`
  - `trace_single_req_8192x6144`: `0.974 ms`
  - `trace_single_req_8192x8192`: `0.977 ms`

Interpretation:

- the public clustered split128 baseline remains intact after backing the experimental `2sm` path back out of the Python surface
- the first live `2x1SM` implementation attempt was still valuable:
  - it moved the work from abstract design to a concrete failing scaffold
  - it showed that "compile + launch plumbing" is not the blocker anymore
  - the next attempt should focus narrowly on the exact cluster barrier / TMEM release contract, not on public API or scheduler theory

### Follow-up: first 2SM scaffold sanity fixes still crash

I then took one more pass on the live `2x1SM` scaffold to remove the two most obvious correctness hazards before changing the family shape again.

Fixes applied inside the experimental scaffold:

- scale-factor loads in the math consumer now use the local duplicated `64`-token page index instead of the old `0..127` `math_thread_idx`
  - this avoids out-of-bounds local `sf_kv` reads on warps `2/3`
- local barrier arrival counts were widened for the `2sm` path
  - `empty_q_barriers`
  - `empty_kv_barriers`
  - `empty_tmem_barriers`
  now account for both CTAs' participating consumer threads
- the experimental binding was re-exposed only through `_C` so the kernel can be probed directly without changing the public helper path

I also checked one more source-level clue in CUTLASS/CUTE:

- `SM100_TMA_2SM_LOAD_{1D,2D,3D}` are explicitly documented as:
  - "Executed by both CTAs"
  - with transaction bytes updating CTA0's barrier
- that made the earlier "different page coord per CTA through `num_tma_multicast=2`" path look increasingly suspicious

So I tried a more plausible clustered-KV producer variant for the experimental path:

- keep `Q` and weights on the shared clustered path
- but change the local-KV page load back to one independent page load per CTA
- each CTA now loads its own local `PAGE_KV=64` tile with `num_tma_multicast=1`
- both CTAs still participate in the later `2x1SM` MMA / TMEM path

Observed result:

- the direct `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` bring-up on a small synthetic case still fails with:
  - `CUDA error: unspecified launch failure`

What this narrows down:

- the failure is not explained only by:
  - obvious local `sf_kv` out-of-bounds indexing
  - obviously wrong consumer barrier counts
  - obviously wrong "distinct page coords through clustered 2SM TMA load" usage
- the remaining likely bug surface is now tighter:
  - exact `2x1SM` MMA descriptor / distributed-smem contract
  - exact TMEM release contract across both CTAs
  - possibly which CTA roles are actually required to consume/release each stage in this family

Revalidation after these internal-only changes:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rm -rf build && DG_USE_LOCAL_VERSION=0 /home/yiliu7/workspace/vllm/.venv/bin/python setup.py build

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v
```

Observed result:

- `3 passed, 5 deselected`

Practical implication:

- the next `2x1SM` iteration should stop touching scheduler/API scaffolding
- instead, it should isolate the producer/consumer contract itself, likely with a smaller internal probe of:
  - whether both CTAs should really run the math consumer
  - whether the non-leader CTA should load but not consume
  - or whether the local distributed-smem descriptor shape is still wrong for the paged-KV operand

### Follow-up: duplicate-page probe still crashes

I also ran one narrower isolation probe after that.

Probe idea:

- remove the page-partition question entirely for one run
- force the experimental `2sm` scaffold so both CTAs act as if they are looking at the same local page `0`
- keep the rest of the `2x1SM` producer / TMEM / MMA contract unchanged

Concretely, the temporary probe made the experimental path:

- fetch the same page coord for both CTA ranks
- compute `kv_offset` as if both CTA ranks owned page `0`
- effectively turn the page-owned split128 consumer question into a "does the minimal `2x1SM` producer/consumer contract run at all?" check

Observed result:

- the direct `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` probe still failed with:
  - `CUDA error: unspecified launch failure`

Interpretation:

- this makes it much less likely that the current crash is caused only by:
  - per-CTA page partitioning logic
  - different page coordinates on the two CTA ranks
  - the page-owned output addressing itself
- it pushes the suspicion further toward the deeper `2x1SM` contract details:
  - distributed shared-memory descriptor expectations
  - who must participate in the consumer-side TMEM wait/release sequence
  - whether the non-leader CTA should exist as a real consumer at all in this paged-MQA family

Action taken:

- revert that duplicate-page probe after measurement
- keep the more principled page-owned experimental scaffold in source as the next branch point

### Follow-up: barrier-only consumer probe still crashes

I then isolated the remaining question further by temporarily removing the page-survivor reducer from the experimental `2sm` branch entirely.

Probe idea:

- keep the clustered `2x1SM` Q / KV / weights producer path
- keep the `2x1SM` MMA issue warp
- keep the TMEM stage wait / empty-barrier release cadence
- but make the math consumers skip all TMEM loads and all top-2 logic
- after waiting on `full_tmem`, the experimental path simply arrived on `empty_tmem` and continued

This is the strongest narrow check so far for the question:

- "does the experimental cluster producer + `2x1SM` MMA + TMEM barrier contract run at all before any survivor logic is involved?"

Observed result:

- the direct `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` probe still failed with:
  - `CUDA error: unspecified launch failure`

What this means:

- the live failure is very unlikely to be caused by:
  - page-local top-2 logic
  - page-local shared scratch
  - final survivor writeback
  - TMEM-to-register consumer load/reduce code itself
- the failure is now strongly localized to the deeper cluster pipeline contract:
  - `2x1SM` producer / MMA issue sequencing
  - barrier ownership / arrival semantics across both CTAs
  - or the basic distributed shared-memory descriptor contract for this paged-MQA operand shape

Action taken:

- revert the barrier-only probe after measurement
- rebuild and re-run focused public validation

Observed revalidation after reverting the temporary probe:

- focused tests: `3 passed, 5 deselected`

Practical implication:

- the next `2x1SM` attempt should stop touching survivor logic first
- the most credible next move is a much smaller producer/contract probe, possibly one that:
  - removes page mode entirely
  - proves a minimal paged-MQA-shaped `2x1SM` QK issue path can allocate TMEM, issue MMA, and release stages without any survivor logic

### Follow-up: leader-warp `umma_arrive_2x1SM_sm0` contract probe still crashes

I took that advice literally and narrowed the live `2sm` path further inside the existing experimental kernel family.

What changed in source:

- keep the public clustered `split128` survivor path unchanged
- keep the internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` entry only for experiments
- change the experimental `2sm` consumer path into a stricter contract probe:
  - both CTAs still participate in the existing Q / KV producer barriers
  - both CTAs still keep the `2x1SM` MMA issue scaffold
  - but TMEM consumption is reduced to:
    - leader CTA only
    - warp `0` only
    - `cutlass::arch::umma_arrive_2x1SM_sm0(...)` on the empty barrier
- reduce `empty_tmem_barriers` init count in that probe mode to `1`

Why this was worth trying:

- the previous barrier-only probe still used the old `128 * cluster_dim` empty-barrier arrival shape
- working CUTLASS `2x1SM` pipeline code uses a dedicated `consumer_release_2x1SM(...)` path backed by `umma_arrive_2x1SM_sm0`
- so this was the narrowest live check yet for:
  - "is the crash just the wrong TMEM consumer-release ownership/count?"

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rm -rf build && DG_USE_LOCAL_VERSION=0 /home/yiliu7/workspace/vllm/.venv/bin/python setup.py build

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'PY'
import torch
import deep_gemm
from deep_gemm import _C
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

case = _synthetic_case(name='probe', batch_size=1, next_n=128, avg_kv=1024, topk=64, seed=0)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens, 64, deep_gemm.get_num_sms())

scores, indices = _C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(
    (case.q_fp8, None),
    case.kv_fp8,
    case.weights,
    case.context_lens,
    case.block_table,
    clustered_schedule,
    case.max_context_len,
    case.indices,
)
torch.cuda.synchronize()
print(scores.shape, indices.shape)
PY
```

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- the direct experimental `2sm` probe still fails with:
  - `CUDA error: unspecified launch failure`

What this narrows down:

- the crash is not explained only by:
  - too many CTA-side TMEM consumers
  - using the wrong empty-barrier arrival count for the probe
  - using a plain barrier arrive instead of the `SM0`-style `2x1SM` consumer release primitive
- that pushes suspicion even further down into the core `2x1SM` contract:
  - MMA issue sequencing itself
  - distributed shared-memory descriptor expectations for this paged-KV operand shape
  - or some still-missing peer-CTA participation rule before / after the MMA stage

Practical implication:

- this was still a useful try because it removed another obvious contract mismatch without destabilizing the public baseline
- the next `2sm` probe should probably get even smaller:
  - ideally a minimal clustered paged-QK issue path with no survivor outputs and possibly no page-specific addressing at all
  - or a side-by-side source transplant from one working `2x1SM` GEMM consumer skeleton before reintroducing paged-MQA details

### Follow-up: same-page clustered `2SM` KV load probe still crashes

I then tested the next obvious contract mismatch in the experimental `2sm` path: the KV producer itself.

What changed in source:

- keep the public clustered split128 survivor path unchanged
- keep the experimental leader-warp / `umma_arrive_2x1SM_sm0` TMEM consumer probe from the previous try
- change the experimental KV producer in that probe mode from:
  - one independent `PAGE_KV=64` load per CTA
to:
  - one clustered `2SM` KV load contract executed by both CTAs
  - both CTAs fetch the same page coord
  - leader CTA owns the transaction-byte arrival on `full_kv`
  - non-leader CTA arrives with `0u`

Why this was worth trying:

- the earlier independent per-CTA local-page load is structurally different from how working `2x1SM` paths move clustered operands
- the `tma::copy(..., num_tma_multicast=2)` wrapper in this repo already lowers to `SM100_TMA_2SM_LOAD_{2D,3D}`
- so this is the narrowest live check yet for:
  - "is the crash caused by the paged-KV producer not obeying the real 2SM load contract?"

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rm -rf build && DG_USE_LOCAL_VERSION=0 /home/yiliu7/workspace/vllm/.venv/bin/python setup.py build

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'PY'
import torch
import deep_gemm
from deep_gemm import _C
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

case = _synthetic_case(name='probe', batch_size=1, next_n=128, avg_kv=1024, topk=64, seed=0)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens, 64, deep_gemm.get_num_sms())

scores, indices = _C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(
    (case.q_fp8, None),
    case.kv_fp8,
    case.weights,
    case.context_lens,
    case.block_table,
    clustered_schedule,
    case.max_context_len,
    case.indices,
)
torch.cuda.synchronize()
print(scores.shape, indices.shape)
PY

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v
```

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- the direct experimental `2sm` probe still fails with:
  - `CUDA error: unspecified launch failure`

What this narrows down:

- the crash is not explained only by:
  - the previous independent per-CTA paged-KV load shape
  - using the wrong CTA as the `full_kv` transaction-byte owner
  - mismatching the clustered KV load primitive itself
- combined with the earlier consumer-release probes, the remaining likely bug surface is now even tighter:
  - `2x1SM` MMA issue sequencing
  - distributed shared-memory descriptor expectations for the paged-KV operand
  - or a still-missing peer-CTA participation rule around the MMA stage itself

Practical implication:

- the next `2sm` debug step should probably stop reusing the survivor kernel shell as the probe vehicle
- the most credible next move is now a standalone minimal clustered paged-QK issue kernel that proves:
  - `Allocator2Sm`
  - clustered producer barriers
  - one clustered operand load
  - `SM100_MMA_*_2x1SM_SS`
  - one legal TMEM release path
  all work together before any paged-MQA-specific survivor or scheduler details are layered back on top

### Follow-up: standalone minimal clustered paged-QK 2SM probe still hangs inside kernel execution

I then replaced the internal `2sm` experiment with a genuinely smaller probe instead of another mode inside the survivor-core shell.

What changed in source:

- keep the public clustered split128 survivor path unchanged
- repoint the internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` entry to a new standalone kernel:
  - `sm100_paged_mqa_clustered_2sm_contract_probe<...>`
- shrink the internal launch shape and storage materially:
  - `128` threads total
  - `num_q_stages = 1`
  - `num_kv_stages = 1`
  - `kTmemStages = 1`
  - no survivor scratch
  - no weights use
  - no page-reducer logic
- reduce active roles to the minimum plausible clustered paged-QK contract:
  - warp `0`: Q/KV producer plus leader-side MMA / TMEM release sequence
  - warp `1`: `Allocator2Sm` allocate/free
  - warp `3`: barrier init
- keep one CTA owning one local `PAGE_KV=64` page for the KV operand
- use a cluster-wide release on `empty_q` and a local release on `empty_kv`

Why this was worth trying:

- earlier probes were still embedded in the survivor-kernel role structure
- this new kernel is much closer to the actual question now:
  - "can a minimal clustered paged-QK 2SM pipeline run at all?"
- it removes nearly everything that was still survivor-specific or math-thread-specific

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rm -rf build && DG_USE_LOCAL_VERSION=0 /home/yiliu7/workspace/vllm/.venv/bin/python setup.py build

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v

timeout 25s bash -lc '
  CUDA_VISIBLE_DEVICES=2 \
  PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'"'"'PY'"'"'
import torch
import deep_gemm
from deep_gemm import _C
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

case = _synthetic_case(name="probe", batch_size=1, next_n=128, avg_kv=1024, topk=64, seed=0)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens, 64, deep_gemm.get_num_sms())
print("schedule shape", tuple(clustered_schedule.shape), flush=True)
scores, indices = _C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(
    (case.q_fp8, None),
    case.kv_fp8,
    case.weights,
    case.context_lens,
    case.block_table,
    clustered_schedule,
    case.max_context_len,
    case.indices,
)
print("returned from api", flush=True)
torch.cuda.synchronize()
print("sync ok", float(scores[0,0,0].item()), int(indices[0,0,0].item()), flush=True)
PY
'; echo EXIT:$?

timeout 25s bash -lc '
  CUDA_LAUNCH_BLOCKING=1 \
  CUDA_VISIBLE_DEVICES=2 \
  PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'"'"'PY'"'"'
import torch
import deep_gemm
from deep_gemm import _C
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

case = _synthetic_case(name="probe", batch_size=1, next_n=128, avg_kv=1024, topk=64, seed=0)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens, 64, deep_gemm.get_num_sms())
print("schedule shape", tuple(clustered_schedule.shape), flush=True)
scores, indices = _C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(
    (case.q_fp8, None),
    case.kv_fp8,
    case.weights,
    case.context_lens,
    case.block_table,
    clustered_schedule,
    case.max_context_len,
    case.indices,
)
print("returned from api", flush=True)
torch.cuda.synchronize()
print("sync ok", float(scores[0,0,0].item()), int(indices[0,0,0].item()), flush=True)
PY
'; echo EXIT:$?
```

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - then the process times out at `torch.cuda.synchronize()`
  - `EXIT:124`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - the process times out before `returned from api`
  - `EXIT:124`

What this means:

- this is meaningful progress even though it still does not complete
- we are now beyond:
  - JIT compilation failure
  - public baseline interference
  - survivor-specific reducer complexity
  - large multi-warp consumer ambiguity
- the standalone probe *launches* through the internal API path, but the kernel still hangs in execution
- `CUDA_LAUNCH_BLOCKING=1` moving the stall inside the API call strongly suggests the problem is in the kernel contract itself, not just in later synchronization from Python

What it narrows down further:

- the remaining likely issue is now very close to the core clustered execution contract:
  - Q clustered-load release semantics
  - local-page KV producer plus cluster handoff semantics
  - `2x1SM` MMA issue / full-TMEM completion sequence
  - or the exact legality of this distributed-SMEM operand layout for paged-QK

Practical implication:

- this new standalone probe is a better base for the next turn than the old survivor-shell experiment
- the next debug step should focus on instrumenting or simplifying this new probe again, not on going back to the older 2SM survivor-core mode

### Follow-up: single-q-block / single-kv-split version still hangs

I took one more pass on the standalone probe to remove pipeline-reuse and loop-carried state as a possible explanation.

What changed:

- keep the standalone `sm100_paged_mqa_clustered_2sm_contract_probe<...>` kernel
- reduce the live execution path further so it only:
  - processes the first scheduled Q block
  - processes only the first KV split
- keep the rest of the minimal clustered contract unchanged

Why this was worth trying:

- if the hang came from stage reuse, phase flipping, or multi-iteration barrier turnover, this should have made the probe complete
- it is a clean way to ask:
  - "does even the first clustered paged-QK 2SM iteration finish?"

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rm -rf build && DG_USE_LOCAL_VERSION=0 /home/yiliu7/workspace/vllm/.venv/bin/python setup.py build

timeout 25s bash -lc '
  CUDA_VISIBLE_DEVICES=2 \
  PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'"'"'PY'"'"'
import torch
import deep_gemm
from deep_gemm import _C
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

case = _synthetic_case(name="probe", batch_size=1, next_n=128, avg_kv=1024, topk=64, seed=0)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens, 64, deep_gemm.get_num_sms())
print("schedule shape", tuple(clustered_schedule.shape), flush=True)
scores, indices = _C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(
    (case.q_fp8, None),
    case.kv_fp8,
    case.weights,
    case.context_lens,
    case.block_table,
    clustered_schedule,
    case.max_context_len,
    case.indices,
)
print("returned from api", flush=True)
torch.cuda.synchronize()
print("sync ok", float(scores[0,0,0].item()), int(indices[0,0,0].item()), flush=True)
PY
'; echo EXIT:$?

timeout 25s bash -lc '
  CUDA_LAUNCH_BLOCKING=1 \
  CUDA_VISIBLE_DEVICES=2 \
  PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'"'"'PY'"'"'
import torch
import deep_gemm
from deep_gemm import _C
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

case = _synthetic_case(name="probe", batch_size=1, next_n=128, avg_kv=1024, topk=64, seed=0)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens, 64, deep_gemm.get_num_sms())
print("schedule shape", tuple(clustered_schedule.shape), flush=True)
scores, indices = _C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(
    (case.q_fp8, None),
    case.kv_fp8,
    case.weights,
    case.context_lens,
    case.block_table,
    clustered_schedule,
    case.max_context_len,
    case.indices,
)
print("returned from api", flush=True)
torch.cuda.synchronize()
print("sync ok", float(scores[0,0,0].item()), int(indices[0,0,0].item()), flush=True)
PY
'; echo EXIT:$?

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v
```

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - timeout at synchronize
  - `EXIT:124`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - timeout before `returned from api`
  - `EXIT:124`

What this means:

- the hang is not caused only by:
  - second-or-later Q-block turnover
  - second-or-later KV-split turnover
  - loop-carried phase reuse in the minimal probe
- even the very first clustered paged-QK 2SM iteration is enough to trigger the bad contract

Practical implication:

- the remaining bug surface is now even more concentrated on the first-iteration clustered contract itself
- the next useful debug step should focus on first-iteration producer / MMA / TMEM-release ordering, not on steady-state pipeline reuse

### Follow-up: skipping MMA still hangs in the standalone first-iteration probe

I then did the cleanest remaining bisection on the standalone probe: remove the MMA path entirely while leaving the same first-iteration clustered producer shell in place.

What changed:

- keep the standalone `sm100_paged_mqa_clustered_2sm_contract_probe<...>` kernel
- keep the single-Q-block / single-KV-split restriction
- compile the probe with `kProbeSkipMma = true`
- this leaves:
  - clustered Q load
  - clustered local-page KV load
  - the same barrier / cluster-sync shell
  - no `SM100_MMA_*_2x1SM_SS`
  - no TMEM full/empty wait-release path

Why this was worth trying:

- it is the sharpest remaining cut on the first-iteration probe
- if the hang remained, the problem would be upstream of MMA
- if the hang disappeared, the remaining issue would be concentrated in the MMA / TMEM-completion path

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rm -rf build && DG_USE_LOCAL_VERSION=0 /home/yiliu7/workspace/vllm/.venv/bin/python setup.py build

timeout 25s bash -lc '
  CUDA_VISIBLE_DEVICES=2 \
  PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'"'"'PY'"'"'
import torch
import deep_gemm
from deep_gemm import _C
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

case = _synthetic_case(name="probe", batch_size=1, next_n=128, avg_kv=1024, topk=64, seed=0)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens, 64, deep_gemm.get_num_sms())
print("schedule shape", tuple(clustered_schedule.shape), flush=True)
scores, indices = _C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(
    (case.q_fp8, None),
    case.kv_fp8,
    case.weights,
    case.context_lens,
    case.block_table,
    clustered_schedule,
    case.max_context_len,
    case.indices,
)
print("returned from api", flush=True)
torch.cuda.synchronize()
print("sync ok", float(scores[0,0,0].item()), int(indices[0,0,0].item()), flush=True)
PY
'; echo EXIT:$?

timeout 25s bash -lc '
  CUDA_LAUNCH_BLOCKING=1 \
  CUDA_VISIBLE_DEVICES=2 \
  PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'"'"'PY'"'"'
import torch
import deep_gemm
from deep_gemm import _C
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

case = _synthetic_case(name="probe", batch_size=1, next_n=128, avg_kv=1024, topk=64, seed=0)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens, 64, deep_gemm.get_num_sms())
print("schedule shape", tuple(clustered_schedule.shape), flush=True)
scores, indices = _C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(
    (case.q_fp8, None),
    case.kv_fp8,
    case.weights,
    case.context_lens,
    case.block_table,
    clustered_schedule,
    case.max_context_len,
    case.indices,
)
print("returned from api", flush=True)
torch.cuda.synchronize()
print("sync ok", float(scores[0,0,0].item()), int(indices[0,0,0].item()), flush=True)
PY
'; echo EXIT:$?

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v
```

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - timeout at synchronize
  - `EXIT:124`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - timeout before `returned from api`
  - `EXIT:124`

What this means:

- the hang is not caused only by:
  - the `2x1SM` MMA instruction issue itself
  - the TMEM full-barrier wait
  - the TMEM empty-barrier release path
- the fault is therefore earlier in the first-iteration clustered contract, most likely in:
  - Q producer release semantics
  - KV producer / local-page handoff semantics
  - or cluster/barrier ordering around those loads

Practical implication:

- this is a meaningful narrowing step
- the next probe should target the producer side directly, likely by removing one clustered operand at a time or simplifying the Q/KV barrier ownership further before reintroducing more of the contract

### Follow-up: skipping both Q and KV loads still hangs

I pushed the same producer-side bisection one step further and removed the clustered Q load as well.

What changed:

- keep the standalone `sm100_paged_mqa_clustered_2sm_contract_probe<...>` kernel
- keep:
  - single Q block
  - single KV split
  - no MMA
  - no TMEM completion path
- additionally compile the probe with:
  - `kProbeSkipKvLoad = true`
  - `kProbeSkipQLoad = true`
- so the live probe now exercises almost only:
  - barrier init
  - `Allocator2Sm`
  - barrier arrive/wait calls
  - cluster sync ordering
  - final kernel return / free path

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rm -rf build && DG_USE_LOCAL_VERSION=0 /home/yiliu7/workspace/vllm/.venv/bin/python setup.py build

timeout 25s bash -lc '
  CUDA_VISIBLE_DEVICES=2 \
  PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'"'"'PY'"'"'
import torch
import deep_gemm
from deep_gemm import _C
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

case = _synthetic_case(name="probe", batch_size=1, next_n=128, avg_kv=1024, topk=64, seed=0)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens, 64, deep_gemm.get_num_sms())
print("schedule shape", tuple(clustered_schedule.shape), flush=True)
scores, indices = _C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(
    (case.q_fp8, None),
    case.kv_fp8,
    case.weights,
    case.context_lens,
    case.block_table,
    clustered_schedule,
    case.max_context_len,
    case.indices,
)
print("returned from api", flush=True)
torch.cuda.synchronize()
print("sync ok", float(scores[0,0,0].item()), int(indices[0,0,0].item()), flush=True)
PY
'; echo EXIT:$?

timeout 25s bash -lc '
  CUDA_LAUNCH_BLOCKING=1 \
  CUDA_VISIBLE_DEVICES=2 \
  PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'"'"'PY'"'"'
import torch
import deep_gemm
from deep_gemm import _C
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

case = _synthetic_case(name="probe", batch_size=1, next_n=128, avg_kv=1024, topk=64, seed=0)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens, 64, deep_gemm.get_num_sms())
print("schedule shape", tuple(clustered_schedule.shape), flush=True)
scores, indices = _C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(
    (case.q_fp8, None),
    case.kv_fp8,
    case.weights,
    case.context_lens,
    case.block_table,
    clustered_schedule,
    case.max_context_len,
    case.indices,
)
print("returned from api", flush=True)
torch.cuda.synchronize()
print("sync ok", float(scores[0,0,0].item()), int(indices[0,0,0].item()), flush=True)
PY
'; echo EXIT:$?

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v
```

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - timeout at synchronize
  - `EXIT:124`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - timeout before `returned from api`
  - `EXIT:124`

What this means:

- the hang is not caused only by:
  - clustered Q TMA load
  - clustered/local KV TMA load
  - MMA issue
  - TMEM full/empty completion path
- the remaining failure surface is now extremely concentrated in the clustered shell itself:
  - cluster barrier ordering
  - barrier ownership/count semantics
  - `Allocator2Sm` / free sequencing
  - or some other minimal 2-CTA contract rule independent of the paged-QK payload

Practical implication:

- this is the strongest narrowing result so far
- the next debug step should stop pretending the payload matters and inspect the bare clustered shell directly, possibly with:
  - no scheduler at all
  - one hardcoded iteration
  - or an even smaller standalone cluster-contract microkernel outside the paged-MQA source path

### Follow-up: bare clustered shell now completes

I then validated the newest stripped-down `sm100_paged_mqa_clustered_2sm_contract_probe<...>` that only keeps:

- barrier init
- `Allocator2Sm().allocate(...)`
- cluster sync ordering
- a tiny barrier touch on CTA rank `0`
- `Allocator2Sm().free(...)`

Observed commands:

```bash
cd /home/yiliu7/workspace/DeepGEMM
rm -rf build && DG_USE_LOCAL_VERSION=0 /home/yiliu7/workspace/vllm/.venv/bin/python setup.py build

CUDA_VISIBLE_DEVICES=2 PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v

timeout 25s bash -lc '
  CUDA_VISIBLE_DEVICES=2 \
  PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'"'"'PY'"'"'
import torch
import deep_gemm
from deep_gemm import _C
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

case = _synthetic_case(name="probe", batch_size=1, next_n=128, avg_kv=1024, topk=64, seed=0)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens, 64, deep_gemm.get_num_sms())
print("schedule shape", tuple(clustered_schedule.shape), flush=True)
scores, indices = _C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(
    (case.q_fp8, None),
    case.kv_fp8,
    case.weights,
    case.context_lens,
    case.block_table,
    clustered_schedule,
    case.max_context_len,
    case.indices,
)
print("returned from api", flush=True)
torch.cuda.synchronize()
print("sync ok", float(scores[0, 0, 0].item()), int(indices[0, 0, 0].item()), flush=True)
PY
'; echo EXIT:$?

timeout 25s bash -lc '
  CUDA_LAUNCH_BLOCKING=1 \
  CUDA_VISIBLE_DEVICES=2 \
  PYTHONPATH=build/lib.linux-x86_64-cpython-312 \
  /home/yiliu7/workspace/vllm/.venv/bin/python - <<'"'"'PY'"'"'
import torch
import deep_gemm
from deep_gemm import _C
from scripts.bench_paged_mqa_page_survivor import _synthetic_case

case = _synthetic_case(name="probe", batch_size=1, next_n=128, avg_kv=1024, topk=64, seed=0)
clustered_schedule = deep_gemm.get_paged_mqa_clustered_split128_metadata(
    case.context_lens, 64, deep_gemm.get_num_sms())
print("schedule shape", tuple(clustered_schedule.shape), flush=True)
scores, indices = _C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(
    (case.q_fp8, None),
    case.kv_fp8,
    case.weights,
    case.context_lens,
    case.block_table,
    clustered_schedule,
    case.max_context_len,
    case.indices,
)
print("returned from api", flush=True)
torch.cuda.synchronize()
print("sync ok", float(scores[0, 0, 0].item()), int(indices[0, 0, 0].item()), flush=True)
PY
'; echo EXIT:$?
```

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `sync ok 0.0 0`
  - `EXIT:0`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `sync ok 0.0 0`
  - `EXIT:0`

What this means:

- the bare clustered shell itself is now healthy
- the earlier hang was successfully removed by the latest shell simplification
- `Allocator2Sm`, cluster sync ordering, and the tiny barrier touch are not sufficient by themselves to reproduce the failure anymore

Practical implication:

- the next step can stop bisecting the empty shell
- the correct debugging mode now is to reintroduce one real producer/consumer contract element at a time

### Follow-up: adding one clustered 2SM Q load immediately reintroduces launch failure

I then reintroduced the smallest real payload step on top of the now-working shell:

- initialize `full_q_barriers[0]`
- issue one clustered `tma::copy` for `Q`
- leader CTA does `arrive_and_expect_tx(2 * q_bytes)`
- sibling CTA does `arrive(0u)`
- no KV load
- no MMA
- no TMEM full/empty wait-release path

I tested two variants:

1. `Q` load plus a consumer-side `full_q.wait(0)`
2. `Q` load only, with the consumer wait removed again

Observed commands were the same rebuild / focused-pytest / direct internal probe sequence as above.

Observed result for both variants:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `torch.cuda.synchronize()` fails with:
    - `CUDA error: unspecified launch failure`
  - `EXIT:1`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - the internal API call fails with:
    - `CUDA_ERROR_LAUNCH_FAILED`
  - `EXIT:1`

What this narrows down:

- the failure no longer looks like a generic clustered-shell issue
- the failure comes back as soon as the first clustered `Q` TMA contract is reintroduced
- removing the consumer-side `full_q.wait(0)` does **not** make it go away

So the current most likely fault surface is specifically one of:

- the clustered `Q` `tma::copy(..., num_tma_multicast=2)` usage itself
- the matching `full_q` barrier ownership / byte-count semantics for that load
- or some smaller 2CTA rule around this `Q` producer contract before any KV or MMA logic exists

Practical implication:

- the next live probe should stay focused on `Q` only
- the highest-value next bisection is probably:
  - compare clustered `Q` multicast against a non-clustered `Q` load in the same shell
  - or reduce the `Q` producer even further to the exact CUTLASS-style ownership pattern used by a known-good `2x1SM` kernel

### Follow-up: the first Q-only failure was largely self-inflicted by missing `elect_one_sync`

I then revisited the `Q`-only probe against the known-good CUTLASS / existing-kernel producer pattern and noticed the most basic mismatch:

- the contract probe was issuing `tma::copy(...)` and barrier arrival from the whole producer warp
- the working kernels only let one elected lane perform those actions

So I changed the `Q` producer probe to use `cute::elect_one_sync()` around:

- the `tma::copy(...)`
- the `arrive_and_expect_tx(...)` / `arrive(0u)` bookkeeping

This immediately changed the diagnosis.

### Follow-up: leader-only local `Q` load succeeds once the producer is elected correctly

As the first recheck, I reduced the `Q` path to the narrowest legal single-CTA producer:

- only CTA rank `0` issues a local `tma::copy(..., num_tma_multicast=1)`
- only that elected lane does `arrive_and_expect_tx(q_bytes)`
- CTA rank `1` does nothing for `Q`
- still no KV, MMA, or TMEM completion path

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `sync ok 0.0 0`
  - `EXIT:0`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `sync ok 0.0 0`
  - `EXIT:0`

What this means:

- the earlier `Q`-only failure was not evidence that any `Q` TMA load inside the shell is broken
- the biggest issue in that try was simply issuing the load / barrier bookkeeping from every lane in the warp instead of one elected lane

### Follow-up: clustered `2SM` `Q` load now also runs, but only if we do not wait on `full_q`

I then restored the real clustered `Q` producer shape on top of the same elected-lane fix:

- both CTAs participate
- one elected lane per CTA issues `tma::copy(..., num_tma_multicast=2)`
- leader CTA does `arrive_and_expect_tx(2 * q_bytes)`
- sibling CTA does `arrive(0u)`
- still no KV, MMA, or TMEM completion path

Observed result with the current source:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `sync ok 0.0 0`
  - `EXIT:0`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - the internal API call fails with:
    - `CUDA_ERROR_LAUNCH_FAILED`
  - `EXIT:1`

This is materially different from the earlier failure:

- the clustered `Q` load no longer crashes immediately in the ordinary async path
- the remaining problem is now narrower and timing-sensitive
- it looks much more like an incomplete completion / wait contract than a fundamentally illegal `Q` multicast issue

### Follow-up: adding `full_q.wait(0)` deadlocks

I then tested the obvious next idea: wait for `full_q` before leaving the kernel.

Two wait variants were tried:

1. both CTAs wait on `full_q`
2. leader CTA only waits on `full_q`

Observed result for both:

- public focused validation still passes
- the direct internal probe prints `schedule shape (75, 2)`
- the process then times out
- `EXIT:124`

What this narrows down:

- the clustered `Q` producer itself is now mostly alive
- the remaining broken piece is the completion / consumer side of the `full_q` barrier contract
- a naive `full_q.wait(0)` is not legal here, even leader-only

Current best interpretation:

- the next bug surface is no longer "can clustered `Q` TMA issue at all?"
- it is:
  - what the correct consumer or completion-side handshake is for this `2SM` `Q` producer
  - whether `full_q` is only safe to observe after some additional producer-side phase / empty-barrier sequencing
  - or whether this probe needs the exact CUTLASS-style pipeline acquire/commit pattern rather than a manually isolated `full_q.wait()`

Practical implication:

- the next probe should stay on `Q` only
- but it should stop using ad-hoc `full_q.wait(0)` as the consumer model
- the highest-value next experiment is to reproduce the CUTLASS-style producer acquire / commit semantics more faithfully for a one-stage `Q` load before adding KV or MMA back

### Follow-up: `full_q` arrival-count `2` flips the failure mode

I then retried the same elected-lane clustered `Q` probe, but changed only:

- `full_q_barriers[0].init(1) -> init(2)`

Why this was worth testing:

- the clustered `Q` producer has two CTA-side arrivals:
  - leader CTA: `arrive_and_expect_tx(2 * q_bytes)`
  - sibling CTA: `arrive(0u)`
- the previous `init(1)` contract was therefore suspiciously asymmetric
- a working 2CTA CUTLASS path in this repo also initializes its clustered producer barrier with the full multi-CTA arrival count

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `torch.cuda.synchronize()` fails with:
    - `CUDA error: unspecified launch failure`
  - `EXIT:1`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `sync ok 0.0 0`
  - `EXIT:0`

What this means:

- the producer-side `full_q` arrival count does matter
- with `init(2)`, the kernel is now healthy under launch-blocking execution
- but the normal async path still fails, so the clustered `Q` contract is still incomplete at kernel teardown / completion time

This is a stronger state than the earlier `init(1)` version because it shows:

- the clustered `Q` producer is not fundamentally invalid
- the remaining issue is more likely in the missing completion-side handshake than in the raw `2SM` load itself

### Follow-up: waiting on `full_q` still deadlocks even after fixing the arrival count

I then repeated the `full_q.wait(0)` experiment on top of the new `init(2)` contract.

Tested variant:

- leader CTA only waits on `full_q`
- clustered `Q` load still uses:
  - elected producer lane
  - `num_tma_multicast = 2`
  - leader `arrive_and_expect_tx(2 * q_bytes)`
  - sibling `arrive(0u)`

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - process times out
  - `EXIT:124`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - process times out
  - `EXIT:124`

What this narrows down:

- the arrival-count fix is not enough to make a naive `full_q.wait(0)` legal
- the remaining missing piece is still the exact completion / consumer-side protocol
- in particular, this looks more like:
  - missing pipeline acquire / release sequencing
  - or wrong barrier object / phase to wait on directly
  than a simple arrival-count mismatch

Current best probe state in source:

- clustered `Q` load
- elected producer lane
- `full_q.init(2)`
- no explicit `full_q.wait(0)`

That state gives:

- async path: still fails at later synchronize
- launch-blocking path: completes

Practical implication:

- this is now the best branch point for the next turn
- the next live experiment should stop changing arrival counts and instead model CUTLASS-style producer acquire / completion semantics more literally before touching KV or MMA again

### Follow-up: polling `full_q.try_wait(0)` is a legal completion path

I then tested a narrower completion-side handshake instead of the deadlocking `full_q.wait(0)`:

- keep the clustered `Q` producer shape
- keep `full_q.init(2)`
- after the elected `Q` producer issues its clustered `tma::copy(..., 2)` and barrier arrive bookkeeping,
  let one elected lane on leader CTA poll:
  - `while (!full_q.try_wait(0)) {}`
- no KV load
- no MMA
- no TMEM completion path

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `sync ok 0.0 0`
  - `EXIT:0`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `sync ok 0.0 0`
  - `EXIT:0`

What this means:

- the clustered `Q` producer now has a live completion path that works in both async and launch-blocking execution
- the bad behavior was not "clustered `Q` can never complete"
- it was specifically that the naive blocking `full_q.wait(0)` path is the wrong completion primitive here, while elected-lane `try_wait` polling is legal

Practical implication:

- the `Q` side is no longer the blocker
- this is the first probe state where the clustered load itself and its completion handshake both work cleanly

### Follow-up: clustered paged-KV load also survives with the same elected-lane `try_wait` teardown

With the `Q` completion path now working, I reintroduced the next real producer step:

- keep the working clustered `Q` load plus elected-lane `full_q.try_wait(0)` polling
- add one clustered paged-KV producer:
  - initialize `full_kv_barriers[0]` with arrival count `2`
  - elected lane per CTA issues:
    - clustered `tensor_map_kv` `tma::copy(..., num_tma_multicast=2)`
    - clustered `tensor_map_sf_kv` `tma::copy(..., num_tma_multicast=2)`
  - leader CTA does `arrive_and_expect_tx(2 * kv_bytes)`
  - sibling CTA does `arrive(0u)`
- leader CTA then polls:
  - `while (!full_kv.try_wait(0)) {}`
- still no MMA
- still no TMEM full/empty completion path

For this probe I used the first live page coord directly from `block_table[0]` because the internal contract check is only trying to validate the clustered producer handshake, not the full scheduler path yet.

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `sync ok 0.0 0`
  - `EXIT:0`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `sync ok 0.0 0`
  - `EXIT:0`

What this means:

- the clustered producer-side contract is now proven one step further than before:
  - clustered `Q` load works
  - clustered paged-KV load works
  - elected-lane `try_wait` completion works for both
- the remaining blocker is now pushed past the raw clustered TMA producers
- the next real failure surface should be:
  - MMA issue sequencing
  - TMEM full-barrier arrival
  - TMEM empty-barrier release / teardown
  rather than the `Q` or KV TMA producer contract itself

Practical implication:

- the next live experiment should add one MMA issue on top of this now-working producer scaffold
- do not go back to re-bisecting clustered `Q` or clustered KV load semantics unless the MMA step re-breaks them in a clearly producer-specific way

### Follow-up: first live `2x1SM` MMA issue hangs again

I then added the first real MMA step on top of the now-working clustered producer scaffold:

- keep the working clustered `Q` load
- keep the working clustered paged-KV load
- keep the elected-lane `try_wait(0)` completion for both producer barriers
- allocate enough TMEM columns for one `UMMA_N = BLOCK_Q * num_heads` accumulator stage
- leader CTA issues one `SM100_MMA_F8F6F4_2x1SM_SS` sequence across `kHeadDim / 32`
- leader CTA multicasts one `full_tmem` arrival with `umma_arrive_multicast_2x1SM`
- leader CTA then tried:
  - waiting on `full_tmem.try_wait(0)`
  - followed by `umma_arrive_2x1SM_sm0(empty_tmem)`

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - process times out
  - `EXIT:124`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - process times out inside the API call
  - `EXIT:124`

What this means:

- the producer-only scaffold is not enough once the first `2x1SM` MMA step is live
- the failure surface has now moved exactly where we expected:
  - MMA issue sequencing
  - `full_tmem` completion
  - `empty_tmem` release

### Follow-up: removing the post-MMA TMEM wait/release still hangs

To separate "MMA issue" from "TMEM wait/release teardown", I removed the post-MMA consumer-side part:

- keep:
  - clustered `Q` producer
  - clustered paged-KV producer
  - elected-lane producer `try_wait(0)` for `full_q` and `full_kv`
  - leader CTA `SM100_MMA_F8F6F4_2x1SM_SS` issue
  - leader CTA `umma_arrive_multicast_2x1SM(full_tmem)`
- remove:
  - `full_tmem.try_wait(0)`
  - `umma_arrive_2x1SM_sm0(empty_tmem)`

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - process times out
  - `EXIT:124`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - process times out inside the API call
  - `EXIT:124`

What this narrows down:

- the hang is not caused only by the later `full_tmem` wait or `empty_tmem` release
- it comes back as soon as the first `2x1SM` MMA issue plus `full_tmem` multicast-arrive are present
- so the most likely remaining fault surface is now:
  - the MMA issue itself
  - or the immediate `full_tmem` commit/arrival contract that accompanies it

Current best interpretation:

- clustered `Q` producer contract: proven
- clustered paged-KV producer contract: proven
- first `2x1SM` MMA/TMEM step: still broken

Practical implication:

- the next useful bisection should stay right here:
  - try one MMA issue without the `full_tmem` multicast-arrive
  - or replace the manual MMA/TMEM sequence with the smallest CUTLASS-style accumulator-pipeline pattern
- do not spend the next iteration rechecking pure TMA producer mechanics; the evidence is already stronger there than on the MMA side

### Follow-up: `full_tmem` multicast-arrive alone still hangs

I then completed the last missing bisection on the same standalone probe:

- keep:
  - clustered `Q` producer
  - clustered paged-KV producer
  - elected-lane producer `try_wait(0)` for `full_q` and `full_kv`
  - leader CTA `empty_tmem.try_wait(0)`
  - `ptx::tcgen05_after_thread_sync()`
  - leader CTA `umma_arrive_multicast_2x1SM(full_tmem)`
- remove:
  - the manual `SM100_MMA_F8F6F4_2x1SM_SS::fma(...)` loop entirely
  - any later `full_tmem.try_wait(0)` or `empty_tmem` release

Observed result after rebuild:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - process times out during `torch.cuda.synchronize()`
  - command exits with code `124`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - process times out inside the API call
  - command exits with code `124`

What this means:

- the manual `2x1SM` MMA issue is no longer required to trigger the bad behavior
- the failure is already present once the probe reaches the first `full_tmem` multicast-arrive contract
- the highest-probability fault surface is now:
  - incorrect `full_tmem` barrier initialization / arrival count semantics for clustered `2SM`
  - wrong preconditions around `empty_tmem.try_wait(0)` and `tcgen05_after_thread_sync()`
  - or using `umma_arrive_multicast_2x1SM(full_tmem)` outside the full CUTLASS accumulator-pipeline contract

Practical implication:

- the next probe should stop extending the ad-hoc TMEM sequence
- either:
  - re-bisect `full_tmem` initialization / arrival semantics in the standalone probe
  - or switch immediately to the smallest CUTLASS-style single-stage accumulator pipeline that already carries the legal `2SM` TMEM contract
- the remaining blocker is now more specifically "first clustered TMEM-arrive contract" than "first clustered MMA issue"

### Follow-up: matching the initial TMEM phase still hangs

I then tightened the standalone probe to match the real `kNumTmemStages=1` phase discipline more closely:

- remove the ad-hoc bootstrap:
  - `empty_tmem.arrive(0u)`
  - `full_tmem.arrive(0u)`
- keep:
  - clustered `Q` producer
  - clustered paged-KV producer
  - elected-lane `full_q.try_wait(0)` and `full_kv.try_wait(0)`
  - leader CTA `ptx::tcgen05_after_thread_sync()`
  - leader CTA `umma_arrive_multicast_2x1SM(full_tmem)`
- but change the precondition wait from:
  - `empty_tmem.try_wait(0)`
- to:
  - `empty_tmem.try_wait(1)`

Why this was worth checking:

- with `RingPipeline<1>`, the first producer-side `tmem_pipeline.advance()` returns phase `0` and flips internal phase to `1`
- the real kernel therefore waits on `empty_tmem` phase `1` before the first producer-side TMEM commit
- the previous standalone probe was not respecting that detail

Observed result after rebuild:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - process times out during `torch.cuda.synchronize()`
  - command exits with code `124`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - process times out inside the API call
  - command exits with code `124`

What this means:

- the hang is not explained by the earlier ad-hoc barrier bootstrap
- the hang is not explained just by waiting on the wrong initial empty-barrier phase
- even a phase-aligned first `full_tmem` multicast-arrive is still enough to wedge the probe

### Follow-up: even a paired `full_tmem` wait plus `empty_tmem` release still hangs

I then pushed the same standalone probe one step closer to the CUTLASS-style producer/consumer pair, still with no MMA loop at all:

- keep the phase-aligned `empty_tmem.try_wait(1)`
- leader CTA issues `umma_arrive_multicast_2x1SM(full_tmem)`
- then on the same leader CTA:
  - poll `full_tmem.try_wait(0)`
  - `ptx::tcgen05_after_thread_sync()`
  - `ptx::tcgen05_before_thread_sync()`
  - `umma_arrive_2x1SM_sm0(empty_tmem)`

So this variant now has a matched empty/full barrier exchange shape, just without the actual `SM100_MMA_F8F6F4_2x1SM_SS::fma(...)` loop.

Observed result after rebuild:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - process times out during `torch.cuda.synchronize()`
  - command exits with code `124`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - process times out inside the API call
  - command exits with code `124`

What this narrows down:

- the bad behavior is not just "producer commit without a matching empty-barrier release"
- even the fuller standalone empty/full TMEM handshake still fails without any MMA payload
- this further strengthens the interpretation that:
  - `umma_arrive_multicast_2x1SM(full_tmem)` is not a valid standalone primitive in this probe shape
  - or the remaining missing requirements live inside the real CUTLASS `PipelineUmmaAsync` contract rather than in a small local barrier tweak

Practical implication:

- another local tweak to the standalone TMEM barrier choreography is now low-probability
- the next useful step should be one of:
  - instantiate the smallest real CUTLASS-style `PipelineUmmaAsync<..., Shape<_2,_1,_1>>` contract inside the probe
  - or copy the narrowest known-good `2SM` TMEM producer/consumer skeleton from an existing DeepGEMM kernel instead of continuing to hand-roll the barrier protocol

### Follow-up: wrapping the probe in `PipelineUmmaAsync` still hangs

I then tried the first actual CUTLASS helper bridge instead of continuing with raw barrier calls:

- keep the same standalone clustered `Q` + paged-KV producer scaffold
- keep the public clustered survivor path unchanged
- reinterpret the existing `full_tmem_barriers[0]` / `empty_tmem_barriers[0]` pair as a
  `cutlass::PipelineUmmaAsync<1, Shape<_2,_1,_1>>::SharedStorage`
- initialize that TMEM barrier pair with `PipelineUmmaAsync::init_barriers(...)`
- construct:
  - one producer-side `PipelineUmmaAsync` object with `role=Producer`
  - one consumer-side `PipelineUmmaAsync` object with `role=Consumer`
- on leader CTA only, run:
  - `producer_try_acquire` + `producer_acquire`
  - `producer_commit`
  - `consumer_try_wait` + `consumer_wait`
  - `consumer_release`
- still no manual `SM100_MMA_F8F6F4_2x1SM_SS::fma(...)` loop

There was one trivial bring-up fix during this try:

- the JIT kernel source needed `#include <cutlass/pipeline/sm100_pipeline.hpp>` before the probe could compile

Observed result after rebuild:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - process times out during `torch.cuda.synchronize()`
  - command exits with code `124`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - process times out inside the API call
  - command exits with code `124`

What this means:

- merely swapping the raw `umma_arrive_multicast_2x1SM` / `umma_arrive_2x1SM_sm0` calls for
  `PipelineUmmaAsync` wrapper calls does not unblock the probe
- the missing requirement is therefore deeper than "use the helper function name instead of the raw intrinsic"
- the likely remaining issue is one of:
  - the probe still does not match the real producer/consumer role partitioning of a known-good `2SM` kernel
  - the helper needs to be embedded in the full surrounding state machine, not used as an isolated one-step exchange
  - or the standalone probe still lacks another prerequisite around TMEM allocation / consumer ownership / phase progression

Practical implication:

- the next step should stop trying to locally simplify the `full_tmem` exchange
- the highest-value follow-up is now to copy the narrowest known-good `2SM` TMEM pipeline skeleton from an existing DeepGEMM kernel and adapt the probe to that shape, rather than only wrapping the existing probe with helper APIs

### Follow-up: copying the known-good `2SM` TMEM ownership shape finally works

I then stopped trying to make the standalone TMEM exchange "smaller" and instead copied the narrowest relevant ownership pattern from the working `sm100_bf16_gemm.cuh` `2SM` path into the probe.

The new probe shape is:

- keep the working clustered `Q` producer
- keep the working clustered paged-KV producer
- keep leader-CTA elected-lane `full_q.try_wait(0)` and `full_kv.try_wait(0)`
- restore a real `SM100_MMA_F8F6F4_2x1SM_SS::fma(...)` loop
- but change the TMEM contract to match the working `2SM` ownership model:
  - `full_tmem_barriers[0].init(1)`
  - `empty_tmem_barriers[0].init(32)`
  - one dedicated leader-CTA warp waits on `empty_tmem.wait(1)`, issues the MMA loop, then multicasts `full_tmem`
  - one separate leader-CTA warp waits on `full_tmem.wait(0)`, then does `ptx::tcgen05_before_thread_sync()` and `empty_tmem.arrive(0u)`
- remove the experimental `PipelineUmmaAsync` wrapper from the probe again

This is much closer to the real working GEMM structure than the earlier one-thread or helper-wrapped standalones:

- producer-side TMEM wait/commit is owned by a full warp, not a single elected lane
- consumer-side `empty_tmem` release is also owned by a full warp, with arrival count matching that ownership
- the probe now includes the real MMA payload instead of trying to validate `full_tmem` commit in isolation

Observed result after rebuild:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `sync ok 0.0 0`
  - `EXIT:0`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - `returned from api`
  - `sync ok 0.0 0`
  - `EXIT:0`

What this means:

- the first live clustered `2x1SM` MMA + TMEM step is now proven in the standalone probe
- the earlier hangs were not just "MMA is broken" or "TMEM multicast-arrive is impossible"
- the missing requirement was the ownership and arrival-count shape around the TMEM pipeline:
  - one-warp producer-side TMEM wait/commit
  - one-warp consumer-side wait/release
  - arrival count matching actual consumer participation

This is the biggest stage-2 bring-up milestone so far:

- clustered `Q` producer: proven
- clustered paged-KV producer: proven
- first `2x1SM` MMA issue: proven
- first `2SM` TMEM full/empty contract: proven

Practical implication:

- the next step should stop spending time on standalone contract doubt
- the correct next move is to fold this now-proven `2SM` producer/TMEM ownership pattern back into an internal clustered survivor kernel path
- the new survivor work should preserve this exact TMEM ownership discipline instead of reverting to the earlier single-lane / ad-hoc barrier experiments

### Follow-up: first attempt to fold the proven TMEM ownership back into the real `2SM` survivor kernel still crashes

I then moved from the standalone contract probe back to the real internal clustered survivor kernel path.

Two code changes were made together for this try:

- switch the internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` JIT entry back from
  `sm100_paged_mqa_clustered_2sm_contract_probe<...>`
  to
  `sm100_paged_mqa_clustered_2sm_page_survivor<...>`
- update the real `kUse2SmMma` producer-side TMEM contract in
  `sm100_paged_mqa_page_survivor_core_impl(...)` to match the proven standalone pattern more closely:
  - full producer warp waits on `empty_tmem`
  - only an elected lane issues the MMA loop
  - the full producer warp calls `umma_arrive_multicast_2x1SM(full_tmem)`
  - do not leave `full_tmem` commit inside a single-lane-only branch

Runtime bring-up fix:

- the internal `2SM` runtime had to stop using `num_math_threads = 0`
- it now instantiates the real kernel with:
  - `num_specialized_threads = 128`
  - `num_math_threads = 128`

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- direct internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` on the small synthetic case now:
  - compiles the real kernel
  - returns from the API in the async path
  - but fails on `torch.cuda.synchronize()` with:
    - `CUDA error: unspecified launch failure`
  - under `CUDA_LAUNCH_BLOCKING=1`, fails inside the API call with:
    - `CUDA_ERROR_LAUNCH_FAILED`

What this means:

- the proven TMEM ownership fix was necessary to get past the earlier standalone blocker
- but it is not sufficient by itself to make the full survivor kernel correct
- the remaining failure surface has moved past the first MMA/TMEM contract and is now more likely in one of:
  - the real consumer-side TMEM read / release path in the survivor math warps
  - the page-owned reducer logic after TMEM consumption
  - or some remaining mismatch between the distributed `2SM` operand layout and the full survivor consumer mapping

### Follow-up: same-page clustered KV multicast does not remove the real-kernel launch failure

To separate "distributed per-CTA page operand layout" from "downstream consumer/reducer logic", I tried one more direct bisection inside the real `2SM` survivor kernel:

- keep the same TMEM producer-side fix as above
- but temporarily make the `kUse2SmMma` KV producer load the same clustered page into both CTAs again:
  - `tensor_map_kv` / `tensor_map_sf_kv` use `num_tma_multicast = 2`
  - leader CTA does `arrive_and_expect_tx(2 * kv_bytes)`
  - sibling CTA does `arrive(0u)`
- this intentionally backs away from the intended one-page-per-CTA data layout
- the goal was only to ask:
  - "is the crash caused by the distinct per-CTA clustered KV page layout, or is it later than that?"

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- direct internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` still behaves the same:
  - async:
    - returns from API
    - `torch.cuda.synchronize()` fails with `CUDA error: unspecified launch failure`
  - launch-blocking:
    - fails inside the API call with `CUDA_ERROR_LAUNCH_FAILED`

What this narrows down:

- the real-kernel crash is not explained just by the distinct per-CTA KV page load contract
- switching back to the simpler same-page clustered KV multicast does **not** make the real kernel survive
- that pushes the remaining blocker further downstream, most likely into:
  - TMEM consumer-side load/release behavior in the full survivor math path
  - or the page-owned survivor reducer / store contract after TMEM data becomes visible

Current best interpretation:

- standalone clustered `2SM` producer + first MMA + first TMEM contract: proven
- folding only the producer-side TMEM ownership fix into the real survivor kernel: not yet sufficient
- the next useful debug step should stay inside the real `2SM` survivor kernel and narrow:
  - TMEM consumer-side release ownership
  - per-warp TMEM read participation
  - and the first page-survivor reducer/store steps

Practical implication:

- keep the internal `2SM` API pointed at the real survivor kernel for now, because it is the right live debug target
- do not go back to re-bisecting the standalone contract probe unless a later regression specifically re-breaks it

### Follow-up: the internal `2SM` path had still been instantiating the contract-probe branch

While digging into the real-kernel crash, I noticed one important wiring mistake:

- the internal `sm100_paged_mqa_clustered_2sm_page_survivor<...>` wrapper was still passing:
  - `kUse2SmContractProbe = true`
- so the internal JIT entry had been compiling the `2SM` wrapper shell, but still taking the math-side contract-probe branch instead of the actual survivor consumer path

I fixed that wrapper to pass:

- `kUse2SmContractProbe = false`

Observed result after rebuild:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- the direct internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` behavior does **not** improve:
  - async:
    - returns from API
    - `torch.cuda.synchronize()` still fails with `CUDA error: unspecified launch failure`
  - launch-blocking:
    - still fails in the API call with `CUDA_ERROR_LAUNCH_FAILED`

What this means:

- the remaining failure is not just a stale wrapper accidentally reusing the old contract-probe branch
- the crash really does persist in the actual `2SM` survivor consumer path

### Follow-up: even skipping all TMEM loads and reducer/store work still crashes

To isolate whether the bad behavior comes from TMEM reads or the page-survivor reducer, I made the real `kUse2SmMma` math path much more aggressive:

- keep the real clustered `2SM` producer path
- keep the real `full_tmem.wait(...)`
- but after TMEM becomes visible:
  - immediately do `ptx::tcgen05_before_thread_sync()`
  - `empty_tmem.arrive()`
  - `continue`
- so this try removes:
  - all TMEM loads
  - all scalar reduction
  - all page-top2 maintenance
  - all survivor stores

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- direct internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` still fails the same way:
  - async:
    - returns from API
    - `torch.cuda.synchronize()` fails with `CUDA error: unspecified launch failure`
  - launch-blocking:
    - fails in the API call with `CUDA_ERROR_LAUNCH_FAILED`

What this narrows down:

- the real-kernel crash is not caused by:
  - TMEM load instructions
  - scalar QK reduction
  - page-top2 merge logic
  - survivor output stores
- the failure happens earlier, inside or before the full consumer-side TMEM wait/release participation itself

### Follow-up: leader-CTA-only TMEM consumer participation still crashes

I then narrowed one step further:

- keep the same "no TMEM loads, no reducer, no stores" early-exit math path
- change the `2SM` TMEM consumer participation to leader CTA only:
  - `kTmemConsumerArrivalCount = 128` for `kUse2SmMma`
  - non-leader CTA math threads skip the `full_tmem.wait(...)` / `empty_tmem.arrive()` path entirely
  - leader CTA math threads still:
    - wait on `full_tmem`
    - then immediately release `empty_tmem`

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- direct internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` still fails identically:
  - async:
    - returns from API
    - `torch.cuda.synchronize()` fails with `CUDA error: unspecified launch failure`
  - launch-blocking:
    - fails in the API call with `CUDA_ERROR_LAUNCH_FAILED`

What this means:

- the crash is not explained just by non-leader CTA consumer participation
- even with:
  - no TMEM loads
  - no reducer
  - no stores
  - leader-CTA-only TMEM consumer wait/release
  the real multi-iteration survivor kernel still fails

Current best interpretation:

- the standalone first-iteration `2SM` producer/TMEM contract is proven
- the real `2SM` survivor kernel fails earlier than TMEM reads or reducer logic
- the most likely remaining failure surface is now in the full multi-iteration pipeline mechanics:
  - Q/KV barrier recycling across later splits
  - TMEM stage/phase progression across iterations
  - or teardown / allocator ordering in the real persistent loop rather than the one-shot contract itself

Practical implication:

- the next useful debug step should target iteration structure, not reducer logic:
  - force the real `2SM` kernel to stop after the first KV split
  - or hard-cap the scheduler to one `q_block` / one `kv_split`
  - then reintroduce additional iterations one by one
- the evidence now strongly suggests the remaining bug is "persistent multi-iteration pipeline contract" rather than "page survivor epilogue math"

### Follow-up: hard-capping the real `2SM` survivor kernel to one `q_block` and one `kv_split` still fails

I then did the most direct version of that iteration bisection inside the real kernel:

- keep the internal `2SM` API pointed at the real survivor kernel
- keep the earlier aggressive simplifications in place for the `2SM` math path:
  - no TMEM loads
  - no scalar reduction
  - no page-top2 work
  - no survivor stores
- additionally cap the persistent loops for `kUse2SmMma` so the real kernel stops after:
  - the first scheduled `q_block`
  - and only the first `kv_split`

This cap was applied consistently to:

- the clustered `Q` producer warp
- the clustered KV producer warp
- the MMA issue warp
- the math/consumer side

Observed result after rebuild:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- the direct internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` still behaves the same:
  - async:
    - returns from API
    - `torch.cuda.synchronize()` fails with `CUDA error: unspecified launch failure`
  - launch-blocking:
    - fails in the API call with `CUDA_ERROR_LAUNCH_FAILED`

What this means:

- the remaining crash is **not** a later-iteration bug
- even the first `q_block` / first `kv_split` path inside the real survivor kernel still fails
- that sharply weakens the earlier "persistent multi-iteration pipeline contract" hypothesis

Updated best interpretation:

- standalone first-iteration `2SM` producer + first MMA + first TMEM contract: proven
- real-kernel first-iteration `2SM` path: still broken
- therefore the missing requirement is more likely some difference between:
  - the standalone probe ownership model
  - and the real survivor-kernel warp layout / barrier participation / producer-consumer overlap
  even before later iterations begin

Practical implication:

- the next debug step should compare the first-iteration live participants between:
  - `sm100_paged_mqa_clustered_2sm_contract_probe`
  - and the real `sm100_paged_mqa_clustered_2sm_page_survivor` path
- the highest-value next cuts are now:
  - strip more real-kernel warps out until its first-iteration participant set matches the standalone probe exactly
  - or temporarily repoint the real kernel’s math-side control flow to the probe skeleton and then reintroduce real survivor logic one block at a time

### Follow-up: repointing the real internal `2SM` path to a probe-matching skeleton removes the launch failure

I then took that exact next step inside `sm100_paged_mqa_page_survivor_core_impl(...)` for the internal `kUse2SmMma` path:

- keep the public clustered `split128` survivor path unchanged
- keep the internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` entry pointed at the real kernel entrypoint
- but temporarily collapse the real `kUse2SmMma` control flow onto a probe-style one-shot skeleton:
  - `full_q` / `full_kv` barrier init count `2`
  - `empty_tmem` arrival count `32`
  - one `Q` producer warp
  - one clustered same-page `KV` producer warp
  - one leader-CTA MMA issue warp
  - one leader-CTA TMEM consumer/release warp
  - everything else idle apart from required cluster sync / TMEM alloc/free
- keep the scheduler-derived `q_block_idx` / `kv_base` so this still runs through the real internal runtime entry and scheduling surface
- do **not** re-enable TMEM loads, scalar reduction, or survivor stores yet

This is intentionally not the final kernel. It is a bisection step to answer one narrower question:

- if the real internal `2SM` entry uses the same first-iteration participant/ownership skeleton as the standalone contract probe, does the launch failure disappear?

Observed result after rebuild:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- direct internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` now succeeds both ways:
  - async:
    - `schedule shape (75, 2)`
    - `returned from api (128, 1, 128) (128, 1, 128)`
    - `sync ok -inf -1`
  - launch-blocking:
    - `schedule shape (75, 2)`
    - `returned from api (128, 1, 128) (128, 1, 128)`
    - `sync ok -inf -1`

What this means:

- the earlier real-kernel launch failure was **not** inherent to:
  - the internal runtime entry
  - the clustered `split128` scheduler surface
  - the real kernel symbol / launch geometry by itself
- the failure really does depend on extra participant/control-flow state that existed in the previous real `kUse2SmMma` path
- once the real internal path is reduced to the probe-matching ownership skeleton, the first live `2SM` clustered path survives

Important caveat:

- `sync ok -inf -1` is expected for this temporary bisection state
- that output just reflects the fact that this probe skeleton still does not execute the real survivor epilogue or write valid survivor results
- so this is a bring-up milestone, not a usable kernel result yet

Updated best interpretation:

- standalone `2SM` probe success was not a red herring
- the real-kernel crash came from the extra live participants / pipeline structure in the earlier `kUse2SmMma` implementation
- the next job is now well-defined:
  - reintroduce the real pieces one at a time on top of this surviving skeleton until the exact re-break point is found

Immediate next reintroduction order:

1. keep the surviving one-shot skeleton intact
2. add back the intended per-CTA distinct page ownership for KV
3. add back TMEM loads into registers on the consumer side
4. add back scalar weighted-reduction without survivor merge/writeback
5. add back page-local survivor state and final stores
6. only after all that survives, restore persistent multi-split / multi-q-block iteration

This is the first time the internal real-kernel `2SM` entry itself has survived after being reduced to the known-good ownership model, so it is the current stage-2 bring-up baseline.

### Follow-up: reintroducing distinct per-CTA KV page ownership re-breaks the internal `2SM` skeleton

I then took the first planned reintroduction step on top of that surviving skeleton:

- keep the one-shot probe-matching internal `2SM` skeleton
- keep TMEM loads, scalar reduction, and survivor stores disabled
- change only the clustered KV producer back toward the intended split-`128` layout:
  - each CTA rank now loads its own local `PAGE_KV=64` page
  - `kv_page_offset = kv_base * kNumPagesPerSplit + local_page_owner`
  - `tensor_map_kv` / `tensor_map_sf_kv` use `num_tma_multicast = 1`
  - both CTAs call `arrive_and_expect_tx(local_kv_bytes)` on the shared `full_kv` barrier
- `full_q` remains the same clustered multicast producer path
- MMA issue / TMEM wait-release ownership remains the same surviving probe-style shape

This was meant to answer one narrower question:

- does the first failure come back immediately once the internal skeleton stops using same-page KV multicast and goes back to one page per CTA rank?

Observed result after rebuild:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- direct internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` hangs again:
  - async with `timeout 20s`:
    - `schedule shape (75, 2)`
    - `returned from api (128, 1, 128) (128, 1, 128)`
    - then times out during `torch.cuda.synchronize()`
    - `EXIT:124`
  - launch-blocking with `timeout 20s`:
    - `schedule shape (75, 2)`
    - then times out inside the API call
    - `EXIT:124`

What this narrows down:

- the re-break happens **before**:
  - TMEM loads into registers
  - scalar weighted reduction
  - survivor merge/store logic
- the earliest failing ingredient is therefore now much sharper:
  - distinct per-CTA clustered KV page ownership itself
  - or the exact `2x1SM` producer-side contract needed when each CTA contributes a different page tile

Updated interpretation:

- same-page clustered KV multicast is enough for the internal probe-style skeleton to survive
- switching just the KV producer back to one-page-per-CTA is enough to wedge it again
- so the next debug step should stay entirely in the producer/operand-layout contract, not move forward to TMEM loads or epilogue math yet

Highest-value next cuts from here:

1. compare this reintroduced KV path directly against the last pre-skeleton real `kUse2SmMma` KV producer shape
2. check whether the shared-memory destination layout for the two CTA-local page tiles matches what `SM100_MMA_F8F6F4_2x1SM_SS` expects
3. try the narrowest possible distinct-page probe outside the full survivor core again, but using the exact same `kv_page_offset = base + local_page_owner` layout and barrier contract now proven to re-break the internal path
4. only after that contract is understood should TMEM load/reducer bring-up continue

This is a useful failure: the re-break point has now moved from "some extra participant in the real kernel" down to the first distinct-page clustered KV operand contract.

### Follow-up: remote-arriving both local KV loads onto the leader barrier does not unblock the distinct-page skeleton

I first tested one very specific hypothesis from CUTLASS's SM100 cluster-transaction barrier API:

- maybe the problem is not the distinct per-CTA pages themselves
- maybe it is that the leader CTA is only waiting on its own local `full_kv` barrier while the sibling CTA's local TMA completion is never reflected onto that same barrier

So I changed only the distinct-page skeleton's `KV` producer-side barrier arrival:

- keep the distinct per-CTA page ownership:
  - `kv_page_offset = kv_base * kNumPagesPerSplit + local_page_owner`
  - `num_tma_multicast = 1`
- keep TMEM loads / reducer / stores disabled
- but replace the local `full_kv.arrive_and_expect_tx(local_kv_bytes)` with:
  - `full_kv.arrive_and_expect_tx(local_kv_bytes, 0, 1u)`
- in other words, both CTAs remote-arrive their expected local KV bytes onto CTA rank `0`'s `full_kv` barrier, which is the barrier the leader CTA later waits on

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- direct internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` still hangs:
  - async with `timeout 20s`:
    - `schedule shape (75, 2)`
    - `returned from api (128, 1, 128) (128, 1, 128)`
    - then times out in `torch.cuda.synchronize()`
    - `EXIT:124`
  - launch-blocking with `timeout 20s`:
    - `schedule shape (75, 2)`
    - then times out in the API call
    - `EXIT:124`

What this means:

- the failure is not explained just by "leader waits on the wrong local `full_kv` barrier"
- mapping both local KV loads onto the leader barrier still does not make the distinct-page skeleton survive
- that weakens the "missing remote cluster barrier arrive" hypothesis as the primary bug

### Follow-up: making both CTAs locally wait on their own `full_kv` barriers still does not unblock the distinct-page skeleton

I then tested the complementary hypothesis:

- perhaps the right contract is not "remote-arrive everything onto CTA0"
- perhaps each CTA must first observe completion of its own local KV page load before the leader CTA is allowed to issue the `2x1SM` MMA

So I reverted the remote-arrive experiment and changed the distinct-page skeleton again:

- keep distinct per-CTA local KV pages:
  - `kv_page_offset = kv_base * kNumPagesPerSplit + local_page_owner`
  - `num_tma_multicast = 1`
  - local `arrive_and_expect_tx(local_kv_bytes)`
- change the `full_kv` wait step so both CTA ranks run the `try_wait(0)` on their own local `full_kv` barrier
- keep the cluster sync after those local waits
- keep TMEM loads / reducer / stores disabled

Observed result:

- focused public validation still passes:
  - `3 passed, 5 deselected`
- direct internal `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` still hangs the same way:
  - async with `timeout 20s`:
    - `schedule shape (75, 2)`
    - `returned from api (128, 1, 128) (128, 1, 128)`
    - then times out in `torch.cuda.synchronize()`
    - `EXIT:124`
  - launch-blocking with `timeout 20s`:
    - `schedule shape (75, 2)`
    - then times out in the API call
    - `EXIT:124`

What this narrows down further:

- the distinct-page failure is not fixed by either of the two obvious `full_kv` synchronization interpretations:
  - remote-arrive both local loads onto the leader barrier
  - or have both CTAs locally wait on their own `full_kv` barriers before the leader proceeds
- so the issue is probably deeper than just "which barrier instance should the leader wait on?"
- the more likely remaining surfaces are now:
  - the operand-layout contract of the two CTA-local KV pages themselves
  - the exact shared-memory address / descriptor shape that `SM100_MMA_F8F6F4_2x1SM_SS` expects for distinct-page clustered operands
  - or an additional producer-side cluster contract that neither of these two simple barrier rewrites captured

Practical repo state after these two tries:

- both failed distinct-page experiments were reverted
- the internal `2SM` path is restored to the last known-good same-page probe-style skeleton
- direct internal probe is back to:
  - async: `sync ok -inf -1`
  - launch-blocking: `sync ok -inf -1`
- focused public validation remains:
  - `3 passed, 5 deselected`

That keeps the repo on the currently proven bring-up baseline while preserving the new negative results.

### Follow-up: expose the standalone `2SM` contract probe as an internal debug API

At this point the fastest way to keep narrowing the distinct-page issue was to stop bisecting through the full survivor-core path and expose the standalone `2SM` contract probe directly through the extension.

I added a new internal-only binding:

- `_C.fp8_paged_mqa_clustered_split128_2sm_contract_probe(...)`

It takes the same tensors as the internal `2sm_page_survivor` probe entry and now supports these debug flags:

- `use_distinct_kv_pages=False|True`
- `use_distinct_kv_pages_with_2sm_tma=False|True`
- `use_manual_local_kv_fill=False|True`
- `use_same_page_local_kv_tma=False|True`
- `use_manual_kv_data_fill=False|True`
- `use_manual_sf_fill=False|True`

This is not a public path and does not affect the public helper selection. It exists only to let us ask narrower bring-up questions without repointing the real survivor kernel entry every time.

Implementation notes:

- same-page probe path instantiates:
  - `sm100_paged_mqa_clustered_2sm_contract_probe<..., false>`
- distinct-page probe path instantiates:
  - `sm100_paged_mqa_clustered_2sm_contract_probe<..., true>`
- the distinct-page variant keeps the probe skeleton otherwise unchanged and changes only the clustered KV operand contract:
  - CTA rank `0` loads `block_table[0]`
  - CTA rank `1` loads `block_table[1]`
  - `num_tma_multicast = 1`
  - each CTA locally `arrive_and_expect_tx(kKVLoadBytes)`
  - leader CTA still performs the same downstream `full_kv.try_wait(0)` / MMA / `full_tmem` / `empty_tmem` sequence as the known-good probe

### Follow-up: the standalone same-page probe still succeeds, and the standalone distinct-page probe hangs too

With that internal debug API exposed, I ran both probe modes directly on the synthetic one-request case.

Observed result for the standalone same-page contract probe:

- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api (128, 1, 128) (128, 1, 128)`
  - `sync ok 0.0 0`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - `returned from api (128, 1, 128) (128, 1, 128)`
  - `sync ok 0.0 0`

Observed result for the standalone distinct-page contract probe:

- async with `timeout 20s`:
  - `schedule shape (75, 2)`
  - `returned from api (128, 1, 128) (128, 1, 128)`
  - then times out in `torch.cuda.synchronize()`
  - `EXIT:124`
- launch-blocking with `timeout 20s`:
  - `schedule shape (75, 2)`
  - then times out in the API call
  - `EXIT:124`

Focused public validation after adding the debug binding still passes:

- `3 passed, 5 deselected`

What this proves:

- the distinct-page failure is now reproduced in the narrowest useful standalone environment we have
- it is **not** specific to:
  - the real survivor kernel control flow
  - the real survivor scheduler loop
  - TMEM loads into registers
  - weighted reduction
  - survivor merge/store logic
- the break point is now firmly inside the standalone clustered operand bring-up itself:
  - distinct per-CTA KV page ownership
  - plus whatever exact `2x1SM` operand layout / producer-side contract that mode requires

Why this matters:

- this is the sharpest narrowing so far
- earlier evidence only showed that the distinct-page contract re-broke the internal skeleton
- now we know the same failure appears even in the standalone contract probe once same-page multicast is replaced with one local page per CTA

Current best next step from here:

1. inspect the exact shared-memory operand layout that `SM100_MMA_F8F6F4_2x1SM_SS` expects across the 2-CTA cluster
2. compare the current distinct-page probe's `smem_kv[0]` addressing against a known-good clustered `2x1SM` operand layout in DeepGEMM/CUTLASS
3. only after that contract is matched should the real stage-2 epilogue-local work resume

This is a meaningful milestone even though it is still a failure: the distinct-page bug is no longer "somewhere in the survivor kernel." It is now reproduced in the standalone `2SM` clustered KV operand probe itself.

### Follow-up: distinct-page probe succeeds when local KV tiles are filled manually instead of loaded by TMA

I then pushed the standalone probe one step further to separate:

- "is the distinct-page bug in the `2x1SM` MMA operand layout itself?"
- from
- "is the bug in the distinct-page clustered KV TMA path / completion contract?"

To do that, I extended the internal debug binding again:

- `_C.fp8_paged_mqa_clustered_split128_2sm_contract_probe(..., use_distinct_kv_pages=True, use_manual_local_kv_fill=True)`

This mode keeps the distinct-page clustered probe skeleton but removes KV TMA from the equation:

- keep the same clustered `Q` producer
- keep the same `2x1SM` MMA issue warp
- keep the same TMEM full/empty ownership contract
- keep the same two-CTA cluster launch shape
- but replace the distinct-page KV TMA loads with manual local shared-memory fills on each CTA:
  - local `smem_kv[0]` is filled with a CTA-rank-specific byte pattern
  - local `smem_sf_kv[0]` is filled with `1.0f`
  - both CTAs just `arrive(0u)` on `full_kv`

This is not a real kernel path. It is purely a debug mode to ask whether the `2x1SM` clustered MMA path survives once the local operand tiles already exist in shared memory.

Observed result:

- distinct-page manual-fill probe succeeds
- without launch blocking:
  - `schedule shape (75, 2)`
  - `returned from api (128, 1, 128) (128, 1, 128)`
  - `sync ok 0.0 0`
  - `EXIT:0`
- with `CUDA_LAUNCH_BLOCKING=1`:
  - `schedule shape (75, 2)`
  - `returned from api (128, 1, 128) (128, 1, 128)`
  - `sync ok 0.0 0`
  - `EXIT:0`

Focused public validation after adding this debug mode still passes:

- `3 passed, 5 deselected`

What this proves:

- the distinct-page bug is **not** inherent to:
  - the `SM100_MMA_F8F6F4_2x1SM_SS` clustered MMA itself
  - the basic clustered operand layout once the local KV tiles already exist in shared memory
  - the TMEM full/empty ownership model
- the remaining failure surface is now much narrower:
  - the distinct-page clustered KV TMA path
  - or the exact TMA completion / barrier-bytes contract for that path

Updated interpretation:

- same-page TMA probe: works
- distinct-page TMA probe: hangs
- distinct-page manual-local-fill probe: works

That combination is strong evidence that the blocker is on the producer side, not in the downstream `2x1SM` MMA contract.

Practical implication:

- the next bring-up step should stay entirely on the clustered KV producer path
- likely next useful bisections are:
  1. same page coord on both CTAs, but force `num_tma_multicast = 1` local loads instead of multicast
  2. distinct-page KV data TMA with manual scalar-factor fill
  3. manual KV data fill with distinct-page scalar-factor TMA
  4. compare expected `full_kv` transaction bytes against the actual clustered TMA completion behavior for the two local loads

This is the strongest narrowing so far because it removes the `2x1SM` MMA operand-layout suspicion and points directly at the distinct-page clustered KV TMA contract itself.

### Follow-up: same-page local KV TMA also hangs, so the problem is broader than distinct page coords

The next producer-only bisection was to separate:

- "is the failure specifically about different page coords across the two CTAs?"
- from
- "is the failure about using two independent local KV TMA loads at all under this `2x1SM` probe contract?"

I added one more internal debug mode to the standalone contract probe:

- `_C.fp8_paged_mqa_clustered_split128_2sm_contract_probe(..., use_same_page_local_kv_tma=True)`

This mode keeps the same-page operand choice but changes only the KV producer contract:

- both CTAs load the same `block_table[0]` page coord
- `num_tma_multicast = 1` on both CTAs instead of a single clustered multicast load
- each CTA locally `arrive_and_expect_tx(kKVLoadBytes)`
- the downstream MMA / TMEM ownership model stays identical to the known-good same-page multicast probe

Observed result:

- async with `timeout 20s`:
  - `schedule shape (75, 2)`
  - `returned from api (128, 1, 128) (128, 1, 128)`
  - then times out in `torch.cuda.synchronize()`
  - `EXIT:124`
- launch-blocking with `timeout 20s`:
  - `schedule shape (75, 2)`
  - then times out in the API call
  - `EXIT:124`

Focused public validation still passes:

- `3 passed, 5 deselected`

What this changes in the diagnosis:

- the producer-side failure is **not** specific to distinct page coords
- even when both CTAs target the same page, switching from clustered multicast TMA to two local `num_tma_multicast = 1` KV TMA loads is enough to wedge the probe
- combined with the manual-local-fill success, that means the blocker is now best understood as:
  - the two-local-load clustered KV TMA completion contract
  - not the downstream `2x1SM` MMA layout
  - and not specifically the "different page coords per CTA" data choice

Updated narrowing:

- same-page clustered multicast KV TMA: works
- same-page local-per-CTA KV TMA: hangs
- distinct-page local-per-CTA KV TMA: hangs
- distinct-page manual local shared-memory fill: works

That is a much sharper producer-side picture. The next most valuable splits are now:

1. KV-data TMA with manual scalar-factor fill
2. manual KV-data fill with scalar-factor TMA
3. inspect whether the successful path fundamentally requires `cta_group::2` multicast TMA rather than two `cta_group::1` local TMA completions

This is another meaningful milestone because it rules out "different page coords" as the primary trigger and points more directly at the clustered local-KV TMA contract itself.

### Follow-up: either local KV-data TMA or local SF TMA alone is enough to re-break the probe

I then added the next two standalone producer-only debug modes to `_C.fp8_paged_mqa_clustered_split128_2sm_contract_probe(...)`:

- `use_distinct_kv_pages=True, use_manual_sf_fill=True`
  - local per-CTA KV-data TMA
  - manual `smem_sf_kv` fill with `1.0f`
- `use_distinct_kv_pages=True, use_manual_kv_data_fill=True`
  - manual local `smem_kv` fill
  - local per-CTA SF TMA

These are not real kernel modes. They only exist to ask whether the failure is coming from:

- the FP8 KV-data TMA side
- the scalar-factor TMA side
- or the combination

Observed results after rebuild:

For `use_manual_sf_fill=True`:

- async with `timeout 20s`:
  - `mode manual_sf schedule (75, 2)`
  - `returned (128, 1, 128) (128, 1, 128)`
  - then times out in `torch.cuda.synchronize()`
  - `EXIT:124`
- launch-blocking with `timeout 20s`:
  - `mode manual_sf schedule (75, 2)`
  - then times out in the API call
  - `EXIT:124`

For `use_manual_kv_data_fill=True`:

- async with `timeout 20s`:
  - `mode manual_kv schedule (75, 2)`
  - `returned (128, 1, 128) (128, 1, 128)`
  - then times out in `torch.cuda.synchronize()`
  - `EXIT:124`
- launch-blocking with `timeout 20s`:
  - `mode manual_kv schedule (75, 2)`
  - then times out in the API call
  - `EXIT:124`

Focused public validation still passes:

- `3 passed, 5 deselected`

What this means:

- the failure does **not** require both local KV producer pieces to be TMA-backed at once
- a local per-CTA TMA on either producer subpath is already enough to wedge the probe:
  - KV-data TMA alone: hangs
  - SF TMA alone: hangs
- combined with the earlier manual-local-fill success, this points away from data-format-specific issues and toward a more general producer-side contract problem around clustered local `cta_group::1` KV TMA completion

Updated narrowing:

- same-page clustered multicast KV-data + SF TMA: works
- same-page local-per-CTA KV-data + SF TMA: hangs
- distinct-page local-per-CTA KV-data + SF TMA: hangs
- distinct-page KV-data TMA + manual SF fill: hangs
- distinct-page manual KV-data fill + SF TMA: hangs
- distinct-page manual local KV-data + SF fill: works

Current best interpretation:

- the remaining bug is not in:
  - the downstream `2x1SM` MMA layout
  - the specific page coords chosen
  - FP8 KV payload TMA alone versus SF TMA alone
- the most likely culprit is now the clustered local-KV TMA completion contract itself, probably something fundamental about using two local `cta_group::1` KV producer TMAs under this `2x1SM` probe shape instead of one clustered multicast `cta_group::2` path

This is another meaningful milestone because it sharply weakens the "maybe only one of the two KV producer tensors is broken" hypothesis and points to the shared local-TMA producer contract instead.

### Follow-up: distinct-page KV loads survive when forced onto the SM100 `2SM` TMA path

The next hypothesis came directly from `deep_gemm/include/deep_gemm/common/tma_copy.cuh`:

- `num_tma_multicast == 1` uses the local `SM90_TMA_LOAD_{2D,3D}` path
- `num_tma_multicast > 1` on SM100 uses `SM100_TMA_2SM_LOAD_{2D,3D}`

So I added one more standalone debug mode to `_C.fp8_paged_mqa_clustered_split128_2sm_contract_probe(...)`:

- `use_distinct_kv_pages=True, use_distinct_kv_pages_with_2sm_tma=True`

This mode keeps distinct per-CTA page ownership:

- CTA rank `0` still targets `block_table[0]`
- CTA rank `1` still targets `block_table[1]`

But it changes the producer issue/arrival contract:

- both KV-data and SF copies issue with `num_tma_multicast = 2`
- this forces the SM100 `2SM` TMA path instead of the local `cta_group::1` path
- leader CTA does `arrive_and_expect_tx(2 * expected_bytes)`
- sibling CTA does `arrive(0u)`

Observed results after rebuild:

- new mode with `timeout 25s`:
  - returns successfully
  - `torch.cuda.synchronize()` completes
  - `OK (128, 1, 128) (128, 1, 128) 0.0 0`
  - `EXIT:0`
- old distinct local-per-CTA mode with `timeout 25s`:
  - still times out
  - `EXIT:124`

Focused public validation still passes:

- `3 passed, 5 deselected`

What this changes in the diagnosis:

- the failure is **not** "distinct pages are impossible for the clustered `2x1SM` consumer"
- the failure is much more specifically:
  - the local `num_tma_multicast = 1` KV producer path
  - which falls onto the SM90-style `cta_group::1` TMA issue path in `tma_copy.cuh`
- distinct per-CTA page ownership itself is now proven compatible with the downstream `2x1SM` MMA / TMEM contract as long as the producer stays on the SM100 `2SM` TMA path

Updated narrowing:

- same-page clustered multicast KV-data + SF TMA: works
- same-page local-per-CTA KV-data + SF TMA: hangs
- distinct-page local-per-CTA KV-data + SF TMA: hangs
- distinct-page KV-data TMA + manual SF fill: hangs
- distinct-page manual KV-data fill + SF TMA: hangs
- distinct-page manual local KV-data + SF fill: works
- distinct-page with SM100 `2SM` KV-data + SF TMA: works

This is the most important producer-side milestone so far because it turns the earlier "local KV TMA contract is broken somehow" suspicion into a much sharper conclusion:

- the bad path appears to be the local SM90-style `cta_group::1` KV TMA contract
- the good path appears to be the SM100 `2SM` TMA contract, even for distinct page coords

Practical implication for stage-2:

- do **not** design the epilogue-local survivor kernel around two independent local KV TMAs
- keep the clustered KV producer on a `2SM` TMA/barrier contract
- then build the page-local survivor epilogue on top of that proven producer shape

### Follow-up: the distinct-page `2SM` TMA probe survives, but it does not load the intended distinct KV data

The previous milestone established that this standalone mode survives:

- `_C.fp8_paged_mqa_clustered_split128_2sm_contract_probe(..., use_distinct_kv_pages=True, use_distinct_kv_pages_with_2sm_tma=True)`

That was useful for narrowing the barrier/arrival contract, but it still left one critical gap:

- survival alone does **not** prove that the producer actually fetched the intended per-CTA page data

So I added one more internal-only breadcrumb to the standalone probe kernel:

- after the first KV producer wait/cluster-sync, each CTA in the first cluster writes:
  - the first loaded KV byte
  - the first loaded KV scale
  - the page coord it intended to fetch

These values are written into the first few survivor slots only for probe inspection.

Observed probe on the same synthetic one-request case:

- expected `block_table` pages:
  - CTA `0` target page: `1`
  - CTA `1` target page: `9`
- expected first KV bytes for those pages:
  - page `1`: `103`
  - page `9`: `247`
- expected first KV scales for those pages:
  - page `1`: `0.006243024952709675`
  - page `9`: `0.005929129663854837`

Observed same-page clustered multicast mode:

- scores `[0:4] = [103.0, 103.0, 0.006243024952709675, 0.006243024952709675]`
- indices `[0:2] = [1, 1]`

This matches the known-good same-page contract exactly:

- both CTAs really see page `1`
- both CTAs really see the expected first byte / first scale for that page

Observed distinct-page `2SM` TMA mode:

- scores `[0:4] = [0.0, 1.0, 1.0, 1.0]`
- indices `[0:2] = [1, 9]`

This is the important correction:

- the distinct-page `2SM` TMA mode still survives
- but its loaded KV byte / scale fingerprints do **not** match the intended page data
- so this mode is **not** a semantically correct distinct-page producer

What this changes in the diagnosis:

- the earlier liveness success was real, but it only proved that the SM100 `2SM` TMA/barrier path can keep the probe alive
- it did **not** prove that passing different page coords per CTA through that path yields valid distinct KV operands
- the current evidence is now:
  - same-page clustered multicast `2SM` producer: alive and data-correct
  - distinct-page local `cta_group::1` producer: hangs
  - distinct-page forced `2SM` producer: alive but data-incorrect

Practical implication for stage-2 is now narrower and more honest:

- keep using the proven `2SM` barrier/TMEM ownership skeleton as the consumer-side foundation
- but do **not** assume the current "distinct per-CTA page coord + `num_tma_multicast=2`" producer is a valid final data path
- the next producer-side work must find a semantically correct way to feed two distinct pages into the clustered `2x1SM` consumer before the real stage-2 epilogue-local kernel can be considered correct

### Follow-up: the "data-incorrect distinct-page `2SM` mode" diagnosis was caused by miswired probe instantiations

After adding the KV fingerprint breadcrumbs, I re-read the runtime instantiations in
`csrc/jit_kernels/impls/sm100_mqa_logits.hpp` and found a serious plumbing bug:

- `SM100PagedMQAClustered2SmDistinctKv2SmTmaContractProbeRuntime` had been instantiating:
  - `sm100_paged_mqa_clustered_2sm_contract_probe<..., true, false, true>`
  - which means:
    - `kUseDistinctKvPages = true`
    - `kUseDistinctKvPagesWith2SmTma = false`
    - `kUseManualLocalKvFill = true`
- and `SM100PagedMQAClustered2SmDistinctKvManualFillContractProbeRuntime` had been instantiating:
  - `sm100_paged_mqa_clustered_2sm_contract_probe<..., true, true>`
  - which accidentally selected the forced `2SM` TMA mode instead of manual fill

So the earlier "distinct-page `2SM` survives but loads garbage" result was not actually testing the intended mode at all.

I fixed the two runtime instantiations:

- forced distinct-page `2SM` path now instantiates:
  - `sm100_paged_mqa_clustered_2sm_contract_probe<..., true, true>`
- manual-fill path now instantiates:
  - `sm100_paged_mqa_clustered_2sm_contract_probe<..., true, false, true>`

Then I reran the same fingerprint probe on the synthetic one-request case.

Expected values:

- target pages:
  - CTA `0`: page `1`
  - CTA `1`: page `9`
- expected first KV bytes:
  - page `1`: `103`
  - page `9`: `247`
- expected first KV scales:
  - page `1`: `0.006243024952709675`
  - page `9`: `0.005929129663854837`

Observed after the runtime fix:

- same-page clustered multicast:
  - scores `[0:4] = [103.0, 103.0, 0.006243024952709675, 0.006243024952709675]`
  - indices `[0:2] = [1, 1]`
- distinct-page forced `2SM` TMA:
  - scores `[0:4] = [103.0, 247.0, 0.006243024952709675, 0.005929129663854837]`
  - indices `[0:2] = [1, 9]`
- manual local fill:
  - scores `[0:4] = [0.0, 1.0, 1.0, 1.0]`
  - indices `[0:2] = [1, 9]`

This corrects the previous conclusion:

- the standalone distinct-page `2SM` TMA probe is not just alive
- it is also data-correct for the intended per-CTA page coords

Updated producer-side picture:

- same-page clustered multicast `2SM` producer: alive and data-correct
- distinct-page local `cta_group::1` producer: hangs
- distinct-page forced `2SM` producer: alive and data-correct
- manual local fill: alive and acts as the expected synthetic control

What this means now:

- the previous "distinct-page `2SM` path is only a liveness success" diagnosis should be considered superseded
- the standalone probe now shows a semantically correct way to feed two distinct pages through the clustered `2x1SM` producer contract
- the next high-value step is to fold this corrected distinct-page `2SM` producer back into the real internal clustered split128 path and resume the actual stage-2 epilogue-local consumer work from there

### Follow-up: the internal clustered `2SM` page-survivor entry now uses the corrected distinct-page producer and survives

After the standalone probe was corrected, I folded the same producer change back into the internal
`_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` entry.

Important context:

- this internal path is still the reduced probe-style `2SM` skeleton, not the final epilogue-local survivor kernel
- it still stops after the first one-shot `2SM` ownership sequence
- but it is the right place to check whether the corrected producer survives once it is back inside the real clustered split128 entrypoint

What changed in the kernel:

- inside `sm100_paged_mqa_page_survivor_core_impl(...)`'s `kUse2SmProbeSkeleton` branch
- the `page_coord` selection was changed from:
  - `kv_base * kNumPagesPerSplit`
- to:
  - `kv_base * kNumPagesPerSplit + local_page_owner`
- so CTA rank `0` and CTA rank `1` now fetch distinct per-split pages again under the `2SM` producer contract

I also kept the internal breadcrumb writes in this probe-style path so the first working cluster records:

- first loaded KV byte per CTA
- first loaded KV scale per CTA
- intended page coord per CTA

Observed result on the same synthetic one-request case:

- expected pages:
  - CTA `0`: `1`
  - CTA `1`: `9`
- expected first KV bytes:
  - `103`, `247`
- expected first KV scales:
  - `0.006243024952709675`, `0.005929129663854837`
- observed internal `2SM` page-survivor breadcrumb:
  - scores `[0:8] = [103.0, 247.0, 0.006243024952709675, 0.005929129663854837, -inf, -inf, -inf, 0.0]`
  - indices `[0:8] = [1, 9, -1, -1, -1, -1, -1, -7]`

Interpretation:

- the internal clustered split128 `2SM` entry now survives with the corrected distinct-page producer folded back in
- its producer-side breadcrumbs match the intended per-CTA page data exactly
- the `-7` sentinel simply means cluster `0` itself had no scheduled work on this metadata instance; a later working cluster produced the real breadcrumb

Focused public validation still passes:

- `3 passed, 5 deselected`

This is a meaningful bring-up milestone because the corrected distinct-page `2SM` producer is no longer only a standalone probe result.
It now survives again inside the internal clustered split128 entry that stage-2 development is actually branching from.

### Follow-up: first attempt to re-enable the real `2SM` consumer path still hits illegal memory access

With the corrected distinct-page producer folded back into the internal clustered split128 entry, I then tried the next obvious stage-2 step:

- stop routing `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)` through the probe-style skeleton
- re-enter the real `kUse2SmMma` math-consumer path
- let each CTA's first two warps own its local `PAGE_KV=64` page
- keep the existing page-local top-2 merge structure
- release the clustered TMEM empty barrier with `umma_arrive_2x1SM_sm0(...)`

Concretely, the attempted consumer bridge changed:

- `local_page_warp_idx` for `kUse2SmMma` from alternating `(warp_idx & 1)` to CTA-local `warp_idx`
- `local_token_idx` to CTA-local page offsets `warp_idx * 32 + lane`
- both CTAs' first two warps became active page consumers
- the internal clustered split128 entry was switched off the probe skeleton so it would use the real consumer path again

Observed result after rebuild:

- the internal `2SM` page-survivor entry launched
- then failed in `torch.cuda.synchronize()` with:
  - `CUDA error: an illegal memory access was encountered`
  - `EXIT:1`

This is a useful failure even though the patch was backed out:

- producer correctness was not the blocker anymore
- the next re-break point is inside the real clustered `2SM` consumer/release contract
- specifically, the first naive "two warps per CTA own one page and release TMEM with `umma_arrive_2x1SM_sm0`" mapping is still unsafe

I reverted only the entry selection back to the last known-good probe-style skeleton, keeping:

- the corrected distinct-page producer
- the internal breadcrumb plumbing
- the public clustered split128 baseline unchanged

After restoring the probe-style skeleton, the internal clustered split128 entry survives again and shows producer breadcrumbs, and focused public validation still passes:

- `3 passed, 5 deselected`

What this means for the next stage-2 attempt:

- the remaining work is now clearly consumer-side
- but it is **not** safe to jump straight from the probe skeleton to "both CTAs consume locally with the old merge path"
- the next live consumer attempt needs a narrower bridge:
  - reintroduce TMEM consume/release first
  - then reintroduce page-local reduction
  - instead of changing consumer participation and page reduction ownership in one step

### Follow-up: even the narrower math-consumer bridge still re-breaks the internal `2SM` entry

I then implemented exactly that narrower bridge inside
`sm100_paged_mqa_page_survivor_core_impl(...)`:

- keep the corrected distinct-page `2SM` producer
- keep the real `2SM` MMA issue path
- keep the probe skeleton disabled
- but do **not** reintroduce any TMEM loads or page-local top-2 reduction yet
- instead, let only leader-CTA math warp `0`:
  - wait on `full_tmem`
  - immediately release `empty_tmem` with `umma_arrive_2x1SM_sm0(...)`
  - write internal breadcrumb sentinels

This new bridge path existed only as an internal debug mode. It was meant to answer a narrower question:

- "can the real internal clustered split128 entry survive once TMEM consume/release moves onto the math side, even before any page-local reducer logic is back?"

Observed result after rebuild:

- async run on `_C.fp8_paged_mqa_clustered_split128_2sm_page_survivor(...)`:
  - fails in `torch.cuda.synchronize()`
  - `CUDA error: unspecified launch failure`
  - `EXIT:1`
- launch-blocking run:
  - prints `before api`
  - then the API call itself fails with:
    - `CUDA_ERROR_LAUNCH_FAILED`
  - `EXIT:1`

This is another useful narrowing:

- the remaining blocker is still consumer-side
- and it appears **earlier** than TMEM load addressing or page-local reduction arithmetic
- simply moving the `full_tmem.wait / empty_tmem release` handshake onto the math side is already enough to re-break the internal clustered entry

So the current evidence now says:

- producer-only probe skeleton: survives
- probe skeleton plus dedicated non-math TMEM consumer warp: survives
- real internal entry plus naive page-local consumer mapping: illegal memory access
- real internal entry plus narrower math-side `full_tmem.wait / empty_tmem release` bridge only: launch failure

I reverted the internal entry selection back to the last known-good probe-style skeleton again after this try.
That keeps:

- the corrected distinct-page `2SM` producer
- the breadcrumb plumbing
- the public clustered split128 baseline

Focused public validation still passes:

- `3 passed, 5 deselected`

Practical implication:

- the next bridge cannot just "move TMEM consume/release onto math warp 0"
- it needs to match more of the real CUTLASS/CUTE `2SM` consumer role partitioning than this minimal hand-rolled bridge did

## Next concrete stage-2 redesign shape

Given the current evidence, the redesign should now proceed on two explicitly separated tracks.

### Track A: producer correctness

This track exists because we still do **not** have a final producer that is both:

- alive under the clustered `2x1SM` contract
- and semantically correct for two distinct KV pages

Current status of producer options:

- same-page clustered multicast `2SM` producer:
  - alive
  - data-correct
  - not enough for the final kernel because it does not represent two distinct pages
- distinct-page local `cta_group::1` producer:
  - semantically intended
  - hangs
- distinct-page forced `2SM` producer:
  - alive
  - data-incorrect

So the immediate producer goal is now:

1. keep the known-good clustered `2SM` barrier/TMEM skeleton
2. find the legal way to make the KV producer deliver two distinct pages into that skeleton
3. validate it with the same byte/scale fingerprint probe before trusting any survivor result

Until that validation exists, any "working" distinct-page `2SM` path should be treated as a false friend.

### Track B: epilogue-local consumer rewrite

This track can still move forward, but only with an honest bring-up target:

- use the proven `2SM` ownership skeleton
- use same-page clustered multicast or manual distinct-page fill as consumer bring-up modes
- do **not** claim end-to-end correctness for the final kernel until Track A is solved

The actual consumer-side stage-2 target should be:

- `split_kv = 128`
- `cluster_dim = 2`
- one cluster owns one split
- one CTA-sized page owner per `PAGE_KV = 64`
- no split-wide `(row, warp) -> top2 pair` scratch
- no page-team barrier whose only purpose is shared reducer visibility
- exact page-local top-2 maintained online while draining TMEM accumulators

Concretely, the first real consumer implementation checkpoint should be:

1. keep the current clustered scheduler/output contract unchanged
2. keep the proven `2SM` Q / KV / TMEM producer-consumer skeleton unchanged
3. replace the current try-38-style reducer only inside the leader-CTA consumer path
4. maintain per-row page-top2 in registers for the page owner while consuming one page's rows
5. write survivors directly once per page, per split
6. avoid any cross-warp merge that recreates the old split-wide scratch/barrier pattern

That means the next live kernel attempt should **not** be "another local top-2 tweak." It should be:

- a page-owned epilogue-local reducer on top of the already-proven `2SM` ownership skeleton
- while producer correctness is validated independently with the standalone fingerprint probe

## Practical Handoff Notes

- treat this as a DeepGEMM kernel project now, not a vLLM integration project
- keep the stage-1 tests and benchmark stable while iterating kernel internals
- do not broaden the support matrix until the kernel becomes competitive
- fixed-grid page mode is the correct first target for the next fusion pass

## Latest 2SM consumer bring-up notes

### Public baseline re-lock

While wiring the next internal `2SM` consumer probe, the focused public clustered path temporarily regressed because one `sm100_paged_mqa_page_survivor_core_impl(...)` instantiation was missing the new trailing boolean template argument.

That caused the plain clustered `split128` path to instantiate as if:

- `kUse2SmEpilogueLocalProbe == true`
- `kClusterDim == 1`

which then tripped the static asserts for clustered ownership.

That regression is now fixed.

Focused public validation is back to:

- `3 passed, 5 deselected`

with:

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=2 \
  /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v
```

### New internal probe: `2sm_epilogue_local_probe`

I added a new internal-only entrypoint:

- `_C.fp8_paged_mqa_clustered_split128_2sm_epilogue_local_probe(...)`

Files touched for this probe:

- `deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh`
- `csrc/jit_kernels/impls/sm100_mqa_logits.hpp`
- `csrc/apis/attention.hpp`

Intent of this probe:

- keep the real clustered `2SM` producer + MMA issue path from `sm100_paged_mqa_page_survivor_core_impl(...)`
- replace the full survivor math path with a much narrower epilogue-local consumer bring-up branch
- first prove that a leader-side consumer warp can re-enter `full_tmem.wait(...)` and release `empty_tmem` inside the real core path
- only after that, add actual TMEM loads and page-local top-2

### What was tried

#### Try A: leader-side epilogue-local wait + TMEM sample + leader `empty_tmem.arrive(0u)`

The first version of the new probe did:

- real clustered `2SM` Q/KV producer path
- real clustered `2SM` MMA issue path
- leader CTA consumer branch in the core math path
- `full_tmem.wait(...)`
- a tiny TMEM sample breadcrumb
- leader `empty_tmem.arrive(0u)`

Observed result:

- `CUDA error: unspecified launch failure`

#### Try B: narrow further to breadcrumb-only after `full_tmem.wait(...)`

To check whether the fault came from the TMEM read itself, I removed the TMEM load and kept only:

- leader CTA consumer branch
- `full_tmem.wait(...)`
- a shared breadcrumb write
- leader `empty_tmem.arrive(0u)`

Observed result:

- still `CUDA error: unspecified launch failure`

### Current interpretation

This is the important new narrowing:

- the failure in the real core path happens **before** any TMEM load is required
- it also happens without `umma_arrive_2x1SM_sm0(empty_tmem)`
- so the current blocker is not just "TMEM read shape" and not just the earlier `sm0` release primitive

What this strongly suggests:

- the standalone `2SM` contract probe and the real `sm100_paged_mqa_page_survivor_core_impl(...)` math-branch consumer still do not match the same role/barrier contract
- re-entering `full_tmem.wait(...)` from the core math branch is itself already illegal under the current role partition

### Best next narrowing

The next comparison should be between:

- working standalone `sm100_paged_mqa_clustered_2sm_contract_probe(...)`
- failing internal `_C.fp8_paged_mqa_clustered_split128_2sm_epilogue_local_probe(...)`

Focus specifically on:

1. which warp owns the consumer-side `full_tmem.wait(...)`
2. whether the working standalone probe avoids some surrounding pipeline state that the core math branch still advances
3. whether the core path needs a separate epilogue-specialized warp role, instead of trying to reuse the existing math branch as the consumer shell
4. whether some producer-side `empty_q` / `empty_kv` / `tmem_pipeline.advance(...)` participation in the core path is already incompatible with the narrower consumer arrival count

### Follow-up narrowing: specialized consumer warp

I then tried the next obvious role-partition fix: stop reusing the math branch as the consumer shell and move the internal probe onto the existing specialized warp slot (`kSpecWarpStart + 3`).

Important implementation intent:

- keep the real clustered `2SM` Q producer
- keep the real clustered `2SM` KV producer
- keep the real clustered `2SM` MMA issue warp
- let math warps stop before TMEM consume
- let specialized warp `kSpecWarpStart + 3` own the consumer-side probe

#### Try C: specialized warp role, math path stripped down to operand-side barrier participation

What changed:

- math warps no longer attempted `full_tmem.wait(...)`
- a specialized warp branch in `sm100_paged_mqa_page_survivor_core_impl(...)` became the only internal `2sm_epilogue_local_probe` consumer shell

Observed result:

- still `CUDA error: unspecified launch failure`

#### Try D: specialized warp breadcrumb-only shell, no TMEM wait and no empty-TMEM release

To narrow further, I removed the specialized consumer-side `full_tmem.wait(...)` and `empty_tmem.arrive(...)` entirely.

The specialized warp branch then did only:

- scheduler-aligned iteration
- trivial breadcrumb writes to survivor scratch

Observed result:

- still `CUDA error: unspecified launch failure`

### Updated interpretation

This adds one more strong negative result:

- the failure is not specific to the math branch being the consumer shell
- the failure is not specific to `full_tmem.wait(...)`
- the failure is not specific to `empty_tmem` release

What is left is a higher-level contract mismatch:

- simply re-partitioning the real core path around a separate epilogue-specialized consumer role is already enough to make the kernel fail
- so the next useful comparison is no longer "which wait/release primitive is wrong", but "what surrounding pipeline invariants the standalone contract probe avoids and the real core path still assumes"

Practical implication:

- the next redesign pass should compare the standalone `sm100_paged_mqa_clustered_2sm_contract_probe(...)` and the real `sm100_paged_mqa_page_survivor_core_impl(...)` at the level of entire role topology and pipeline progression, not just single barrier calls

### Core-topology standalone contract probe

I added another internal probe to answer a more specific question:

- does the failure come from the real survivor-core pipeline progression
- or does it already happen as soon as we adopt the survivor core's `256-thread` topology

New internal entrypoint:

- `_C.fp8_paged_mqa_clustered_split128_2sm_core_topology_contract_probe(...)`

Files touched:

- `deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh`
- `csrc/jit_kernels/impls/sm100_mqa_logits.hpp`
- `csrc/apis/attention.hpp`

What this probe does:

- launch with the same thread topology as the survivor core path
  - `128` math threads
  - `128` specialized threads
- keep math warps effectively idle
- shift the known-good standalone `2SM` contract-probe roles onto the survivor-core specialized warp slots
  - producer on `kSpecWarpStart`
  - alloc/MMA issue on `kSpecWarpStart + 1`
  - TMEM consumer on `kSpecWarpStart + 2`
  - init on `kSpecWarpStart + 3`
- keep the standalone-style Q load, distinct-page KV load, MMA issue, `full_tmem.wait(...)`, and `empty_tmem.arrive(0u)` contract

Observed result:

- this probe survives
- producer fingerprints are correct
- consumer breadcrumbs are also correct

Latest sample output:

```python
scores[0, 0, :8]  = [103.0, 247.0, 0.006243024952709675, 0.005929129663854837, 1.0, 2.0, 3.0, -inf]
indices[0, 0, :8] = [1, 9, -1, -1, -1, -1, -1, -1]
```

Interpretation:

- slots `[0:4]` still show distinct-page producer fingerprints
- slots `[4:7] = [1.0, 2.0, 3.0]` mean the specialized consumer warp reached:
  - pre-wait breadcrumb
  - post-`full_tmem.wait(...)`
  - post-`empty_tmem.arrive(0u)`

This is the strongest narrowing so far:

- the survivor core's `256-thread` topology is **not** the root problem by itself
- a standalone-style role partition still survives when transplanted onto that topology
- the real blocker is therefore inside `sm100_paged_mqa_page_survivor_core_impl(...)` pipeline progression / role coupling, not just thread count, cluster shape, or specialized warp placement

Practical implication for the next redesign:

- stop asking "can a specialized consumer warp survive in the survivor topology?"
- that answer is now yes
- the next question is: which exact survivor-core pipeline state or barrier contract becomes invalid once the full core producer/math machinery is active

### Idle math operand-loop probe

I added one more incremental probe on top of the surviving core-topology contract probe:

- `_C.fp8_paged_mqa_clustered_split128_2sm_core_topology_idle_math_contract_probe(...)`

Intent:

- keep the surviving standalone-style specialized producer / MMA / consumer role partition unchanged
- add back only the survivor-core-style math-thread operand participation
  - math threads wait on `full_q`
  - math threads wait on `full_kv`
  - math threads arrive on `empty_kv`
  - math threads arrive on `empty_q`
- still keep math threads away from TMEM consume and away from survivor reduction

Observed result:

- the probe hangs

Practical repro form:

```bash
timeout 10s bash -lc 'PYTHONPATH=. CUDA_VISIBLE_DEVICES=2 ... fp8_paged_mqa_clustered_split128_2sm_core_topology_idle_math_contract_probe(...) ...'
```

Observed exit:

- `EXIT:124`

### Updated narrowing after the idle-math probe

This is another strong step:

- standalone-style specialized `2SM` producer/MMA/consumer roles survive on the survivor topology
- but adding back only the math-thread operand-side barrier participation is already enough to deadlock

So the problem is now much more specific than before:

- the root issue is very likely in the survivor-core math-side barrier contract
- especially the interaction around:
  - `full_q`
  - `full_kv`
  - `empty_q`
  - `empty_kv`
- and not in:
  - thread-count topology alone
  - specialized consumer warp placement alone
  - `full_tmem.wait(...)` alone
  - `empty_tmem` release alone

Best next step:

- diff the survivor-core math branch against this idle-math probe
- start from the minimal operand loop that hangs
- then peel apart which of the four operand-side barrier participations is the first one that causes the deadlock

### Single-participation operand probe

I split the idle-math probe into a configurable internal probe:

- `_C.fp8_paged_mqa_clustered_split128_2sm_core_topology_math_barrier_probe(...)`

with four independent booleans:

- `use_math_full_q_wait`
- `use_math_full_kv_wait`
- `use_math_empty_kv_arrive`
- `use_math_empty_q_arrive`

This keeps the surviving standalone-style specialized producer/MMA/consumer shell fixed and toggles math-thread operand participation one piece at a time.

#### Results

`full_q.wait` only:

- hangs
- `timeout 12s ...`
- `EXIT:124`

`full_kv.wait` only:

- hangs
- `timeout 12s ...`
- `EXIT:124`

`empty_kv.arrive` only:

- survives
- sample:

```python
scores[0, 0, :8]  = [103.0, 247.0, 0.006243024952709675, 0.005929129663854837, 1.0, 2.0, 3.0, 4.0]
indices[0, 0, :8] = [1, 9, -1, -1, -1, -1, -1, -1]
```

`empty_q.arrive` only:

- survives
- sample:

```python
scores[0, 0, :8]  = [103.0, 247.0, 0.006243024952709675, 0.005929129663854837, 1.0, 2.0, 3.0, 8.0]
indices[0, 0, :8] = [1, 9, -1, -1, -1, -1, -1, -1]
```

### Updated interpretation

This is the cleanest barrier-side narrowing so far:

- math-thread `empty_kv.arrive` by itself is not the problem
- math-thread `empty_q.arrive` by itself is not the problem
- math-thread `full_q.wait` alone is enough to deadlock
- math-thread `full_kv.wait` alone is enough to deadlock

So the first bad re-entry is now much more specific:

- the deadlock is tied to math-thread participation in the operand **full-barrier waits**
- not to the operand **empty-barrier arrives**

That strongly points at a mismatch between:

- how the standalone-style specialized shell makes Q/KV operands visible
- and how the survivor-core math path expects those `full_q` / `full_kv` barriers to be consumed

Best next step now:

- isolate whether the problem is:
  - `full_q.wait` role ownership itself
  - `full_kv.wait` role ownership itself
  - or the fact that math warps are trying to consume producer barriers that were never intended for this minimal shell

### Leader-only full-wait ownership probe

I extended the configurable math-barrier probe with:

- `use_leader_cta_math_only`

This keeps the same single-participation probe but limits math-thread participation to CTA rank `0` only.

#### Results

`full_q.wait`:

- all-CTA math participation:
  - hangs
  - `EXIT:124`
- leader-CTA-only math participation:
  - survives
  - sample:

```python
scores[0, 0, :8]  = [103.0, 247.0, 0.006243024952709675, 0.005929129663854837, 1.0, 2.0, 3.0, 1.0]
indices[0, 0, :8] = [1, 9, -1, -1, -1, -1, -1, -1]
```

`full_kv.wait`:

- all-CTA math participation:
  - hangs
  - `EXIT:124`
- leader-CTA-only math participation:
  - survives
  - sample:

```python
scores[0, 0, :8]  = [103.0, 247.0, 0.006243024952709675, 0.005929129663854837, 1.0, 2.0, 3.0, 2.0]
indices[0, 0, :8] = [1, 9, -1, -1, -1, -1, -1, -1]
```

### Updated interpretation

This is now very specific:

- leader-CTA math-thread `full_q.wait` is legal in this minimal shell
- leader-CTA math-thread `full_kv.wait` is legal in this minimal shell
- the deadlock appears when the follower CTA math threads also participate in those full-barrier waits

So the bug is no longer "math threads cannot wait on full operand barriers" in general.

The bug is much narrower:

- follower-CTA math-thread participation in `full_q.wait`
- and follower-CTA math-thread participation in `full_kv.wait`

is what breaks the minimal survivor-style `2SM` shell.

This strongly suggests the eventual fix direction:

- treat operand full-barrier consumption as leader-CTA-only for the `2SM` survivor math path
- or otherwise mirror exactly whatever contract CUTLASS/CUTE expects for follower CTA barrier participation, rather than assuming both CTAs should wait symmetrically

### Follow-up: leader-only operand waits inside the real `2sm_epilogue_local_probe`

I then patched the real internal `2sm_epilogue_local_probe` path in
`sm100_paged_mqa_page_survivor_core_impl(...)` so that the probe-only math path uses:

- leader-CTA-only `full_q.wait(...)`
- leader-CTA-only `full_kv.wait(...)`
- unchanged producer participation on both CTAs
- the same specialized-warp `full_tmem.wait(...) -> empty_tmem.arrive(0u)` breadcrumb shell as before

The first version of that patch did not compile because I accidentally mixed runtime
`is_leader_cta` into `if constexpr (...)`.

That was fixed by keeping the probe gate compile-time and moving the CTA-owner test back to a
normal runtime `if (is_leader_cta)`.

#### Result

Focused public slice still passes:

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=2 /home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_clustered_split128_metadata or paged_mqa_clustered_split128_page_survivor or paged_mqa_page_survivor' -v
```

Observed result:

- `3 passed, 5 deselected`

Direct probe result with a synthetic clustered split128 case:

```bash
timeout 20s bash -lc 'PYTHONPATH=. CUDA_VISIBLE_DEVICES=2 ... fp8_paged_mqa_clustered_split128_2sm_epilogue_local_probe(...) ...'
```

Observed result:

- still fails with `CUDA error: unspecified launch failure`
- timed wrapper exits `EXIT:1`

#### Updated interpretation

This is a useful negative result:

- the follower-CTA operand full-wait issue was real
- but fixing just that in the real epilogue-local probe is **not** sufficient
- the remaining failure is now somewhere deeper in the real clustered survivor shell

So the next narrowing should stop trying to patch the old math branch incrementally and instead
switch to an explicit owner-only stage-2 shell:

- leader CTA owns operand full-barrier waits
- leader-side page-owner warps own TMEM consume and page-local survivor state
- follower CTA does only the minimal producer / MMA-side participation required by the 2SM contract
- the cross-CTA exchange is reduced to the smallest exact page-half handoff needed for final page top-2

### New owner-only math-consumer probe in the surviving core-topology shell

To test that direction directly, I extended the surviving configurable internal probe:

- `_C.fp8_paged_mqa_clustered_split128_2sm_core_topology_math_barrier_probe(...)`

with one more internal-only toggle:

- `use_math_tmem_consumer`

When enabled, the probe stops using the specialized consumer warp and instead lets:

- leader CTA
- math warp `0`

own the narrow epilogue shell:

- `full_q.wait(...)`
- `full_kv.wait(...)`
- `full_tmem.wait(...)`
- `empty_tmem.arrive(0u)`

while follower CTA math warps stay out of the operand waits and there are no math-side
`empty_kv` / `empty_q` arrivals in this mode.

#### Result

Direct synthetic probe:

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=2 ... \
  _C.fp8_paged_mqa_clustered_split128_2sm_core_topology_math_barrier_probe(
      ...,
      use_math_full_q_wait=True,
      use_math_full_kv_wait=True,
      use_math_empty_kv_arrive=False,
      use_math_empty_q_arrive=False,
      use_math_tmem_consumer=True,
      use_leader_cta_math_only=True,
  )
```

Observed sample:

```python
scores[0, 0, :8]  = [111.0, 95.0, 0.006591797340661287, 0.00676618330180645, 1.0, 3.0, 4.0, 8.0]
indices[0, 0, :8] = [20, 78, -1, -1, -1, -1, -1, -1]
```

Meaning of the breadcrumbs in this mode:

- `[0:4]` still show the distinct-page producer fingerprints
- `4.0` means the owner math warp entered the mode
- `3.0` means owner math warp completed leader-only operand waits
- `4.0` means owner math warp passed `full_tmem.wait(...)`
- `8.0` means owner math warp completed `empty_tmem.arrive(0u)`

Focused public slice still passes after this change:

- `3 passed, 5 deselected`

#### Updated interpretation

This is the strongest positive stage-2 signal so far:

- a leader-only math warp can own the full operand-wait plus TMEM wait/release contract
- that survives inside the real clustered survivor core topology
- the old failure is therefore not "math warp cannot be the consumer"

What still fails is specifically the old incremental reuse of the real survivor math branch.

That sharpens the redesign target:

- do not keep patching the old split-wide math branch into shape
- build the stage-2 path around an explicit owner-only math/page warp contract
- then add real TMEM loads and page-local top-2 on top of this surviving owner-only shell

### Follow-up: owner-only math TMEM load sample

I then extended the same internal probe one step further with:

- `use_math_tmem_load_sample`

In this mode:

- leader CTA math warps enter the owner-only math consumer shell
- they perform the same leader-only operand waits
- they wait on `full_tmem`
- then take a minimal TMEM load sample before warp `0` performs `empty_tmem.arrive(0u)`

Command shape was the same synthetic clustered split128 probe, with:

- `use_math_full_q_wait=True`
- `use_math_full_kv_wait=True`
- `use_math_empty_kv_arrive=False`
- `use_math_empty_q_arrive=False`
- `use_math_tmem_consumer=True`
- `use_math_tmem_load_sample=True`
- `use_leader_cta_math_only=True`

Observed sample:

```python
scores[0, 0, :8]  = [111.0, 95.0, 0.006591797340661287, 0.00676618330180645, 755.3359375, 3.0, 755.3359375, 8.0]
indices[0, 0, :8] = [20, 78, -1, -1, -1, -1, -1, -1]
```

Interpretation:

- the owner-only math shell still survives with an actual TMEM load sample
- at least leader math warp `2` can execute the same load path without crashing
- but the current minimal sample does **not** yet prove distinct half-page ownership:
  - warp `0` sample and warp `2` sample were identical in this run
  - so the surviving shell is real, but the exact TMEM row/warp mapping still needs a sharper probe

Updated next step:

- build the first real owner-only page-half reducer on top of this shell
- but keep an explicit check on whether leader warps can access distinct 32-token half-page state, rather than assuming the old CTA-local mapping carries over unchanged

### Sharper owner-warp TMEM mapping sample

I then tightened the same probe so each leader math warp samples a different TMEM row base:

- warp `0` samples TMEM addr `0`
- warp `1` samples TMEM addr `8`
- warp `2` samples TMEM addr `16`
- warp `3` samples TMEM addr `24`

The probe still used:

- `use_math_full_q_wait=True`
- `use_math_full_kv_wait=True`
- `use_math_empty_kv_arrive=False`
- `use_math_empty_q_arrive=False`
- `use_math_tmem_consumer=True`
- `use_math_tmem_load_sample=True`
- `use_leader_cta_math_only=True`

Observed sample:

```python
scores[0, 0, :12]  = [
    111.0,
    95.0,
    0.006591797340661287,
    0.00676618330180645,
    1.0,
    3.0,
    -inf,
    8.0,
    755.3359375,
    -270.458984375,
    -1148.4453125,
    870.5234375,
]
indices[0, 0, :12] = [20, 78, -1, -1, -1, -1, -1, -1, 0, 8, 16, 24]
```

Interpretation:

- the owner-only math shell still survives
- different leader math warps can in fact observe different TMEM row bases
- so the surviving owner-only shell is not collapsing all leader math warps onto the same TMEM sample

This is not yet the full proof of exact page-half ownership, but it is strong enough to justify the next step:

- start building the real owner-only page-half reducer on top of this shell
- use warp-local register top-2 on the leader CTA math warps
- keep the sibling half-page handoff minimal and explicit

### First real owner-only half-page reducer in the core-topology shell

I then replaced the pure TMEM sampling path with the first actual owner-only reducer step:

- leader CTA only
- math warps `0` and `1`
- row-0 TMEM consume
- local KV scale application from the leader-owned page
- warp-local top-2 over each 32-token half-page
- exact merge of those two half-page top-2 pairs into a page-local top-2

This is still an internal probe, not the public survivor kernel, but it is the first probe that
does real owner-only survivor reduction rather than just barrier or TMEM-load breadcrumbs.

Command shape:

- `use_math_full_q_wait=True`
- `use_math_full_kv_wait=True`
- `use_math_empty_kv_arrive=False`
- `use_math_empty_q_arrive=False`
- `use_math_tmem_consumer=True`
- `use_math_tmem_load_sample=False`
- `use_math_half_page_reducer=True`
- `use_leader_cta_math_only=True`

Observed sample:

```python
scores[0, 0, :16] = [
    111.0,
    95.0,
    0.006591797340661287,
    0.00676618330180645,
    1.0,
    3.0,
    5.93280553817749,
    8.0,
    5.93280553817749,
    5.404523849487305,
    5.718636512756348,
    5.109945774078369,
    5.93280553817749,
    5.718636512756348,
    -inf,
    -inf,
]
indices[0, 0, :16] = [20, 78, -1, -1, -1, -1, -1, -1, 14, 0, 38, 34, 14, 38, -1, -1]
```

Interpretation:

- slots `8:10` are the owner warp `0` half-page top-2
- slots `10:12` are the owner warp `1` half-page top-2
- slots `12:14` are the merged page-local top-2 for leader page `0`
- the merged result is exact with respect to those two already-sorted half-page pairs

This is the first concrete proof that the stage-2 design can do:

- owner-only operand waits
- owner-only TMEM consume
- owner-only warp-local half-page reduction
- owner-only exact page merge

inside the surviving clustered `2SM` shell.

What remains unproven is the full split-wide version:

- extend the same contract from leader page `0` to both clustered pages
- handle all Q rows, not just the current row-0 probe slice
- replace the old split-wide reducer/writeback path in the internal `2SM` survivor kernel

### Follow-up: all-rows owner-only reducer first exposed a missing weight-load bug, then survived after fixing it

I then extended the same `use_math_half_page_reducer=True` probe from row `0` only to all
`BLOCK_Q` rows.

The first rebuild/run did **not** produce a meaningful all-row result. The output looked like:

```python
scores[0, 0, :32] = [
    111.0, 95.0, 0.006591797340661287, 0.00676618330180645,
    1.0, 3.0, 0.0, 8.0,
    0.0, 0.0, 0.0, 0.0,
    -inf, -inf, -inf, -inf,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
]
indices[0, 0, :32] = [
    20, 78, -1, -1, -1, -1, -1, -1,
    0, 1, 32, 33,
    -1, -1, -1, -1,
    0, 1, 0, 1, 0, 1, 0, 1,
    0, 1, 0, 1, 0, 1, 0, 1,
]
```

That failure turned out to be a real bug in the standalone core-topology probe itself:

- the owner-only reducer path had been updated to read `smem.smem_weights[0]`
- but the standalone probe producer still only TMA-loaded `Q`
- so the all-row reducer was reading uninitialized shared-memory weights

I fixed that by making the probe producer also TMA-load `weights` and by increasing the
`full_q` expected byte count accordingly.

After that fix, the same all-rows owner-only reducer probe survives and produces nontrivial
per-row outputs:

```python
scores[0, 0, :32] = [
    111.0,
    95.0,
    0.006591797340661287,
    0.00676618330180645,
    1.0,
    3.0,
    18.707313537597656,
    8.0,
    17.29010581970215,
    14.94674301147461,
    18.707313537597656,
    18.703283309936523,
    -inf,
    -inf,
    -inf,
    -inf,
    18.707313537597656,
    18.703283309936523,
    22.546749114990234,
    17.554649353027344,
    56.04013442993164,
    39.428192138671875,
    34.02412796020508,
    33.8800048828125,
    55.75445556640625,
    54.500816345214844,
    45.721214294433594,
    42.25878143310547,
    52.97743606567383,
    49.321815490722656,
    20.419816970825195,
    19.256343841552734,
]
indices[0, 0, :32] = [
    20, 78, -1, -1, -1, -1, -1, -1,
    15, 16, 45, 54,
    -1, -1, -1, -1,
    45, 54, 59, 1, 17, 11, 46, 29,
    60, 56, 1, 40, 9, 8, 5, 41,
]
```

Interpretation:

- row-0 debug partials and merged owner-page top-2 are still alive
- the all-row extension is now producing distinct nontrivial merged top-2 pairs
- the previous zero-output run should be considered superseded; it was caused by the missing
  probe-side weight load, not by the owner-only reducer contract itself

Focused public validation still passes after this fix:

- `3 passed, 5 deselected`

This is a useful narrowing result because it means the current owner-only reducer scaffold is
now at least valid for:

- real TMEM consume
- real weight application
- all-row half-page reduction
- all-row exact merge inside the surviving clustered `2SM` shell

The next redesign step should therefore move back toward the real internal `2SM`
epilogue-local path, rather than spending more time on standalone probe hygiene.
