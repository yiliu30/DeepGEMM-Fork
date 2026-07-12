# Paged MQA Page Survivor Handoff

## Scope of This Handoff


This handoff is for continuing development inside `DeepGEMM`, not inside `vllm`.

For the broader background and mental model, see `docs/paged_mqa_page_survivor_background.md`.

Current state:

- the stage-1 fused page-survivor artifact exists here
- it is tested for fixed-grid page mode
- it has a benchmark harness
- it is not yet a performance win on long single-request prefill
- a first post-stage-1 reducer rewrite landed locally and improved the long single-request case substantially, but it is still far from dense QK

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

## Exact Stage-1 Parameters

- `page_kv = 64`
- `split_kv = 256`
- `splits_per_chunk = 16`
- `chunk_kv = 4096`
- `survivors_per_page = 2`
- `survivors_per_chunk = 128`

These are hard-coded assumptions in the current runtime path.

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

### Updated Diagnosis

The first reducer rewrite proved that split-wide shared-memory score materialization was a large cost, but the remaining gap is not mainly caused by barrier scope.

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

## Recommended Commands For Next Iteration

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

## Practical Handoff Notes

- treat this as a DeepGEMM kernel project now, not a vLLM integration project
- keep the stage-1 tests and benchmark stable while iterating kernel internals
- do not broaden the support matrix until the kernel becomes competitive
- fixed-grid page mode is the correct first target for the next fusion pass
