# Paged MQA Page Survivor Handoff

## Scope of This Handoff


This handoff is for continuing development inside `DeepGEMM`, not inside `vllm`.

For the broader background and mental model, see `docs/paged_mqa_page_survivor_background.md`.

Current state:

- the stage-1 fused page-survivor artifact exists here
- it is tested for fixed-grid page mode
- it has a benchmark harness
- it is not yet a performance win on long single-request prefill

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

The current implementation still pays too much reducer overhead:

- scalar token scores are materialized into shared memory for all 256 split positions
- math threads synchronize with named barriers around the reducer
- each 64-token page is rescanned from shared memory to pick top-2

That keeps the QK core structure, but it does not preserve dense-kernel-class throughput.

## Recommended Next Step

The next kernel should fuse survivor maintenance into the QK epilogue instead of treating it as a post-pass reducer.

Desired properties:

- keep page-local state online while accumulators are still hot
- avoid split-wide shared-memory score materialization
- avoid barrier-heavy reducer structure
- emit only survivor slots, not dense logits

The mental target is:

- same DeepGEMM tiled QK engine
- different epilogue contract
- page-local top-2 state update per token or per small tile

## Concrete Stage-2 Work Plan

1. Define the epilogue-local survivor state layout.
   - likely per row, per page: `(best0_score, best0_idx, best1_score, best1_idx)`

2. Decide where the state lives during compute.
   - registers first if possible
   - only spill compact survivor state, not all token scores

3. Replace the split-wide shared-memory reducer.
   - remove `split_scores_smem`
   - remove `split_indices_smem`
   - remove the named-barrier-based page rescans if possible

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
