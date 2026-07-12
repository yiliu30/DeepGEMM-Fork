# Paged MQA Page Survivor Stage 1

## Goal

This document describes the current DeepGEMM-only stage-1 implementation of a fused paged MQA page-survivor path for long-context prefill indexing.

For the broader motivation, terminology, and hardware/dataflow background, see `docs/paged_mqa_page_survivor_background.md`.

The immediate goal is not end-to-end vLLM integration. The goal is to answer a narrower kernel question:

- can we preserve the DeepGEMM tiled QK path
- avoid materializing the full `[rows, context]` logits tensor
- emit a small page-local survivor set online
- then recover exact final top-k with an external merge

Stage 1 implements the smallest useful version of that idea so we can measure accuracy and performance before building a tighter epilogue-style fusion.

## Problem

The dense paged MQA logits kernel computes a weighted-ReLU QK score for every valid KV token and writes the full logits matrix. That keeps the tensor-core path fast, but it also means:

- output traffic scales with full context length
- downstream top-k must read a large logits tensor
- memory pressure grows with long prefill

Funnel-style top-k suggests keeping only a small survivor pool while scanning KV. For page mode, the natural unit is a KV page.

## Stage-1 Contract

This path is intentionally narrow:

- architecture: `SM100` only
- data type: FP8 Q and FP8 KV only
- mode: paged MQA only
- context layout: 2D fixed-grid `context_lens` only
- varlen: not supported in stage 1
- page size: `page_kv = 64`
- split size: `split_kv = 256`
- chunk size: `chunk_splits = 16`
- chunk KV span: `4096` tokens
- survivors: `2` per page
- chunk survivor count: `16 * (256 / 64) * 2 = 128`
- final top-k: exact external merge over chunk survivors

So for each row and each 4096-token chunk, the kernel emits exactly 128 survivor slots.

## Mental Model

The kernel keeps the existing DeepGEMM paged MQA structure:

- specialized warps issue TMA loads for Q, weights, and paged KV
- tensor-core math warpgroups compute QK tiles in TMEM
- math warps reduce per-token head scores into one scalar logit per KV token

The stage-1 fusion point is after the scalar row-token score already exists for each token in a split:

1. compute one scalar score per KV token in the current 256-token split
2. keep those 256 scores and indices in shared memory
3. reduce each 64-token page to top-2 survivors
4. write survivors directly to `[row, chunk, slot]`
5. never materialize the dense `[row, context]` logits matrix

This preserves the tiled QK compute path, but the survivor reducer is still relatively crude and expensive.

## What Landed

### New API surface

- `deep_gemm.fp8_paged_mqa_page_survivor(...)`
- `deep_gemm.reference_page_survivors_from_logits(...)`
- `deep_gemm.merge_chunk_survivors_exact(...)`

### Kernel/runtime pieces

- paged scheduler can clamp single-Q-block work to chunk boundaries
- new SM100 fused page-survivor kernel writes survivor scores and indices
- host runtime allocates the extra shared-memory reducer scratch
- public C++ binding allocates `[rows, num_chunks, 128]` outputs

### Test and benchmark coverage

- functional stage-1 page-survivor test
- exact dense-reference page-survivor checker
- benchmark script for dense vs fused survivor path
- optional replay on vLLM trace chunks

## File Map

Primary implementation files:

- `deep_gemm/include/deep_gemm/impls/sm100_mqa_logits.cuh`
- `deep_gemm/include/deep_gemm/scheduler/sm100_paged_mqa_logits.cuh`
- `csrc/jit_kernels/impls/sm100_mqa_logits.hpp`
- `csrc/apis/attention.hpp`
- `deep_gemm/attention_survivor.py`
- `tests/test_attention.py`
- `scripts/bench_paged_mqa_page_survivor.py`

## Validation Run

The following checks were run from this repo using the vLLM virtualenv Python:

```bash
/home/yiliu7/workspace/vllm/.venv/bin/python -m py_compile \
  deep_gemm/attention_survivor.py \
  tests/test_attention.py \
  scripts/bench_paged_mqa_page_survivor.py

/home/yiliu7/workspace/vllm/.venv/bin/python -m pytest \
  tests/test_attention.py \
  -k 'paged_mqa_survivor_prototype or paged_mqa_page_survivor' -v

/home/yiliu7/workspace/vllm/.venv/bin/python \
  scripts/bench_paged_mqa_page_survivor.py \
  --iters 5 \
  --warmup 2 \
  --topk 128 \
  --trace-path /home/yiliu7/workspace/vllm/prefill_obs_native_32k500.pid81791.pt \
  --trace-limit 2
```

Observed test result:

- `2 passed, 4 deselected`

## Benchmark Snapshot

Measured results from the benchmark above:

| Case | Dense kernel | Survivor kernel | Dense e2e | Survivor e2e | Recall@128 | Mass recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `synthetic_4x8_8k` | `0.036 ms` | `0.129 ms` | `0.106 ms` | `0.162 ms` | `0.6514` | `0.9733` |
| `synthetic_1x8192_8k` | `0.543 ms` | `73.024 ms` | `1.803 ms` | `73.163 ms` | `0.5861` | `0.9491` |
| `trace_single_req_8192x2048` | `0.540 ms` | `73.190 ms` | `0.991 ms` | `73.271 ms` | `0.2593` | `0.9456` |
| `trace_single_req_8192x4096` | `0.541 ms` | `73.026 ms` | `1.356 ms` | `73.162 ms` | `0.6260` | `0.9498` |

## Interpretation

Stage 1 proves the dataflow, but it does not yet produce a speedup on the important long single-request cases.

Two things are true at once:

- the survivor pool is small enough to represent useful funnel-style state
- the current reducer path is much too expensive to preserve dense-kernel-class throughput

The main issue is not the idea of online survivors. The main issue is where and how the survivor reducer is implemented.

## Known Limitations

### Varlen is intentionally disabled

The Python helper currently rejects `indices` for this stage-1 API.

Reason:

- the varlen specialization previously drove a very slow or hanging NVCC/CICC compile path
- stage 1 is intended to stabilize fixed-grid page mode first
- failing closed is better than leaving a misleading half-supported path

### Reducer is not epilogue-local yet

The current kernel:

- writes 256 token scores into shared memory per split
- synchronizes math threads with named barriers
- scans 64-token pages in shared memory to extract top-2

That is functionally correct for stage 1, but it leaves too much overhead after the QK compute.

### Exactness is only restored after external merge

The kernel itself does not emit final exact top-k. Exactness only comes from:

1. keeping the page-local stage-1 survivors
2. externally merging chunk survivors exactly

This is expected for stage 1.

## Why This Still Matters

Even though stage-1 performance is not good enough, it establishes the right scaffolding:

- paged scheduler chunking by split and chunk
- output contract for `[row, chunk, page_survivor_slot]`
- correctness harness against dense logits
- recall and mass-recall measurements
- benchmark cases that can be reused for next-stage iteration

That means the next development step can focus on the real bottleneck instead of rebuilding infrastructure.

## Next Kernel Direction

The likely stage-2 direction is to move survivor generation closer to the QK epilogue:

- avoid the split-wide shared-memory score array
- avoid a full 256-token materialized reducer state
- keep a page-local top-2 state online while consuming accumulators
- write survivors directly from epilogue-local state

In other words, the right target is not "dense logits kernel plus an extra reducer." The right target is "DeepGEMM tiled QK with a survivor-producing epilogue."

That is the main reason this repo should now become the development home for the next phase.
