# Paged MQA Page Survivor Background

## Purpose

This document captures the full background for the paged MQA page-survivor work in DeepGEMM.

It is meant to answer the questions behind the implementation, not just describe the current code:

- what problem are we trying to solve
- why standalone top-k optimization is not enough
- why page mode is a good fit
- how DeepGEMM's tiled QK path works at a hardware level
- where a funnel-style survivor pool fits into that path
- why stage 1 was scoped the way it was

For the current implemented artifact, see `docs/paged_mqa_page_survivor_stage1.md`.

## Workload Context

The target workload is sparse-indexer prefill for long-context DeepSeek-style sparse attention.

At a high level, the indexer path needs to:

1. score each query row against a compressed KV prefix
2. select a final top-k set of prefix positions
3. pass those selected indices to the later sparse attention path

The existing dense scoring path is:

```text
Q + KV + weights
  -> fp8_fp4_mqa_logits
  -> dense logits [M, N]
  -> topk
  -> selected indices
```

Where:

- `M` is the number of query rows in the current prefill chunk
- `N` is the compressed KV prefix length

At long context, this is expensive because the dense logits tensor itself becomes a major problem.

## Profiling Finding That Motivated This

The important profiling result from the 1M-context last-full-16k prefill chunk was:

- sparse indexer time was large
- `prefill_topk` was material
- but `fp8_fp4_mqa_logits` was still the larger cost

Representative numbers from the earlier analysis:

- chunk: `249.55 ms`
- sparse indexer: `128.51 ms`
- `fp8_fp4_mqa_logits`: `97.93 ms`
- `prefill_topk`: `30.52 ms`

So pure top-k optimization has bounded upside. If dense logits still have to be produced, the larger QK scoring cost remains.

There was another key detail: the dense logits path hit a memory cap and had to split the query rows into many sub-chunks. In the 1M case that produced `32` repeated passes per sparse layer for the query-subchunk path.

That means the real problem is not just:

```text
topk is too slow
```

It is:

```text
dense logits force repeated query-side passes, so both logits and topk get expensive
```

## Why Funnel-Style Survivors Matter

The indexer does not need the full logits matrix as a user-visible output. It only needs the selected indices.

That suggests a different contract:

```text
old:
  write every scalar logit
  then run topk

new:
  keep only a compact survivor set while scanning KV
  then merge survivors into exact final top-k
```

This is the funnel-topk idea in this context.

The potential benefit is not just cheaper top-k. The bigger potential benefit is:

- less output traffic
- no full dense logits materialization
- less pressure from logits-memory limits
- a path to preserve QK throughput while changing the output contract

## Why Page Mode Is Preferred

For survivor-style selection, page mode is more natural than a monolithic contiguous sweep.

In paged mode, the long KV prefix is already decomposed into fixed-size pages. That gives a built-in hierarchy:

- token inside page
- page inside split
- split inside chunk
- chunk inside full KV prefix

This structure is funnel-friendly because it lets us produce local survivors at a natural boundary.

In the stage-1 design:

- one page holds `64` KV tokens
- one split holds `256` KV tokens = `4` pages
- one chunk holds `16` splits = `4096` KV tokens = `64` pages

If we keep `2` survivors per page, then one chunk produces:

```text
64 pages * 2 survivors/page = 128 survivors
```

That is already much smaller than the original `4096` token scores for the chunk.

## Terminology

### Page

A page is the storage and scheduling unit in paged KV mode.

Stage-1 choice:

- `page_kv = 64`

### Split

A split is the unit processed by one sweep of the current DeepGEMM paged MQA math path.

Stage-1 choice:

- `split_kv = 256`

Since `256 / 64 = 4`, one split covers 4 pages.

### Chunk

A chunk is the stage-1 survivor emission unit. It groups several splits together so the emitted survivor tensor stays regular.

Stage-1 choice:

- `chunk_splits = 16`

So:

```text
chunk_kv = 16 * 256 = 4096 KV tokens
```

### Survivor Pool

The survivor pool is the compact set of candidate `(score, index)` pairs kept instead of a dense logits tensor.

Stage-1 choice:

- `2` survivors per page
- `128` survivors per chunk

### External Exact Merge

The stage-1 fused kernel does not produce exact final top-k by itself. It emits candidates. Exactness is restored afterward by merging all chunk survivors exactly.

## DeepGEMM MQA Scoring Contract

The existing paged MQA kernel computes one scalar logit per `(query row, KV token)` after:

1. QK tensor-core compute
2. per-head weighted reduction
3. ReLU in the reduction path

Conceptually:

```python
kv_j = kv_fp8[j]
score_per_head = q[i] @ kv_j
logit = sum(relu(score_per_head[h]) * weights[i, h] for h in heads)
```

The current dense kernel writes:

```text
logits[row, kv]
```

The fused survivor direction changes only the output contract:

```text
survivor_scores[row, chunk, slot]
survivor_indices[row, chunk, slot]
```

So the design goal is not a new scoring algorithm. It is a new epilogue/output algorithm on top of the same tiled QK engine.

## Hardware Mental Model

This section is the practical mental model for how the current SM100 paged MQA kernel works.

### CTA

A CTA is the main scheduling unit for one kernel block on one SM.

In the current stage-1 survivor kernel, one CTA uses:

- `128` specialized threads
- `256` math threads
- total `384` threads

That is:

- `4` specialized warps
- `8` math warps
- `2` math warpgroups

### Specialized Warps

The specialized warps are responsible for control and data movement:

- prefetching TMA descriptors
- loading Q tiles
- loading weights
- loading paged KV data and scales
- coordinating barriers and pipeline stages

These warps are not the main QK compute engine.

### Math Warpgroups

The math side is where the tensor-core QK work happens.

For the current kernel:

- `256` math threads = `2` warpgroups
- each warpgroup is `128` threads

These warpgroups:

- consume Q and KV tiles loaded into shared memory
- launch SM100 UMMA instructions
- accumulate QK results into TMEM

### Lane / Warp / Warpgroup View

Useful mental model:

- lane: one thread within a warp
- warp: 32 threads
- warpgroup: 4 warps = 128 threads
- CTA: all specialized and math warps together

The current split size is chosen to match the math-warpgroup structure:

```text
split_kv = kNumMathWarpGroups * UMMA_M = 2 * 128 = 256
```

So one split aligns directly with the current tensor-core execution geometry.

### Shared Memory and TMEM

The pipeline uses:

- shared memory for staged Q/KV/weight tiles
- TMEM for tensor-core accumulator staging

The dense kernel reads accumulators back, reduces them into scalar logits, and writes dense output.

The fused survivor idea is to intercept that path before dense output becomes necessary.

## Dataflow: Dense Path vs Survivor Path

### Dense Path

```text
load Q / KV / weights
  -> UMMA QK compute
  -> per-token scalar reduction
  -> write dense logits[row, kv]
  -> later topk reads dense logits
```

### Desired Survivor Path

```text
load Q / KV / weights
  -> UMMA QK compute
  -> per-token scalar reduction
  -> update compact survivor state online
  -> write only survivors
  -> exact merge over survivors
```

The crucial phrase is "update compact survivor state online." That is the difference between:

- a real fused output path
- and a dense kernel followed by a separate reducer

## Why Stage 1 Was Scoped Narrowly

The first goal was to prove the dataflow with minimal moving parts.

So stage 1 deliberately fixed:

- `SM100`
- FP8 Q / FP8 KV
- paged mode only
- fixed-grid 2D `context_lens`
- level-1 only
- `2` survivors per page

This keeps the experiment focused on one question:

```text
can DeepGEMM tiled QK and a funnel-style page survivor pool work together
```

The answer is yes in terms of functionality. The stage-1 artifact is real and tested.

The answer is not yet yes in terms of performance.

## What Stage 1 Actually Does

Stage 1 keeps the existing paged QK engine and fuses only a simple reducer after scalar scores are available.

Per split, the current kernel:

1. computes scalar scores for the 256 KV tokens in the split
2. stores all 256 scores and indices in shared memory
3. synchronizes math threads with named barriers
4. rescans each 64-token page
5. emits top-2 survivors for each page

This is why stage 1 is best thought of as:

```text
DeepGEMM tiled QK + fused page reducer
```

not yet:

```text
DeepGEMM tiled QK + true survivor epilogue
```

## Why Stage 1 Is Still Slow

Stage 1 removes dense logits materialization, but it does not yet preserve dense-kernel-class throughput.

The main reason is the reducer implementation cost:

- all 256 token scores are still materialized in shared memory
- barriers are inserted around the reducer path
- each page is rescanned from shared memory

So the design wins on output compactness, but loses too much in the reducer.

This is why the benchmark result matters:

- the dataflow is correct
- recall and mass recall are meaningful
- but the reducer structure is not good enough yet

## Stage-1 Parameters And Their Meaning

These numbers should be easy to reason about during future kernel work.

### `split_kv = 256`

Meaning:

- one inner compute slice processes 256 KV tokens
- with `page_kv = 64`, that is 4 pages
- with 2 math warpgroups and `UMMA_M = 128`, it matches the current QK math geometry

### `chunk_splits = 16`

Meaning:

- one chunk groups 16 splits
- each split is 256 KV tokens
- one chunk spans `16 * 256 = 4096` KV tokens

### Pages Per Chunk

Since:

```text
4096 / 64 = 64
```

one chunk contains 64 pages.

### Survivors Per Chunk

At `2` survivors per page:

```text
64 pages * 2 = 128 survivors
```

That is the fixed output slot count for stage 1.

## Why Level 1 Only Was The Right First Step

The earlier discussions considered multi-level funneling. Level 1 only was chosen first because it isolates the core integration question:

- can page-local survivors be produced in the same kernel that computes QK

That avoids mixing two problems:

- integration into the tiled QK engine
- deeper approximate merge policy design

Once the kernel-level fusion is right, multi-level funnel design becomes much easier to reason about.

## Fixed-Grid First, Varlen Later

Varlen support is useful, but it is not the right first milestone for this work.

Fixed-grid page mode is the better starting point because:

- it matches the cleanest paged scheduling path
- the output contract is easier to validate
- compile behavior is easier to stabilize
- it removes one axis of complexity while kernel fusion is still changing

In practice, the earlier varlen specialization also hit a very slow or hanging NVCC/CICC compile path, which reinforced the decision to fail closed on varlen for stage 1.

## The Real Next Step

The correct next step is not a better standalone top-k kernel.

The correct next step is a better fused epilogue design.

The target is:

- keep the DeepGEMM tiled QK compute path
- keep page mode
- keep compact survivor outputs
- remove split-wide score materialization
- maintain per-page top-2 state online while accumulators are still hot

In other words:

```text
survivor generation should become part of the QK epilogue
```

instead of:

```text
QK first, then a barrier-heavy shared-memory reducer
```

## Recommended Reading Order

For continuing work in this repo:

1. read this document for the full background
2. read `docs/paged_mqa_page_survivor_stage1.md` for the current artifact
3. read `docs/paged_mqa_page_survivor_handoff.md` for the concrete continuation plan

