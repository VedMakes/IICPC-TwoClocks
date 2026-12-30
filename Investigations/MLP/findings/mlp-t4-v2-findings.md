# T4 lab 02 — kernel boundaries, shared rows and delayed divergence

[Notebook](../mlp_t4_lab_v2.ipynb) · [Previous findings](mlp-t4-findings.md) · [Output files](#notebook-outputs)

**Decision.** Keep native batched decode with separate 128-token prefill as the control. Manual 128 is the most promising next candidate for a full replay. Hybrid 128 returned a wrong greedy ID and is unsuitable as currently implemented. There is no evidence here that the other hybrid schedules are safe beyond their 12 checked steps.

## 1. Why all trials passed but one policy failed

The extracted worker matches the V2 notebook. All 36 timed runs match the singleton initial IDs and subsequent 12 steps, checked directly against [reference.json](#notebook-outputs) using [rounds.json](#notebook-outputs). Each run compares 53 IDs, including the fifth request’s first output. The separate [logit diagnostic](#notebook-outputs) forces the same reference prefix at every step. The three 128 schedules get 47 decode steps each (193 comparisons per policy). Other schedules get only 12. The 403 additional peer comparisons all matched, including unequal histories. These repeated or related positions are not independent samples of a general failure probability.

The only winner flip among 1,459 checks occurred in Hybrid 128, request index 3, decode step 27 (output 28 counting initialization). Reference ID 6467, candidate ID 7236. Native and manual returned 6467. The reference’s top two scores tied. The candidate’s maximum absolute logit difference was 0.017578125. The logs do not give both top-k lists, so they cannot establish whether 7236 was the other tied ID. The other two reference ties on the 128 path (steps 9 and 15) did not flip.

The six hybrid calls ended at step 6. Beginning with step 7, the worker used ordinary native batched decode. Its retained KV state was the history-dependent input that could carry earlier numerical changes forward despite identical token IDs. This strongly implicates differences in cache state, but no layer-by-layer KV snapshots were collected. The test supplies a concrete counterexample to exact equivalence even though the timed runs ended before it appeared. A singleton forward reusing that cache is not a reliable correction.

## 2. The row discontinuity is in all three projections

Early sweep medians across 3 sampled layers × 13 blocks per size. Each block averages five invocations. These are unprofiled CUDA event timings. The profiler was a separate layer-13 run on synthetic inputs.

| Operation | 128 rows, µs | 129 rows, µs | Increase |
|---|---:|---:|---:|
| Gate | 175.86 | 262.96 | 49.5% |
| Up | 176.95 | 264.20 | 49.3% |
| Down | 212.90 | 275.40 | 29.4% |
| SiLU and multiply | 42.18 | 42.57 | 0.9% |
| Whole MLP | 605.39 | 846.37 | 39.8% |

Every one of 78 paired blocks (including late sweep) slowed at 129 for the whole MLP and for each projection. The late sweep's per-layer median paired change was 48.7–49.6%, versus 38.1–40.0% early. The magnitude varied but the direction held. A second jump from 1,022.71 to 1,420.90 µs at 256 → 257 (+38.9%) appeared in all 39 early pairs. No kernel trace was collected at 257.

| Projection | Profile at 128 | Profile at 129 |
|---|---|---|
| Gate and up, each | 256×128, grid (35,1,1) | 256×64 sliced1x2, grid (35,3,1) |
| Down | 128×128, grid (12,1,5) | 128×64 sliced1x2, grid (12,3,1) |

These kernel names and grids occur in both isolated projections and the full profiled MLP. For gate and up the grid goes from 35 to 105 blocks. The launch geometry is consistent with three 64-row tiles covering 129 rows. Down goes from 60 to 36 blocks yet also slows. Both kernel selection and work distribution change. Block counts alone do not explain time. The trace does not tell us what an alternative forced kernel would do. To isolate causality further, hold the algorithm fixed on both shapes if possible.

## 3. Content-independent batching

Eight different prompt rows took 2,846.59 µs serially versus 380.93 µs including packing and output views (7.47×). Identical rows took 380.91 µs, reversed rows 381.34 µs. Restoring the original order gave zero changes in 69,120 elements across tested sizes and layers. Against singletons, different rows changed 9,496 of 69,120 elements. Shape matters numerically even when a permutation does not.

The profiler shows singleton GEMV-family kernels and the same CUTLASS WMMA kernel and grid for four and eight rows for each projection. The weight matrix is shared across examples. Extra arithmetic can use hardware already assigned to a tile, even with unrelated inputs. The timing includes launch savings. The experiment does not measure DRAM traffic, provide a reuse factor, or establish identical behavior on other GPUs.

## 4. Fixed work resolves the 124+4 hypothesis

Medians in ms across three trials. Each entry processes 768 prompt tokens and 12 rounds of four active streams. Fifth TTFT starts after initialization. Worst gap excludes initialization. All four decode outputs in each round share a host timestamp.

| Mode | Chunk plan | First decode | Fifth TTFT | Worst gap | 12 rounds |
|---|---|---:|---:|---:|---:|
| Native | 128 | 39.4 | 473.0 | 88.1 | 709.4 |
| Manual | 128 | 80.0 | 446.4 | 76.5 | 690.9 |
| Hybrid (later mismatch) | 128 | 75.3 | 426.4 | 73.3 | 666.0 |
| Hybrid | 124 plus remainder | 77.0 | 503.6 | 73.5 | 707.2 |
| Hybrid | balanced seven | 77.6 | 500.7 | 74.8 | 707.6 |
| Hybrid | 64 | 76.5 | 851.4 | 81.6 | 851.5 |

Hybrid 124, balanced and 64 took respectively about 72.0, 71.5 and 71.0 ms per mixed round through prefill completion, versus 71.1 ms for Hybrid 128. The first-token delay follows the number of rounds almost directly. Avoiding the MLP boundary did not shorten full rounds enough to pay for an additional pass. This does not isolate host dispatch or attention as the cause. Hybrid 64 did save 38.9–39.7 ms versus matched Manual 64 in all three trials, demonstrating the distinction between improving one schedule and choosing a good schedule.

Manual 128 changes ordering relative to native. Native returns decode IDs first. Manual completes both attention paths layer by layer and projects the batched decode result later. Its apparent gap advantage comes with about 41 ms more initial wait. Startup delay is outside the gap calculation. Include the transition from completed prefill to first decode in the next real replay. The comparison is too small for a dependable policy ranking. The 124 hybrid maximum gap ranged from 70.9 to 116.1 ms.

## Next experiment

1. Reproduce request 3 at step 27. Compare top IDs, logits and per-layer KV divergence. After step 6, feed the same canonical token history through two otherwise identical native decoders, one using hybrid KV and one using rebuilt singleton KV packed into a batch. Include native KV as a third control. Check whether the later winner follows the cache.
2. Give all schedules 47 steps before ranking correctness. The existing extended option does this. Distinguish first free-running mismatch from later consequences. Include irregular lengths and membership changes.
3. Compare native 128 and manual 128 on the full public replays with actual arrivals, initial gaps, TTFT, makespan, exact-output checks and the prescribed baseline. No V2 timing is an official competition score.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[mlp_t4_lab_v2.ipynb](../mlp_t4_lab_v2.ipynb) → `mlp-t4-v2.zip`

| Measurement | File in the export |
|---|---|
| reference.json | `results/reference.json` |
| rounds.json | `results/rounds.json` |
| logit diagnostic | `results/logit-checks.csv` |
| Timing blocks | `results/timing-blocks.csv` |
| Paired summary | `results/boundary.csv` |
| Kernel trace | `results/kernels.csv` |
| Reuse results | `results/reuse.csv` |
| Value checks | `results/row-checks.csv` |
| Trial CSV | `results/trials.csv` |
| Policy medians | `results/policies.csv` |
| Environment | `results/environment.json` |
