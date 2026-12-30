# C1 · When batching changes the next token

[Notebook](../C1_batch_numerics.ipynb) · [Regression inputs and reference IDs](../../../tests/regressions.json) · [Output files](#notebook-outputs)

In the regression file, the first four entries of `c1` are the replay prompts and `c1_saved` contains the singleton outputs. The fifth prompt supplies the auxiliary prefill.

**Batch size and storage layout both changed projection results on the T4, even with identical input values and weights.** The first measured difference in both failing examples appeared in the first layer's query projection. Recomputing Q, K and V for one request at a time recovered one token when applied throughout the replay. The second failure survived every tested full-history replacement.

**For the competition, a last-step singleton retry is unsafe as a general repair.** Both wrong tokens persisted when the final call used one row but retained batch-built KV. The strongest next test is to reproduce the full singleton trajectory from the original prompt, then find the first operation that still differs when selected computations are replaced.

![FP16 layout sensitivity on four fixed rows and token choices under different cache histories](C1-findings.png)

## 1 · The original failures each involved a tie

C1 replayed four 128-token prompts, forcing the previous singleton IDs through 32 outputs. Results matched the earlier KV V2 experiment for all 128 decisions on each path. Omitting the auxiliary prefill changed zero reported logits. All 128 singleton versus batched comparisons had some logit drift, yet only two winners differed.

| Target | Singleton | Batch of four | Signed difference, singleton → batch |
|---|---|---|---|
| Stream 1, output 2 | 7877 leads | 892 wins a tie with 7877 | +0.015625 → 0 |
| Stream 2, output 14 | 16403 wins a tie with 20233 | 20233 leads | 0 → −0.015625 |

The signed difference is the score of the old singleton winner minus that of the old batch winner, measured separately on each path. The lower token ID won both ties. The top-two list can order equal scores differently from argmax. Use the logged winner. A detector that triggers only on exact batch ties would miss output 14. A rule that reverses every tie would break output 14's correct singleton choice. [Margins](#notebook-outputs) · [Replay](#notebook-outputs)

## 2 · Two independent ways to change the arithmetic

### Change the batch size while preserving the target row

The isolated decode profiles covered Q, K, V, attention output, gate, up, down and the full vocabulary projection at each target. In **16 of 16** one-row probes the trace shows a GEMV matrix–vector kernel. In **16 of 16** dense four-row probes it shows a CUTLASS WMMA matrix–matrix kernel. These profiles used frozen projections at layer 0 plus the vocabulary head. Prefill and the other layers were measured numerically without profiling their kernels.

In the dense row-count sweep, the target stayed at row zero in the same backing allocation. Across the 44 selected projection inputs, batches of 2, 3, 4 and 5 each gave exactly the dense B=4 output. Each differed from B=1 on 4,369 of 442,112 components. B=6 already differed from B=4 on 1,391 components. Batch sizes need not form one continuous numerical regime. The counts pool different output widths and the sweep samples selected layers.

At the whole-model level, start from singleton-produced histories and vary the final call. **Every tested batch size from 2 through 8 selected the wrong ID in both cases**, even when the peers were duplicates of the target. At a given history and batch size, changing peers or the target position never changed the winner or the reported margins. C1 did not save full logits for direct peer-to-peer equality checks. [Peer tests](#notebook-outputs) · [Shape sweep](#notebook-outputs)

### Change the memory layout while holding batch size at four

For output 2's first query projection, the same four activation rows and weights gave these results. The comparison counts changes in the 1,536 components of one target row against its dense B=4 output.

| Input arrangement | Components changed | Observed execution |
|---|---:|---|
| Dense | 0 | addmm, one WMMA GEMM |
| Offset by one FP16 element | 0 | Same kernel family |
| Extra 16 elements between rows | 397 | mm, then a separate FP16 add |
| Column-major | **644** | WMMA GEMM, split-K reduction, separate FP16 add |
| Restored dense | **0** | Same numerical output as the original dense run |
| Every second element | 397 | Copy, WMMA GEMM, separate FP16 add |

The dense, column-major and restored-dense calls reused the same allocation. Repeat calls agreed exactly. The column-major launch divided the inner product across five grid slices and ran an explicit reduction. The raw trace records different execution paths, but it does not expose every internal rounding point.

**A particularly useful clue is the bias addition.** For the padded query input, the main GEMM retained the same name and grid as dense, while PyTorch changed from `aten::addmm` to `aten::mm` followed by `aten::add_`. Across all 44 selected inputs, all 2,906 changes caused by padded rows were in Q, K or V, the projections carrying bias. That makes bias placement a concrete mechanism to isolate. Both ordinary dense B=1 and B=4 query calls used addmm. The separate add observed with artificial padding cannot by itself explain the original dense failures.

Changing only the **weight** storage also mattered. Transposed storage with the same logical values changed 3,252 of 349,952 sampled target elements for B=1 and 1,793 for B=4. Restoring dense weights eliminated every difference. This experiment changed the weights' representation only in isolated calls. No model parameters were edited. [Weights](#notebook-outputs) · [CUDA events](#notebook-outputs)

## 3 · Where the two model paths first diverged

The first normalization output matched in all four traces. The first measured mismatch was layer 0 Q, with K and V also differing on the same normalized input. Q, K and V are parallel projections, so their logging order does not make Q the cause of K or V drift.

| Target | Prefill Q changed / 196,608 | Final Q changed / 1,536 | Final K changed / 256 | Final V changed / 256 |
|---|---:|---:|---:|---:|
| Output 2 | 56,352 | 17 | 2 | 2 |
| Output 14 | 56,186 | 16 | 1 | 3 |

The final-call comparison held the target's singleton-produced KV history fixed. At output 2 the first attention result differed in 110 components, the first MLP down output in 630, and the final vocabulary scores in 132,123 of 151,936. At output 14 those counts were 35, 531 and 149,853. The counts reflect exact inequality, including tiny changes. They do not measure error magnitude or count wrong tokens. [Drift by operation](#notebook-outputs)

A different experiment isolated each linear map by giving it the **same captured input** in a one-row and four-row call. During prefill those calls represented 128 and 512 token rows. Gate and up agreed on all 64,225,280 values each. Down differed on 49.03% of 11,010,048 values. At decode the down difference rate was 4.09%. The sensitivity depends strongly on the projection and effective row count. [Frozen projections](#notebook-outputs)

### Was the final vocabulary multiplication decisive?

The two rival scores provide a more informative test than total counts. On the four-row hidden state produced with a singleton history, evaluating the vocabulary head with one row versus four returned the same two FP16 scores in each case.

| Output | Singleton candidate score | Batch candidate score | Result from either head shape |
|---|---:|---:|---|
| 2 | 21.546875 | 21.546875 | 892 wins the tie |
| 14 | 16.953125 | 16.96875 | 20233 wins outright |

For output 2 the FP64 dot products on those **already rounded hidden inputs** favored 7877 by about 0.00870. Both round to the same FP16 score. For output 14 the FP64 comparison also favored 20233, the wrong singleton target. Extra vocabulary precision cannot be assumed to recover the reference.

Of 223 deliberately selected unequal coordinates, 213 matched the FP64 result rounded to FP16 on the singleton path, seven on the four-row path and three on neither. The probe selected up to the first six differences per projection. Those counts cannot estimate a model-wide accuracy rate. [Reference values](#notebook-outputs)

## 4 · The cache carries earlier numerical decisions

| Output | Prefill batch | Prior decode batch | Final B=1 | Final B=4 |
|---|---:|---:|---:|---:|
| 2 | 1 | None | **7877** | 892 |
| 2 | 4 | None | 892 | 892 |
| 14 | 1 | 1 | **16403** | 20233 |
| 14 | 1 | 4 | 20233 | 20233 |
| 14 | 4 | 1 | 20233 | 20233 |
| 14 | 4 | 4 | 20233 | 20233 |

Only the all-singleton route reproduced the singleton ID in each crossover. At output 14, even the combination of singleton prefill and singleton final decode failed after twelve batched intermediate calls. The cache measurements already showed different layer 0 writes after prefill. Across 28 layers, about 71% of key and 83–84% of value elements differed for the two targets. These are differences in computed values. They provide no evidence of a wrong address or a cache read from another request. [Crossover](#notebook-outputs) · [Cache comparison](#notebook-outputs)

### Which replacements actually worked?

The [48 interventions](#notebook-outputs) replaced only the target row of selected operations and kept the remaining computation batched. The following are the successful replacements.

| When applied | Output 2 | Output 14 |
|---|---|---|
| Final call on singleton history | QKV together, all linear maps, or all linear maps plus SDPA | All linear maps, with or without SDPA |
| Final call on batch history | None | None |
| From prefill through the target | QKV together, all linear maps, or all linear maps plus SDPA | None |

QKV means all three projections at all layers. The experiment did not isolate the individual Q, K and V contributions. Replacing just SDPA, the attention output projection, the MLP or the vocabulary head never repaired either token.

The most informative unresolved result is output 14. On a singleton-built history, replacing every linear map on the final call reproduced **all 151,936 logits exactly**. Applying that replacement from prefill through output 14 still left 124,680 logits changed and the wrong winner, even with SDPA replaced. This leaves untested operations, intermediate layouts and earlier cache writes to isolate. Replacing selected outputs inside a batched model does not reproduce the complete singleton execution.

## 5 · What C2 should test

1. **Find the first surviving drift under intervention.** Start with output 14. Compare a full singleton run with batched execution under all-linear-plus-SDPA replacement at every step. Check normalized inputs, rotary tensors, projected and rotated Q/K, cache writes, attention inputs, residuals, SiLU and its product. Capture the first changed tensor before following its downstream consequences.
2. **Isolate the projection mechanism.** Freeze the first-layer inputs and compare dense and padded strides with bias on, bias off and an explicit FP16 bias add. Cross this with the reduced-precision reduction setting, logging actual kernel dispatch. Repeat at prefill widths 128 and 512. A global flag alone cannot identify the reduction algorithm.
3. **Test recovery from a clean checkpoint.** Compare a final-call retry, replay from a known singleton checkpoint, and full singleton reconstruction from the prompt plus verified prior IDs. Measure latency and peak memory before considering a competition fallback. A small logit margin is a useful diagnostic trigger with no verified coverage guarantee.

## Audit and scope

The original audit checked ZIP integrity, worker source and the regression fixture. It verified the original decisions, cache crossover endpoints, first changes, interventions and FP64 rounding, then joined CPU operations with CUDA kernels in each synchronized range. All 96 ranges matched the 136 saved launches. All eight instrumented comparisons, 786 frozen projection replays and 880 repeat probes had zero control discrepancies. These are numerical diagnostics on one pinned Qwen2.5-1.5B FP16 Tesla T4 run. Neither runtime savings nor the prevalence of these failures across unseen requests can be inferred.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[C1_batch_numerics.ipynb](../C1_batch_numerics.ipynb) → `C1_batch_numerics.zip`

| Measurement | File in the export |
|---|---|
| Margins | `results/margins.csv` |
| Replay | `results/replay.csv` |
| Peer tests | `results/peers.csv` |
| Shape sweep | `results/sweep.csv` |
| Weights | `results/weights.csv` |
| CUDA events | `results/profile.json.gz` |
| Drift by operation | `results/drift.csv` |
| Frozen projections | `results/linear.csv` |
| Reference values | `results/reference.csv` |
| Crossover | `results/factorial.csv` |
| Cache comparison | `results/cache.csv` |
| 48 interventions | `results/interventions.csv` |
| Original results | `results/summary.json` |
