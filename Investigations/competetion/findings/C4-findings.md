# C4 · How much of the singleton can we capture safely?

[Notebook](../C4_segmented_prefill.ipynb) · [Mask findings](C5-findings.md#4--the-mask-probe-explains-the-c2-failure-on-these-inputs) · [Output files](#notebook-outputs)

**Keep `wide` as the competition control.** It won all eight median comparisons, beat `fixed8` in all 24 matched trials and cleared 2× on six traces. It used the same request order and singleton decode as `fixed8`. The strongest new exactness result comes from a different experiment. The `stack` graph captured all 28 attention layers and reproduced the singleton on the input that failed in C2.

![Comparison of C4 speedups and time spent in adjacent calls](C4-clocks.png)

## What the replay establishes

The [T4 run](#notebook-outputs) used Qwen2.5-1.5B FP16, Torch 2.12.0+cu126 and Transformers 5.15.1. I reconstructed arrivals, the Pressure trigger, FIFO admissions, positions, commit order, budgets, token IDs, primary metrics and timing guards from the saved events. The workload and oracle JSON values match C3. All **27,765 tokens across 1,830 request instances in 120 timed replays** agreed with the stored oracle. The alternatives account for 22,212 tokens. Every policy passed both synchronous regression probes and all 40 policy–fixture combinations passed their timing guards. These counts include repeated inputs.

| Policy | Public Burst | Public Pressure | Traces ≥2× | Worst median | Local latency /40 |
|---|---:|---:|---:|---:|---:|
| fixed8 | 1.8698× | 2.0989× | 2/8 | 1.7382× | 37.22 |
| attn | 1.9992× | 2.1311× | 4/8 | 1.9248× | 39.58 |
| search | 1.9874× | 2.2687× | 4/8 | 1.9356× | 39.61 |
| **wide** | **2.0055×** | **2.3063×** | **6/8** | **1.9377×** | **39.78** |

The last column applies the competition formula to four local traces per family, including the public pair. The public pair alone earns the full practice 40/40 for wide. The hidden fixtures and judge IPC timestamps are unavailable. With three runs and small differences among the leaders, the strongest evidence is the improvement over the same-session fixed8 control. On B16, wide and search differ by just 7.54 ms over almost seven seconds.

| Fixture | Stock median, ms | Wide median, ms | Speedup | Margin to 2×, ms | Paired trials ≥2× |
|---|---:|---:|---:|---:|---:|
| Public Burst | 9,649.13 | 4,811.34 | 2.0055× | +13.22 | 1/3 |
| B8 edges | 3,009.56 | 1,499.14 | 2.0075× | +5.64 | 2/3 |
| B16 waves | 13,511.73 | 6,972.98 | 1.9377× | −217.12 | 0/3 |
| B24 queue | 8,412.71 | 4,257.93 | 1.9758× | −51.58 | 0/3 |
| Public Pressure | 442.69 | 191.95 | 2.3063× | +29.40 | 3/3 |
| P10 mix | 303.91 | 144.63 | 2.1013× | +7.33 | 2/3 |
| P16 long | 354.99 | 159.90 | 2.2201× | +17.60 | 3/3 |
| P24 queue | 403.91 | 157.28 | 2.5681× | +44.68 | 2/3 |

Burst measures p95 time to first token. Pressure measures p95 of the four steady streams’ worst token gaps. Margin equals half the baseline median minus the wide median. Scoring uses the ratio of separate medians. Pairing by trial number is a sensitivity check. Public Burst has only 13.22 ms of headroom, less than one typical singleton decode. Both public wins are real under the local rule, with very different margins.

## What changed at the capture boundary

- **fixed8** runs Pieces singleton decode, eager prefill and skips the vocabulary projection on intermediate prompt chunks.
- **attn** replays graphs around the entire eager attention module. **wide** also captures QKV, RoPE application and output projection. It leaves true-length mask construction, KV updates and SDPA eager. Before graph buffers are overwritten it clones the K and V tensors owned by the request. Each supported width uses a reusable chain of 29 graphs.
- **stack** prepares positions, RoPE inputs and the native mask outside capture. One graph per supported history length captures all 28 layers including attention. Embedding, cache copies and final projection stay outside. The final projection retains its original row count.
- **search** picked the fastest eligible method per shape if it cleared a 3% calibration threshold and passed independent exactness confirmation. Its timed prefills used wide 504 times, stack 390, attn 54 and native 36. Wide itself used native fallback on 36 of 984 calls. Unscreened widths need a fallback.

[All 212 recorded comparisons](#notebook-outputs) passed, including 15 stack checks. These compare last-position logits, every layer’s KV after a second input reused the graph buffers, the next decode’s logits and KV, and intermediate KV where applicable. Eight separate [decode checks](#notebook-outputs) also passed. Live replay checks cover emitted IDs. Neither set proves equality for every possible input.

### The C2 failure is now much more specific

On the exact same 128 IDs starting at 51, empty history, [C2 full-forward capture](#notebook-outputs) changed KV and produced a maximum absolute logit difference of 0.05078125 despite the same winning token. C4 stack, calibration seed 0, produced **zero logit difference and equal KV**, including the follow-up decode. Capturing attention is compatible with singleton equality on this case.

The mask hypothesis predicts that building the mask during capture can alter the causal shortcut, grouped-query handling and SDPA dispatch. C4 moved several operations outside capture together. Its two native traces show 28 math SDPA calls at zero history and 28 efficient-attention calls at 640 prior tokens. History length also changed and neither trace recorded C2's captured call. The [controlled mask probe](../C2_mask_probe.ipynb) describes the test. [C5 reports the five empty-history comparisons](C5-findings.md#4--the-mask-probe-explains-the-c2-failure-on-these-inputs).

## Why the apparent prefill win shrinks

A middle prefill has no token to emit. The [engine](../C4_segmented_prefill.ipynb) can return while GPU work is outstanding. The next decode has to bring its argmax to the host before the callback. Comparing only time spent inside the prefill call rewards a method for moving some of the wait across that boundary.

| Public Burst | Middle prefill | Next decode | Pair | Decode after decode |
|---|---:|---:|---:|---:|
| fixed8 | 43.90 | 20.10 | 64.00 | 21.25 |
| attn | 28.02 | 25.02 | 53.04 | 21.38 |
| wide | 15.19 | 37.43 | 52.62 | 21.42 |
| search | 6.52 | 46.01 | 52.53 | 21.52 |

Mean host milliseconds across 54 adjacent pairs and 738 decode-after-decode observations per policy. Search seems to save 8.67 ms over wide on the middle call. Only about 0.09 ms remains for the pair. The pair includes host work and omits the gap between calls. It is a useful diagnostic, while callbacks determine the score.

The [synchronized confirmation measurements](#notebook-outputs), weighted by workload shape counts, estimate a **37.93%** public Burst prefill reduction for wide and **36.66%** for search. Wide ranges from 29.70% to 41.83% across fixtures. No tested policy halved weighted synchronized prefill on any fixture. For the first 128-token terminal chunk, wide’s initial 2.24× fell to 1.90× on confirmation. Single-shape timings and host-only totals both overstate what we can claim for the whole workload.

## Recovering the missing GPU breakdown

The exported [profiler summary](#notebook-outputs) omits MLP and QKV and has duplicate category rows. The audit instead assigns actual GPU kernels to the enclosing CPU marker via external ID and independently checks the GPU marker on the same stream. Both labels agree for every kernel in the two archived native terminal prefills.

| Prior tokens | All kernel time | MLP | Gate + up within MLP | SDPA | QKV projections | Cache update |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 28.51 ms | 15.33 ms (53.8%) | 9.15 ms | 3.62 ms (12.7%) | 2.13 ms | 0.22 ms |
| 640 | 28.08 ms | 15.28 ms (54.4%) | 9.14 ms | 2.44 ms (8.7%) | 2.11 ms | 0.44 ms |

Reconstructed GPU times sum kernel durations and exclude idle gaps. These are two native samples, so they give no direct estimate of wide’s wall-time savings. **The MLP remains the biggest measured GPU cost.** Attention still matters for numerical behavior. A small fraction of the runtime can determine whether all subsequent tokens are correct.

This makes the C1 projection result worth revisiting in a separate experiment. For frozen prefill inputs with 128 versus 512 effective rows, gate and up matched across 128,450,560 values combined. Down differed on 5,398,618 of 11,010,048. Neither gate nor up passed a complete one-row versus four-row decode comparison. Test only gate and up on matching full prefill chunks, retain singleton down, and charge for the waiting needed to collect rows. C4’s one-prefill-per-step schedule offers no free batch.

## Next competition experiment · reuse identical work within a replay

Start with a narrowly scoped test. Keep wide, FIFO8 and one prefill slot per step. For an intermediate 128-token chunk, reuse an immutable KV snapshot only when the entire prefix, position, chunk partition and execution route match a boundary already computed during this replay. This first test can reuse a terminal producer's KV for an intermediate consumer. Recompute every terminal consumer, avoiding any need to cache hidden states or change the head shape. Clear all prompt state between replays.

| Burst trace | Repeated full chunks through original p95 | Intermediate consumers only | Isolated cost of those consumers | Net saving needed per intermediate hit |
|---|---:|---:|---:|---:|
| Public | 8 of 30 prefills | 4 | 116.65 ms | Already ≥2× |
| B8 | 0 of 18 | 0 | 0 ms | Already ≥2× |
| B16 | 11 of 40 | 9 | 263.35 ms | **24.12 ms** |
| B24 | 23 of 55 | 20 | 590.38 ms | **2.58 ms** |

Break-even audit counts opportunities through the original p95 first-token callback, including the scoring request. It prices intermediate hits at synchronized wide medians for the same history length. The required average is the median shortfall divided by the hit count. These are planning estimates. Copying, lookup, altered overlap, release timing and a change in which request sets p95 can all move the outcome. B16 would need to recover 82.4% of the isolated estimate. B24 needs 8.7%. Both workloads were built from a limited prompt pool. Hidden repetition is unknown.

Add complete-prompt and greedy-continuation reuse as separate ablations. B24 has 42 already computed duplicate decode positions through its original p95 callback. B16 has zero. At a terminal boundary previously seen only as an intermediate, KV alone lacks the first-token decision. Recompute that chunk or retain the whole final hidden block and apply the original projection. Emit each committed token promptly under the streaming contract.

Use B8, P10 and fresh unique prompts to measure miss overhead. Also test one-token differences at block boundaries, independent suffixes, different output budgets and cache mutation after reuse. Report all token mismatches, callback times, peak memory, copy time, hit counts and the same timing guards. Keep the mask experiment independent of this speed test.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[C4_segmented_prefill.ipynb](../C4_segmented_prefill.ipynb) → `C4_segmented_prefill.zip`

| Measurement | File in the export |
|---|---|
| T4 run | `C4_segmented_prefill/results/environment.json` |
| All 212 recorded comparisons | `C4_segmented_prefill/results/checks.csv` |
| decode checks | `C4_segmented_prefill/results/decode_checks.json` |
| synchronized confirmation measurements | `C4_segmented_prefill/results/weighted.csv` |
| profiler summary | `C4_segmented_prefill/results/profiler.csv` |

[C2_exact_performance.ipynb](../C2_exact_performance.ipynb) → `C2_exact_performance.zip`

| Measurement | File in the export |
|---|---|
| C2 full-forward capture | `C2_exact_performance/results/pieces_prefill-setup-1.json` |
