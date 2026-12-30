# First T4 run — where batching pays

[Notebook](../mlp_t4_lab.ipynb) · [Output files](#notebook-outputs)

**Decision.** Keep native four-way decoding as the performance control. Test it on unequal histories before investing in a custom MLP kernel. The best next comparison for the MLP idea is to preserve batched decode attention, then change only whether the prefill joins the MLP.

## Full-model result

The worker matches the notebook. It used the pinned base model, FP16, SDPA and one Tesla T4. Four equal-length streams each generated six decode tokens after initialization. A fifth request advanced one 128-token chunk per round. There were 20 within-run decode gaps, versus 188 in the full public Pressure workload. Results below are in milliseconds. The first two timing columns are medians of within-trial medians. The last two describe the three per-trial worst gaps.

| Policy | Mixed round | First decode ready | Median worst gap | Worst gap range |
|---|---:|---:|---:|---:|
| Stock singleton forwards | 191.9 | 38.3 | 214.6 | 209.2–266.2 |
| Native batch of four, separate prefill | 77.0 | 39.7 | 89.3 | 84.3–91.7 |
| Serial MLP control | 182.3 | 174.5 | 196.1 | 191.2–200.6 |
| Group decode MLPs | 167.6 | 160.1 | 180.5 | 177.9–256.0 |
| Joint decode and prefill MLP | 170.4 | 162.9 | 178.9 | 169.4–241.9 |
| Grouped decodes before prefill | 178.9 | 133.9 | 198.2 | 198.2–225.8 |

The salient change from stock to native batch was the interval between the first and fourth decode results within a round. The median of trial medians fell from 115.21 to 0.15 ms. The first decode arrived about 1.4 ms later. This explains why the cycle shortened. The comparison does not isolate weight traffic from kernel count, attention batching, CPU overhead or fewer model calls. The tiny batch callback spread reflects the local host loop, not judge IPC.

The grouped and joint paths ran attention and final projections separately per request. Both skipped unused intermediate prefill projections while the native paths used the default full projection. The observed 1.6 ms median gap advantage of joint over grouped is small compared with trial dispersion. Neither direction won consistently. The grouped path did improve the median round versus serial by 14.7 ms. Comparing isolated kernel times against full rounds cannot attribute the remaining overhead without a profiler.

## Mechanism and the 128-row boundary

Median across layers 0, 13 and 27 of the layer medians, in microseconds. Serial treats every decode row separately. Grouped packs decode, then runs prefill separately. Joint packs everything.

| Ready rows | Serial | Grouped | Joint |
|---|---:|---:|---:|
| 4 decode | 1,422 | 375 | — |
| 8 decode | 2,849 | 380 | — |
| 4 decode + 64 prefill | 1,970 | 904 | 563 |
| 4 decode + 128 prefill | 2,112 | 1,027 | 907 |

A prepacked 128-row MLP took 629 µs versus 897 µs for 129 rows. The slowest 128-row block across the three layers took 658 µs per invocation, below the fastest 129-row block at 812 µs. The effect repeats across layers within this run. It does not establish a specific kernel or hardware cause. Isolate gate, up, elementwise activation and down around the boundary and collect kernel names before attributing it to tiling.

For 128+4 the measured saving of joint over grouped was about 119 µs per sampled layer. Extrapolation across 28 layers gives roughly 3.3 ms of possible savings per round if the other layers behave similarly. A 64+4 joint call is cheaper individually, but completing 768 prompt tokens would take 12 such chunks instead of six. Likewise 124+4 needs a seventh prefill call. Compare total work for a fixed prompt and fixed decode budgets, including any remainder. Preserve the 128-token reference boundaries for oracle checks.

## Numerical fidelity

All 18 trials matched initial tokens and each of the 25 subsequent reference IDs (24 decode positions and one final prefill result). The trials repeat the same inputs. For identical reference prefixes, the manual serial control reproduced every logit. Grouped changed 79.95% of logit entries and joint changed 83.16%, with maximum absolute changes of 0.03125 and 0.03515625. The two smallest-margin positions did not satisfy the sufficient margin > 2 × maximum absolute error check for joint. No winner flipped. The diagnostic did not record full Batch4 logits. No conclusion about its logit drift follows from the other policies.

## Next controlled experiment

1. Use whole-model Batch4 against the singleton oracle across the entire 47-step continuation, then stress unequal lengths and changing membership. Add identical-prefix top-two and argmax checks for Batch4, including initialization. Track first token disagreement and actual mask path.
2. Keep the decode attention call batched in both arms. Keep prefill attention, output projections, masks and cache updates identical. Compare separate versus joined MLPs. Include a manual batched control against native Batch4 to expose overhead from the custom loop.
3. Probe total MLP rows 120–136 by projection, recording both timing and numerical error. Compare 128+4 with 124+4 and evenly distributed seven-chunk alternatives at fixed total prompt work. Avoid changing both the schedule and batch composition in the same ablation.
4. Before interpreting a score, replay both complete public workloads with scheduled arrivals, first-token timing, immediate callbacks, fresh state and guard checks. The quick run has no Burst, TTFT or makespan guard evidence.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[mlp_t4_lab.ipynb](../mlp_t4_lab.ipynb) → `mlp-t4-quick.zip`

| Measurement | File in the export |
|---|---|
| Layer comparisons | `results/layer-comparisons.csv` |
| Raw block samples | `results/mlp-samples.csv` |
| Reference IDs | `results/reference.json` |
| Same-prefix checks | `results/logit-checks.csv` |
| Layer output differences | `results/mlp-differences.csv` |
| Run environment | `results/environment.json` |
| Per-trial data | `results/trials.csv` |
| Full timestamps | `results/rounds.json` |
