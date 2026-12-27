# C10 · Preparing the KV history once clears 2× decode at 768 tokens

[Notebook](../../C10_exact_attention.ipynb) · [Audit](C10_audit.py) · [Long cases](C10-long.csv) · [Paired runs](C10-paired.csv) · [Profiler](C10-profile.csv) · [Traffic](C10-traffic.csv) · [Archive results](C10_exact_attention/results/)

**Keep Expanded as the leading exact decode candidate.** It beat stock by more than 2× in all 20 long-prompt decode runs, including cache migration. The five case medians ranged from 2.155× to 2.379×. The stricter goal of exceeding 2× from prompt arrival through completion passed on three of five cases. The two misses need another 45.44 ms and 8.40 ms per request.

![Two speedup clocks across the long prompts and DRAM writes for each cache strategy](C10-results.png)

## Two clocks and one important distinction

Each case ran four times per engine, with the order rotated. Speedups are ratios of median times. Decode starts after the first ID and includes conversion to the new cache. Full request time includes prefill and all IDs. These are single-request clocks on a Colab T4. The official competition measures multi-request Burst TTFT and Pressure streaming gaps.

| Case | Outputs | Pieces ms per decode | Expanded ms per decode | Decode speedup | Full speedup | Full margin against half stock |
|---|---:|---:|---:|---:|---:|---:|
| long-0 | 16 | 23.12 | 19.86 | 2.156× | 1.812× | −45.44 ms |
| new-2 (32 A, from C9) | 32 | 22.98 | 19.66 | 2.155× | 1.979× | −8.40 ms |
| long-1 (32 B) | 32 | 23.30 | 19.71 | 2.379× | 2.186× | +74.00 ms |
| long-2 | 48 | 23.17 | 19.73 | 2.323× | 2.145× | +80.69 ms |
| long-3 | 64 | 23.18 | 19.63 | 2.186× | 2.095× | +67.31 ms |

Expanded beat Pieces on both clocks in every long pair. Both used WIDE prefill. The median paired saving was **3.375 ms per decode token**, with a 3.110–4.277 ms range. Full-request savings over Pieces ranged from 45 to 225 ms. The ordinary FP16 Bank was 0.178 ms/token slower than Pieces at the median of matched pairs. Preallocation by itself did little here.

Across the 20 long runs, the median of per-run average decode times fell from 23.17 to 19.73 ms/token. The 128-token control fell from 20.05 to 18.87 ms. The observed length penalty shrank from 3.124 to 0.858 ms, a **72.5% reduction**. This comparison mixes lengths and texts. The 128-token control is one prompt.

The speedup still depends on the baseline. The two 32-output prompts took **795.33 and 795.47 ms** with Expanded. Stock took 1,573.87 and 1,738.95 ms. That alone moves one case across 2×. Holding stock decode at C9's overall median of 39.921 ms gives 2.010–2.034× on all five case medians, but only 18/20 individual run averages exceed 2×. This is a sensitivity check, separate from the measured pairing.

### Continuous speedup

- Expanded exceeded 2× on 704/748 aligned decode positions (94.1%), up from 221/748 (29.5%) for Pieces. Five of 20 Expanded runs stayed above 2× at every position.
- The first decode gap was the largest in all 20 runs. Its median was 23.48 ms, compared with 19.56 ms for the median of each run's remaining median gap. This interval includes allocation, cache migration and the first actual decode. There is no independent conversion-only timer.
- Dropping just that interval would raise the uninterrupted count to 11/20. Nine runs still have a later position below 2×. Keep the first interval in the primary result.
- On the full-request clock, 11/20 paired runs exceeded 2×. The case-level verdict uses the predeclared ratio of medians.

## Where the 3.04 → 6.87 ms increase came from

C9's combined bypass removed rotary application, concatenation and native SDPA simultaneously. [C10's paired interventions](C10_exact_attention/results/effects.csv) reproduced a combined 6.31 ms saving at 768 prior positions. SDPA alone saved 5.01 ms, positive in all nine blocks. Concatenation alone saved 0.47 ms, positive in six of nine and within the 1.39 ms maximum duplicate-control difference. The experiment cannot resolve a precise small effect for concatenation.

The full frozen graph grew by 3.90 ms from 47 to 768 positions. With concatenation omitted it still grew by 3.63 ms. With SDPA omitted the increase was only 0.58 ms. Those are changes between site medians, distinct from the paired interventions above. The [attention-only experiment](C10_exact_attention/results/levels.csv) then separated the repeated operand preparation from the products.

| Across 28 attention layers | 47 past | 768 past | Growth |
|---|---:|---:|---:|
| Native SDPA | 1.52 ms | 5.38 ms | 3.86 ms |
| Explicit math reconstruction | 1.48 ms | 5.31 ms | 3.83 ms |
| Supply FP32 K/V | 1.31 ms | 4.79 ms | 3.48 ms |
| Also supply expanded K/V | 1.17 ms | 3.41 ms | 2.24 ms |
| Also supply scaled K | 0.97 ms | 2.07 ms | 1.10 ms |

Within the explicit reconstruction, providing the prepared operands removed **2.73 of 3.83 ms of growth**, about 71%. At 768, the incremental paired median savings from supplying cast, expanded and scaled operands were 0.45, 1.51 and 1.30 ms respectively. Each won 9/9 paired blocks. These are cumulative bypasses with saved answers and separate medians. They cannot price a live implementation by simple addition. The [raw stages](C10_exact_attention/results/stages.csv) and [growth](C10_exact_attention/results/growth.csv) retain the controls.

**Why Expanded works.** The normal math path repeatedly converts historical half-precision K and V to float, presents two KV heads as twelve heads and scales K. Expanded does that work once on migration and prepares only the incoming position thereafter. It spends more storage to avoid rematerializing previous rows. Each step still reads the active history, forms attention scores and computes the weighted sum. Expanded also changes graph staging and the softmax call. The end-to-end improvement includes all these changes.

## Do the traces support this explanation?

The independent [kernel reconstruction](C10-profile.csv) measures one profiled decode per route and length. At 768, the sum for KV joining, casting, expansion and scaling was 2.889 ms in Pieces. Preparing and writing the incoming row took 0.327 ms in Expanded. The two score/value products changed very little, from 1.167 to 1.147 ms. In the [Pieces stage breakdown](C10-kernel_stages.csv), head expansion grew from 0.224 to 1.222 ms and scaling from 0.066 to 1.125 ms between 128 and 768. Those profiled kernels are diagnostic. Clean timings determine speedup.

| Prior positions | Route | DRAM read | DRAM written | Total traffic | Direct launches + graph launches |
|---:|---|---:|---:|---:|---:|
| 128 | Pieces | 4,002 MB | 97.9 MB | 4,100 MB | 505 + 29 |
| 128 | Expanded | 4,070 MB | 8.3 MB | 4,079 MB | 141 + 29 |
| 768 | Pieces | 4,452 MB | 538.0 MB | 4,990 MB | 505 + 29 |
| 768 | Expanded | 4,305 MB | 10.2 MB | 4,315 MB | 141 + 29 |

At 768 this is **98.1% fewer DRAM write bytes and 13.5% less total traffic**. Reads fell by 3.3%. At 128, reads actually rose. The four [Nsight ranges](C10-traffic.csv) exclude migration and have uncontrolled clocks and caches. This result does not measure per-kernel DRAM or establish savings at every position.

## Numerical evidence and its limits

- All 112 timed trajectories matched all 3,712 stock IDs, including 3,600 decode positions. The independent oracle matched C9 on every shared workload.
- Pieces, Bank and Expanded each passed 391 untimed decode checks across 13 prompts, including all layer attention outputs, appended FP16 keys and values, logits and greedy IDs. All 47 full-state checks per route passed. For Expanded these check prepared replicas and recovery of original FP16 KV. The 77 frozen comparisons also passed. Raw tensors are unavailable, so the recorded comparison flags are the evidence for bitwise equality.
- [Compact](C10_exact_attention/results/qualification.csv) failed on C1 request 2, output 2. Layer 0 attention differed and layer 1 prepared state changed. Both executions chose ID 5567. Compact was excluded from live measurements. The test changed grouping and strides together, so it cannot identify which triggered drift.
- Expanded costs **273 MiB per full-capacity slot** compared with 22.75 MiB FP16. Eight full Expanded slots would use 2,184 MiB for KV alone. One live request reached about 3,335 MiB of total PyTorch allocation. Multi-stream peak, graph ownership under interleaving, and timing under pressure remain open.

## Next decision

**Keep Expanded fixed and target prefill for short outputs.** If the first decode gap in each trial magically equaled the typical later gap, the 16-output case would still miss by 41.52 ms and 32 A by 4.61 ms. With decode unchanged, long-0 needs about 24.4% off its 186.08 ms first-token time. First measure all six 128-token chunks end to end, including host-visible terminal logits. Then compare WIDE with the [C4 stack control](C4-findings.md), charging state transfer and any runtime capture. The six chunks are dependent. The earlier batched MLP results on independent streams do not establish this saving on one prompt.

For competition, the next independent check is C8A adaptive with only the decoder changed. Use the same multi-request callback clock, interleave the eight cache owners, exercise prefix hits and slot reuse, and check exact IDs, worst first-decode stalls, TTFT, makespan and memory. The present experiment cannot certify a score.

## Reproduction

Run `python3 C10_audit.py` in this directory. It verifies the 54 files against the ZIP, compares the worker with the notebook, rebuilds ten result tables in a temporary directory and reads the four counter ranges. I corrected two report lookups in the notebook. The launcher wrote site before mode in each trace filename, and the stage classifier needed the trace's event array. The original ZIP, extracted results and worker remain unchanged. The restored tables are [C10-traffic.csv](C10-traffic.csv) and [C10-kernel_stages.csv](C10-kernel_stages.csv). Run `python3 C10_plot.py` with NumPy and Matplotlib to regenerate the figure.
