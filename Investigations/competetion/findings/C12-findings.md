# C12 · The pause rule fixed P10. What should we freeze?

[Notebook](../C12_final_experiments.ipynb) · [Earlier serving results](C11-findings.md#serving) · [Output files](#notebook-outputs)

**Provisional competition choice — Adaptive + WIDE + Expanded with the any-chunk pause permission.** Keep the same policy with Pieces in place of Expanded as a future decoder ablation. Use original Expanded to isolate the scheduling effect. C12's Adaptive arm has the original veto, so a direct comparison of any against Adaptive changes two mechanisms. No submission engine was changed.

## Serving

All worker and audit phases completed on the T4. The extracted files matched all 624 archived entries. Across 240 scheduler, 192 extension and 576 isolated trials, 88,748 emitted IDs matched the independent oracle. All 2,156 strict decode checks passed. Timed checks certify IDs on these inputs. The separate probes check internal values on selected histories.

| Policy | Core local /70 | Core ≥2× | Additional ≥2× | Public Burst p95 TTFT | Public Pressure gap | P10 gap |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive with Pieces | 69.505 | 6/8 | 3/7 | 4,776 ms | 162.37 ms | 137.80 ms |
| Original Expanded | 69.815 | 7/8 | 3/7 | 4,464 ms | 150.67 ms | 133.38 ms |
| First chunk | 70 | 8/8 | 2/7 | 4,458 ms | 150.19 ms | 127.78 ms |
| Any chunk | 70 | 8/8 | 3/7 | 4,374 ms | 133.95 ms | 127.02 ms |

- **The forecast diagnosis held up.** Original Expanded took the full chunk at P10 step 12 on every repetition. Both variants paused it every time. Any reduced that interval's median maximum across steady streams from 133.38 to 117.96 ms. The new worst gap came at step 2, when two WIDE calls ran between callbacks. The resulting 127.02 ms median left only 1.43 ms to spare against 2×.
- **Later chunks matter.** Public Pressure improved by 16.72 ms with any, versus 0.48 ms with first. The separate extension worker reproduced the improvement for any at 16.45 ms. Public Pressure TTFT rose about 92 ms under any while total makespan changed by only 2 ms in the main comparison.
- **Burst trade-off.** B16 p95 TTFT rose from 5,845 to 6,391 ms under any. The median pause count went from 3 to 14. All three matched comparisons lost despite still earning full points. B8 also slowed.
- **External validity.** All seven additional traces passed exactness and guards. Applying the same per-trace cap descriptively gives 32.208/35 for Expanded, 32.181 for any and 31.049 for first. These schedules are unscored. The near tie gives no clear generalization advantage to any over Expanded. Sparse produced identical operation sequences for the three policies across all nine runs. Its variable ratios cannot be credited to the veto change.

## Which extensions earned a place?

| Mechanism | Evidence | Decision |
|---|---|---|
| Interruptible Gate6 | On eight long requests, Expanded, band serial and band6 took 139.24, 110.63 and 108.86 ms respectively. Public Pressure moved from 150.38 to 151.20 ms with band6. | Most of the long stress gain came from the layer schedule. Keep for specialized testing. |
| Combined | On eight long requests the gap fell to 107.94 ms, but TTFT rose about 143 ms relative to Expanded. On public Pressure it narrowly lost to any. | Incomplete suite coverage. Keep the simpler control. |
| Terminal reuse | Six median hits on duplicate-heavy traffic cut Burst TTFT by 25.4%. B24 had one hit. | Strong when duplicates coexist. Evaluate with any before adoption. |
| Tight Expanded | Public Burst saved about 1,182 MiB with roughly 0.1% primary time penalty. On eight long requests the saving was only 58 MiB. | Good memory option for mixed lengths. The changed strides require qualification. |
| Additional tails and 127 split | Extra widths helped waves, opaque and B24. Sparse was noisy. Splitting 127 fired on Turn and P24 with small, mixed effects. | No universal default justified. |

## Isolated prompts and hardware

Trim6 improved time to first token over WIDE + Expanded in 72/72 pairs, saving 19.61 ms at the paired median. It saved 3.86 ms over Gate6 and 3.15 ms over Trim4. The median of nine full-request speedups was 1.940×. It cleared 2× on three cases against stock and two different cases against the independently timed identical stock implementation. No case cleared against both. The fixed-budget cuts are correlated timestamps from the same 64-output runs.

The aligned gate and up inputs matched at every tested width from two to six. A one-FP16-element storage offset at width four changed 61,193,145 of 256,901,120 values (23.82%), affecting both projections in all 28 layers. The other four shifted widths matched. This diagnostic used one prompt and never enabled a timed route. Preserve the qualified allocation and stride geometry when moving code. Dispatch needs a trace before attributing the effect to a specific algorithm.

At 768 positions, the full frozen projection replay read 3,964 MB for 3,087 MB of logical parameters. Gate/up had the largest isolated absolute excess at 399 MB. The vocabulary head had the highest ratio at 1.55×, or 257 MB above logical weight size. These are separate Nsight ranges with uncontrolled caches, including operand traffic. They do not add exactly and cannot establish how many bytes can be eliminated.

[C13](C13-findings.md) reports the subsequent validation of the frozen policy. These conclusions apply to local measurements. The hidden competition suite remains unknown.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[C12_final_experiments.ipynb](../C12_final_experiments.ipynb) → `C12_final_experiments.zip`

| Measurement | File in the export |
|---|---|
| Board | `C12_final_experiments/results/board.csv` |
| Per-trace medians | `C12_final_experiments/results/traces.csv` |
| Additional schedules | `C12_final_experiments/results/fresh.csv` |
| Top gaps | `C12_final_experiments/results/top_three.csv` |
| Extension medians | `C12_final_experiments/extensions/traces.csv` |
| Paired comparisons | `C12_final_experiments/extensions/contrasts.csv` |
| Paired prefill | `C12_final_experiments/single/paired.csv` |
| Case totals | `C12_final_experiments/single/cases.csv` |
| Matched output budgets | `C12_final_experiments/single/matched_budget.csv` |
| Geometry | `C12_final_experiments/diagnostics/geometry.csv` |
| Traffic | `C12_final_experiments/diagnostics/traffic.csv` |
