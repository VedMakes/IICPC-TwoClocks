# C3 · What changed the order of work?

[Notebook](../C3_exact_scheduling.ipynb) · [Output files](#notebook-outputs)

**Two policies reached the public latency ceiling. Neither sustained 2× on the held-out traces.** Keep the eight-slot Pieces path as the main control. Use the two-extra-token rule as a separate scheduling experiment. The clearest remaining question is whether native-length prefill can be accelerated with the same greedy output.

## Measurement audit

The audit reconstructed release times, FIFO admission, call positions, token counts, order, callback timing, primary metrics and makespans across all 192 timed trials. All 2,928 request instances and 44,424 emitted IDs matched the stored independent singleton oracle, including 38,871 IDs from the seven alternatives. Counts include repeated public and synthetic requests. All 64 policy–fixture combinations passed the timing guards. Both synchronous probes also matched. [Eight synthetic decode checks](#notebook-outputs) showed equal logits and KV. The archive contains no official hidden replay or judge IPC measurements.

| Policy | Public Burst | Public Pressure | Practice latency /40 | Traces ≥2× | Worst median |
|---|---:|---:|---:|---:|---:|
| fixed4 | 1.61× | 4.14× | 36.08 | 4/8 | 1.45× |
| fixed6 | 1.90× | 2.92× | 39.00 | 3/8 | 1.52× |
| fixed8 | 1.79× | 2.29× | 37.88 | 3/8 | 1.52× |
| finish2 | 2.09× | 2.17× | 40.00 | 2/8 | 1.62× |
| elastic | 1.72× | 2.03× | 37.23 | 2/8 | 1.67× |
| elastic2 | 1.94× | 2.03× | 39.39 | 2/8 | 1.56× |
| guarded2 | 2.04× | 2.24× | 40.00 | 3/8 | 1.63× |

## Q1 · Dynamic admission changed fewer model calls than expected

The development split selected fixed8 among fixed caps and guarded2 among dynamic policies. The metric averages min(1, speedup / 2) equally across traces. Guarded2 led 95.31% to 90.85% in development. On the four [held-out traces](#notebook-outputs), fixed8 led **95.10% to 91.08%** and had a faster median primary metric on all four. This compares entire policies. Guarded2 also changes completion priority and forecasts gaps.

Isolating the admission rule gives a different insight. Across 24 matched trials, elastic changed its target 130 times. Its per-step admissions differed from fixed8 in 14 trials. Yet **23 of 24 pairs issued identical sequences of request, operation and position**. In the [engine](../C3_exact_scheduling.ipynb), a target reduction never evicts active rows, and each round serves just one oldest prefill. Admitting a pending prompt later can leave its actual first forward unchanged. The data gives little evidence that this specific dynamic admission rule improves scheduling. It does not settle other adaptive designs.

The gap guard vetoed optional work 47 times. Of these, 15 occurred on public Burst, 31 on the 16-request Burst and only one on any Pressure fixture. A veto stops the remaining optional work for that step. The rule had little opportunity to protect Pressure. One outlier illustrates the limit of relying on a running cost estimate. In [fixed8 public Pressure, trial 3](#notebook-outputs), a 298 ms prefill call at step 34 fell inside a 453 ms steady gap. The other trial maxima were 191 and 194 ms. Host timestamps alone cannot identify the cause of this stall.

## Q3 · One win reproduced exactly, but its scope is narrow

Fixed4 cleared 2× in all 12 matched Pressure trials. It also delayed the first public long prompt to a median 3,891 ms TTFT, compared with 865 ms on fixed8. The numerical benefit to steady streams came with a substantial queueing cost. No tested policy cleared 2× on any synthetic Burst median.

The [C2 scheduling forecast](C2-findings.md) predicted that finish2 would move 33 decode calls after the last public Burst first token. The actual T4 runs did exactly that in all three trials. The production of all tokens still requires the same number of decode calls.

| Burst | Decodes through p95, fixed8 → finish2 | Median TTFT change |
|---|---:|---:|
| Public 12 | 190 → 157 | −688 ms |
| 8 edges | 54 → 54 | −106 ms |
| 16 waves | 273 → 273 | +51 ms |
| 24 queued | 136 → 136 | −52 ms |

The 24-request trace uses the 23rd TTFT. Counting through the last first token instead would give 142 decodes for both policies. On the 8-request trace finish2 never issued an extra call, and its execution order matched fixed8 in all trials. Treat the apparent 106 ms improvement as evidence of timing variability. On public Burst, finish2 also raised the median of per-run typical TTFTs from 1,564 to 1,894 ms even as p95 improved.

## Next experiment · Native-length prefill

Public Burst with fixed8 spent a median 7,635 ms in baseline decode calls through the p95 callback and 3,875 ms on Pieces. Corresponding prefill totals were 1,229 and 1,216 ms. On B16, Pieces needed 610 ms less TTFT to reach 2×. On B24 it needed 499 ms less. Both kept the same count of pre-p95 decoder calls under finish2.

A sensitivity calculation reduces every prefill call's recorded duration proportionally, recomputes every request's TTFT, reranks p95 and takes the median over trials. For fixed8, estimated reductions needed to reach 2× are **43% public, 48% B8, 35% B16 and 22% B24**. Halving prefill times would clear all four in this calculation, with only 21 ms to spare on B8. This is a target for investigation. It assumes identical work order, unchanged waits and other call costs, and that host call durations translate into removable latency. Actual GPU overlap and arrival decisions can change.

Before timing a new prefill path, reproduce the [C2 empty-history mismatch](#notebook-outputs). On identical buffers compare native eager, eager template, captured template and cache copy-out separately. Locate the first layer with unequal KV, check last-token logits and follow through later decoding. Keep ordinary prefill as the fallback for unvalidated cases. If it passes, hold scheduling fixed for the first timing comparison. This separates kernel improvements from work reordering.

[C4](C4-findings.md) measured the next prefill design with the request order held fixed.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[C3_exact_scheduling.ipynb](../C3_exact_scheduling.ipynb) → `C3_exact_scheduling.zip`

| Measurement | File in the export |
|---|---|
| Eight synthetic decode checks | `C3_exact_scheduling/results/preflight.json` |
| Unrounded measurements | `C3_exact_scheduling/results/traces.csv` |
| Selection and robustness | `C3_exact_scheduling/results/robustness.csv` |
| held-out traces | `C3_exact_scheduling/results/heldout.csv` |
| fixed8 public Pressure, trial 3 | `C3_exact_scheduling/results/fixed8-pressure-3.json` |

[C2_exact_performance.ipynb](../C2_exact_performance.ipynb) → `C2_exact_performance.zip`

| Measurement | File in the export |
|---|---|
| C2 empty-history mismatch | `C2_exact_performance/results/pieces_prefill-setup-1.json` |
