# C6 · Which scheduler should get the faster decoder?

[Notebook](../../C6_selective_scheduling.ipynb) · [Worker](C6_selective_scheduling/c6.py) · [Raw results](C6_selective_scheduling/results/) · [Audit](C6_audit.py) · [Scores](C6-scores.csv) · [Decode sensitivity](C6-sensitivity.csv)

**Keep two controls for C7.** WIDE with prefix snapshots, prompt ordering and selective scheduling (`prefix_order_select`) led on the eight core workloads at **39.55/40**. Its simpler counterpart `prefix_order` earned **39.31/40** and has the smaller estimated gap to 2× if singleton decode gets faster. Both cleared all three stress tests at the median.

![C6 measured speedups and fixed-order sensitivity](C6-paths.png)

## What the timing results establish

I checked the archive against the extracted files, the worker and summarizer against the notebook, and the common workloads and oracle against C5. I reconstructed releases, FIFO admission, ordering, skip protection, bonus eligibility, token positions, callback limits, ID sequences, guards and primary metrics. Every one of **243,984 timed token IDs** matched the stored singleton reference across 16,524 request instances and 1,122 trials. All 374 policy–workload pairs passed the guards. All 34 local latency scores reproduced. The separate checks passed 60 WIDE cases, 29 prefix cases, 51 additional route checks and 768 strict history positions. Counts include repeats. No hidden workloads or judge IPC timings are available.

| Policy | Burst /20 | Pressure /20 | Local /40 | Core ≥2× |
|---|---:|---:|---:|---:|
| WIDE | 18.76 | 19.46 | 38.22 | 3/8 |
| Prefix | 19.21 | 19.44 | 38.64 | 4/8 |
| Prefix + FINISH2 | 19.25 | 19.20 | 38.44 | 5/8 |
| Prefix + CLOSE2 | 19.30 | 19.45 | 38.76 | 5/8 |
| Prefix + Slack + CLOSE2 | 20.00 | 17.57 | 37.57 | 5/8 |
| Prefix + select | 19.52 | 19.35 | 38.87 | 6/8 |
| Order + select | 19.48 | 19.60 | 39.09 | 4/8 |
| Prefix + order | 19.56 | 19.75 | 39.31 | 5/8 |
| **Prefix + order + select** | **19.95** | **19.60** | **39.55** | **6/8** |

All rows use the same Pieces decoder. Admission stays FIFO. Order prioritizes started prompts, then prompts skipped three times, then the smallest output budget with longer prompts first on ties. Select forecasts two decode sweeps before allowing an extra prompt chunk or an immediate completion. [Worker decisions](C6_selective_scheduling/c6.py#L553) · [Full board](C6_selective_scheduling/results/board.csv)

### Adding select to prefix + order

| Workload | Fixed, ms | Selective, ms | Selective speedup over stock | Margin to 2×, ms |
|---|---:|---:|---:|---:|
| Public Burst | 4,769.9 | 4,628.7 | 1.979× | −49.7 |
| B8 | 1,375.6 | 1,254.1 | 2.088× | +55.3 |
| B16 | 6,130.8 | 5,908.6 | 2.138× | +407.0 |
| B24 | 3,583.3 | 3,471.1 | 2.308× | +533.9 |
| Public Pressure | 183.7 | 189.8 | 2.270× | +25.6 |
| **P10** | **133.5** | **137.7** | **1.842×** | **−10.9** |
| P16 | 157.7 | 161.7 | 2.419× | +33.9 |
| P24 | 150.4 | 178.6 | 2.048× | +4.2 |
| B12 unique, stress | 2,245.3 | 2,153.2 | 2.426× | +458.5 |
| B14 switch, stress | 2,700.4 | 2,602.9 | 2.181× | +235.3 |
| P14 slots, stress | 187.9 | 190.9 | 2.348× | +33.2 |

Selective scheduling improved all six Burst medians and worsened all five Pressure medians versus the same ordered prefix policy. It won 17/18 Burst pairs and 4/15 Pressure pairs by trial index. B8 crossed the cap. P24 lost 28.3 ms of headroom and cleared 2× in only one of three individual pairings. The rule uses the ratio of separate medians. Stock P24 varied from 287.5 to 373.3 ms. The leader's margin over second place is only 0.24 points. Scoring each repetition separately as a sensitivity check changes the winner on repetition one. These workloads have informed prior design decisions, so the leaderboard is exploratory.

## What moved the callbacks

**Ordering interacts with selective scheduling.** Against `prefix_select`, enabling order costs 259 ms on public Burst but saves 195 ms on B8, 326 ms on B16 and 477 ms on the unique B12 workload. Public Burst's equal output budgets give the longer-prompt tiebreaker considerable influence. The first completions of prefill on trial one changed from b0, b1, b2 to b1, b2, b5. The median decode count through p95 rose from 178 to 190. On B8 it fell from 53 to 38. Request 8106 set p95 in place of 8107. All four comparisons use the same cache and arithmetic settings. [Request ledger](C6_selective_scheduling/results/requests.csv)

**The C5 scheduling prediction held up.** On public Burst, prefix, prefix + CLOSE2 and prefix + FINISH2 ran 190, 183 and 157 decodes through p95 respectively, exactly as forecast. Median TTFT at p95 was 4,623, 4,439 and 3,940 ms. FINISH2 spent 42 extra calls and raised the median of typical TTFTs from 1,490 to 1,815 ms. Makespans were 6,652, 6,606 and 6,674 ms. Much of the gain comes from shifting work past p95.

**The stress test exposes a real cost to retiring requests.** P14 held all eight slots busy. The four arms below share FIFO prompt order and prefix reuse. Visit [retirements](C6_selective_scheduling/results/retirements.csv) for each successor's actual wait.

| P14 policy | Bonus calls | Slots freed by bonuses | p95 TTFT, ms | Worst gap, ms |
|---|---:|---:|---:|---:|
| Prefix | 0 | 0 | 3,036 | 194.2 |
| + FINISH2 | 19 | 4 | 2,579 | 233.1 |
| + CLOSE2 | 6 | 4 | 2,876 | 200.4 |
| + select | 1 | 1 | 2,836 | 183.0 |

The 2× threshold was 224.2 ms. FINISH2 and CLOSE2 freed the same number of slots with very different costs. Select also changed prefill pace. The ordered leader used both optional actions on public Burst, B16 and P14. On B14 switch it advanced once per trial and never retired. The unordered prefix selector did both on B14. C6 lacks ordered versions of the advance-only and retire-only policies, so the individual contributions of these actions under the winning order remain open.

## P10 accounts for 88% of the missing points

No policy reached 2× on P10. The best median ratio was 1.900× from `prefix_order`. On the winning combined policy, about 0.395 of the missing 0.449 points come from P10 and 0.054 from public Burst. P10 has no prefix hits. Its full-credit line was **126.84 ms**.

| P10 trial, step 10 | Internal limit | Forecast if advanced | Decision | Actual maximum among forecast intervals | Worst scored gap in run |
|---|---:|---:|---|---:|---:|
| 1 | 140.67 | 136.32 | Advance | 138.27 | 138.27 |
| 2 | 135.49 | 137.90 | Hold | 120.32 | 137.74 |
| 3 | 140.11 | 135.63 | Advance | 137.33 | 137.33 |

In trials one and three, four decodes plus a one-token tail and a 128-token chunk occupied the worst gap. The predictor was within 2 ms. It allowed a gap above the retrospective scoring target. In trial two, the veto worked locally. A later interval containing five decodes and one ordinary prefill took over as the maximum.

Considering only observed intervals with at most one prefill gives per-run maxima of 133.79, 137.74 and 134.51 ms. All three exceed the target. Filtering windows cannot predict the new schedule after changing a veto. It does show why a better estimator alone is unlikely to solve P10. The simpler ordered arm encountered five decodes and one prefill in its worst interval in all three trials. [Worst intervals](C6-worst-intervals.csv) · [Forecast log](C6_selective_scheduling/results/decisions.csv)

## Hardware experiments

**Full-forward prefill capture passed its sampled state checks.** Fourteen full-forward shapes and three segmented 32-token shapes passed three probes apiece, including a repeated seed and follow-up operation. The empty-history 32-token synchronized median fell from 53.86 ms for WIDE's native fallback to 25.06 ms for segmented capture and 24.28 ms for full capture. The full graph at 640 cached positions plus a terminal 128-token chunk took 33.67 ms against WIDE's 31.94 ms. Live WIDE, tail32 and outside scored 38.22, 38.17 and 38.16. The ordered leader has no direct full-graph or 32-only counterpart. Target the 32-token case first if combining routes. [Synchronized measurements](C6_selective_scheduling/results/sync_prefill.csv)

**Independent batched GEMV is worth a full-model test.** The expanded-weight `torch.bmm` matched all 45 projection cases at three layers across three matrices and five widths. Thirty-six cases had multiple vectors. Blocking output rows at 512 passed 15/45 and blocking at 1,024 passed 22/45. Both blocking variants were slower at every tested width in the aggregate. The five timing blocks reuse each numerical check.

| Vectors | Summed singleton µs | Summed BMM µs | Saving |
|---:|---:|---:|---:|
| 1 | 355 | 349 | 1.6% |
| 2 | 699 | 677 | 3.2% |
| 4 | 1,416 | 1,339 | 5.4% |
| 7 | 2,672 | 2,435 | 8.9% |
| 8 | 3,064 | 2,808 | 8.4% |

Each time is the median across sampled layers of the sum of the three projection medians. The singleton microbenchmark concatenates outputs. Live Pieces does not pay that same assembly cost. The 1-vector saving illustrates this confound. No evidence here proves physical weight reuse or full-model numerical agreement. The P10 critical rounds include widths **5 and 6**, both missing from the probe. [Projection table](C6-projection-summary.csv) · [Worker](C6_selective_scheduling/c6.py#L1192)

## C7 decision

**First measure exact decode latency with both ordered controls.** Estimate a uniform saving per decode by subtracting it from every contributing decode, including extras, reranking all first-token times or steady gaps within a replay, then taking the three-run median. Keep the order, release times and stock baseline fixed. This gives targets for a live experiment. Faster code may change arrivals, graph eligibility and scheduling decisions.

| Control | Public Burst | B8 | P10 | Largest saving needed per decode across all core workloads |
|---|---:|---:|---:|---:|
| Prefix + order | 0.964 ms | 1.351 ms | 1.333 ms | **1.351 ms** |
| Prefix + order + select | 0.261 ms | Already ≥2× | 2.622 ms | **2.622 ms** |

1. Start with the simpler ordered arm. Aim for 1.5 ms off the median decode as an initial engineering target. Isolate input staging, KV updates, graph replay boundaries, attention, vocabulary projection, argmax and host-ready callbacks. Charge copies and preserve immediate emission. Repeat on the selective leader.
2. Validate BMM at every width 2–8, especially 5 and 6. Compare the actual Pieces path with an assembly-matched control. Retain synchronous tie fixtures, private KV, peer changes and full histories. Only time live policies after state checks.
3. If one mandatory prefill still dominates Pressure, test a single interruption between layers with the original token geometry and measure the first-token cost. Add the missing ordered action ablations. Check fresh geometries and more paired repetitions before selecting a final scheduler.
4. Exact prompt and continuation reuse remains a Burst opportunity. The leader encountered two repeated first decisions and ten repeated decode decisions by public Burst p95 in every trial. P10 had zero. These are duplicate positions with the same complete prompt, not guaranteed removable time.

## Reproduce

Run `python3 C6_audit.py` beside this file, then `python3 C6_figure.py` with Matplotlib. The audit writes [per-trial metrics](C6-trial-audit.csv), [scores](C6-scores.csv), [critical intervals](C6-worst-intervals.csv), [decode targets](C6-sensitivity.csv) and [projection results](C6-projection-summary.csv). It reads saved events and performs no inference.
