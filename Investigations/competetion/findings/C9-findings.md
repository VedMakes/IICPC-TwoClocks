# C9 · What keeps exact decode from staying above 2×?

[Notebook](../C9_performance_ceiling.ipynb) · [Output files](#notebook-outputs)

**The projections set most of the cost per token. Attention and cache operations explain most of the extra cost as the history grows.** For reliable 2×, first isolate the length-dependent work. For 3×, investigate projection traffic as well. C9 finds no general impossibility result.

![Live paired speedups and frozen replay time with the attention core bypassed](C9-length-effect.png)

## How reliable was 2×?

C9 measured a stock singleton against Pieces after stock prefill, six counterbalanced pairs on each of 14 requests. Each generated sequence followed its own greedy choices. All 168 sequences matched the independent reference, with 2,580 timed decode steps per engine. The median stock and Pieces times across run averages were 39.92 and 19.73 ms/token. The **median paired ratio was 2.049×**. The ratio of separate medians is a different statistic.

| Initial prompt | Requests | Stock ms/token | Pieces ms/token | Median paired speedup | Runs over 2× | Every step over 2× |
|---|---:|---:|---:|---:|---:|---:|
| 47–128 | 9 | 39.89 | 19.45 | 2.081× | 49/54 | 12/54 |
| 256–257 | 2 | 39.13 | 19.75 | 1.995× | 6/12 | 1/12 |
| 512–768 | 3 | 40.29 | 21.64 | 1.909× | 4/18 | 1/18 |
| All | 14 | 39.92 | 19.73 | 2.049× | 59/84 | 14/84 |

These bins were selected after seeing the tested lengths. The longest prompt is one request repeated six times. Workload identity and prompt length are confounded. The [archived C8B runs](#notebook-outputs) show similar absolute Pieces times on these same requests. From 128 to 512 to 768 tokens, the medians were 19.55, 21.52, 22.80 ms in C8B and 19.47, 21.17, 22.56 ms in C9.

At the [individual step level](#notebook-outputs), 1,510/2,580 pairs exceeded 2× (58.5%). The corresponding 16-token windows reached 72.1%. These windows overlap. Each ratio compares the same output position in two sequential runs. A single spike can break a perfect sequence.

## What did baseline drift do?

Every long-prompt win came when stock averaged **47.02–50.08 ms/token**. In those same four runs Pieces took 21.62–22.46 ms/token. With stock fixed at the overall median of 39.92 ms, zero of the 18 long runs clears 2×. The observed four wins depended on a slow reference. The absolute rise in Pieces time with length is also real in these data.

Holding stock at each request's own median changes the total from 59 to 52 wins and the p95 ratio from 2.61× to 2.24×. Holding Pieces at its own medians gives 57 wins. Within-request stock log-time variance was 16.7 times Pieces variance. The covariance term matters, so this ratio cannot be read as a percentage of speedup explained. See [sensitivity](#notebook-outputs) and [variance](#notebook-outputs).

The [round medians](#notebook-outputs) declined from 2.099× to 2.009× while Pieces rose from 18.93 to 19.81 ms/token. [Telemetry](#notebook-outputs) recorded 52°C before round 1 and 76°C at the end. The samples are too sparse to identify throttling or another cause.

## What changes with length?

The frozen graph uses the original pending token and exact prefix. A bypass substitutes a recorded output at each layer, keeping the downstream operands fixed. The following are medians of nine trials, each averaging three replays, in milliseconds of CUDA stream time. The four sites ran in a fixed order.

| Past tokens | Full | Reuse rotary, KV append and SDPA outputs | Reuse all attention including projections | Reuse all linear outputs | Reuse entire MLP |
|---:|---:|---:|---:|---:|---:|
| 47 | 18.95 | 15.98 | 14.06 | 5.02 | 8.93 |
| 140 | 19.61 | 16.03 | 13.90 | 5.23 | 9.47 |
| 257 | 20.54 | 16.03 | 14.12 | 5.85 | 9.62 |
| 768 | 22.77 | 16.05 | 14.29 | 8.36 | 12.50 |

The spread of the four full medians was **3.82 ms**. With only the rotary application, KV append and SDPA bypassed, the spread fell to **0.067 ms**. The same length penalty remained with all projections removed. This is the strongest evidence for where to look. It does not distinguish cache concatenation from attention, grouped-head expansion, conversions or other intermediate operations.

The 0.067 ms spread is smaller than the experiment's noise. The duplicate full replay had a maximum absolute paired difference of 3.77 ms at the tie site. The combined KV and SDPA bypass cleared the notebook's noise screen at three of four histories. The tie site missed it. The all-linear and entire-attention bypasses cleared it at all four. Bypasses use saved answers, change memory traffic and are not deployable methods. Do not sum independent savings.

## How much work is still in the projections?

Across histories, bypassing all linear projections saved **14.06–14.55 ms** in the median paired trial, or 63–74% of the full frozen graph. The three MLP projections alone saved 9.01–10.41 ms. The MLP still offers the largest absolute opportunity. Its cost varied little compared with the attention core's increase from 3.04 to 6.87 ms. See [counterfactuals](#notebook-outputs).

An independent kernel breakdown verifies all 197 FP16 projection launches using their layer positions, names and grids. At the 140-token history, their GPU durations sum to 13.71 ms for stock and 13.83 ms for Pieces. The latter includes 9.70 ms of gate, up and down, 2.24 ms of vocabulary projection and 1.90 ms of Q/K/V/O. These are profiled kernel times, distinct from clean wall time and from memory transfer time.

The [isolated projection bank](#notebook-outputs) took 19.78–21.27 ms for all linear layers. That exceeds the in-model bypass savings. Its grouped execution order, held intermediates and repeated sweeps constitute a different workload. Logical throughput varied from about 65–68 GB/s for K or V, 109–116 for the vocabulary projection, 157–165 for gate/up, and 186–199 for down. Small matrices have low effective rates and small absolute costs. The projection bank cannot be added to the residual to predict actual latency.

## What did graph replay save?

At the tie history the [profiler](#notebook-outputs) saw 1,562 stock dispatches and 505 individual kernel launches plus 29 graph launches for Pieces. The number of GPU kernels stayed close at 1,562 and 1,560. The device activity union was similar at 17.36 and 18.06 ms. Idle time inside the profiled device span fell from 49.91 to 7.90 ms. The profiler increased wall time, so those 42 ms cannot be claimed as live savings. The evidence supports a reduction in gaps between GPU operations.

In [clean single-call measurements](#notebook-outputs), moving from Pieces to one fixed graph saved a median paired 1.49, 0.97, 0.59 and 0.25 ms in order of increasing history. At 768 positions the fixed graph won only 7/12 comparisons. Its median wall time was 21.89 ms against Pieces at 21.91 ms. Building the complete graph took 151–258 ms per history including warmup. The single-call wall experiment and the three-replay stream experiment above have different timing boundaries.

A ready scalar readback took only 0.05–0.08 ms. The 17–21 ms host wait after submitting a fixed graph mostly covers outstanding GPU work. Subtracting it from end-to-end latency would double-count computation. Separately, the archived [C8A scheduler estimate](#notebook-outputs) credits all in-step time outside calls. Public Burst and Pressure improve by a median of 0.11% and 0.31% per trial when order stays fixed. Reordering requests is a different intervention.

## The hardware counters changed the ceiling estimate

Both [Pieces](#notebook-outputs) and [projection bank](#notebook-outputs) returned one complete Nsight Compute range at the 140-token C1 history. The ranges ran in separate processes with clocks and caches uncontrolled. Decimal GB are used throughout.

| One measured range | DRAM reads | DRAM writes | Total |
|---|---:|---:|---:|
| Pieces decode | 3.9873 GB | 0.1063 GB | 4.0936 GB |
| Projection bank | 3.9823 GB | 0.0037 GB | 3.9861 GB |

The [logical projection parameters](#notebook-outputs) occupy **3.0873 GB**, including biases and one vocabulary matrix. Projection-bank reads exceed this by 0.8951 GB or 29.0%. The excess is already present in the projection-only range. C9 cannot attribute those bytes to a particular matrix or distinguish repeated loads, operand traffic and counter behavior. The ranges cannot be subtracted to price attention. One measurement at 140 positions cannot predict traffic at 768.

The original weight-only scenario gave 9.65 ms at 320 GB/s. Using the observed full-token traffic instead gives **12.79 ms** at that same assumed rate. For a representative live stock time of 39.92 ms, 3× allows 13.31 ms. Moving 4.094 GB in that time requires **307.6 GB/s** averaged over the entire step. At the measured large-copy rate of 237.6 GB/s the same arithmetic gives 17.23 ms. Device copy is a reference workload with a different read/write mix. Neither scenario is a universal upper bound. Transfer and arithmetic can overlap.

The 49.60 ms fixed-history stock clock at the tie would give a much easier 16.53 ms budget for 3×. This is why the live reference matters. In a separate comparison, even substituting *all* attention outputs left 13.90–14.29 ms of frozen stream time across sites. That exceeds the representative 13.31 ms target before adding a live readback. Reaching sustained 3× looks difficult without changing projection cost or how often the matrices travel through memory.

## What would be enough?

Holding each observed stock time fixed, the uniform saving calculation subtracts the same number of milliseconds per token from Pieces. This is a sensitivity exercise with no assumed implementation.

| Saving per token | Runs over 2× | Positions over 2× | Runs over 2× at every position | Runs over 3× |
|---:|---:|---:|---:|---:|
| 0 ms | 59/84 | 1,510/2,580 | 14/84 | 0/84 |
| 1 ms | 76/84 | 2,116/2,580 | 31/84 | 1/84 |
| 2 ms | 80/84 | 2,341/2,580 | 49/84 | 3/84 |
| 3 ms | 84/84 | 2,496/2,580 | 64/84 | 8/84 |

The worst sequence average needed 2.842 ms to reach 2×. The worst individual step needed 6.536 ms. It occurred in a 128-token Pressure request. At the median, reaching 3× needed 6.227 ms off the run average. A speedup confined to long histories cannot remove short-history outliers. All these figures describe local decode after prefill, independently of the competition's TTFT, gaps and judge receipt clock.

## Next experiment

1. **Start with long-history attention.** Randomize history order. At 128, 256, 512 and 768 positions, hold the exact pending token and prefix fixed. Compare native execution, supplying prejoined K/V only, supplying the SDPA output only while retaining cache construction, and bypassing both. Keep the same shape and stride, a duplicate control and the C1 tie regression. Collect separate traffic ranges at 128 and 768. This determines whether to prioritize cache storage or the attention implementation.
2. **Use a concrete target.** At 768 the measured 22.56 ms live median needs about 2.60 ms of savings to clear 2× against 39.92 ms stock. Test a real implementation on growing histories with fresh requests and all IDs checked. Also measure worst steps and repeat the C8A replays before inferring competition gains.
3. **For 3×, localize the extra reads.** Repeat counters separately for gate/up, down, Q/K/V/O, the vocabulary projection and a matched-size streaming read control. Compare the original layer order with the grouped bank. Establish whether the 29% read excess is repeatable and reducible before treating any part as available savings.

## Verification

The original audit checked all 71 archived files and compared workloads and oracles with C8B. It checked live IDs, clocks, rotation, lengths, four recorded bitwise gates, 44 frozen checks, Nsight byte fields and launch shapes and durations. Raw tensors were not archived. Bitwise comparisons rely on the worker’s recorded checks.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[C9_performance_ceiling.ipynb](../C9_performance_ceiling.ipynb) → `C9_performance_ceiling.zip`

| Measurement | File in the export |
|---|---|
| individual step level | `C9_performance_ceiling/results/continuous.csv` |
| sensitivity | `C9_performance_ceiling/results/sensitivity.csv` |
| variance | `C9_performance_ceiling/results/variability.csv` |
| round medians | `C9_performance_ceiling/results/rounds.csv` |
| Telemetry | `C9_performance_ceiling/results/telemetry.jsonl` |
| counterfactuals | `C9_performance_ceiling/results/counterfactuals.csv` |
| isolated projection bank | `C9_performance_ceiling/results/projections.csv` |
| profiler | `C9_performance_ceiling/results/timeline.csv` |
| clean single-call measurements | `C9_performance_ceiling/results/boundaries.csv` |
| C8A scheduler estimate | `C9_performance_ceiling/results/scheduler.csv` |
| Pieces | `C9_performance_ceiling/results/ncu-pieces.csv` |
| projection bank | `C9_performance_ceiling/results/ncu-linear.csv` |
| logical projection parameters | `C9_performance_ceiling/results/accounting.json` |

[C8B_lookup_verification.ipynb](../C8B_lookup_verification.ipynb) → `C8B_lookup_verification.zip`

| Measurement | File in the export |
|---|---|
| archived C8B runs | `C8B_lookup_verification/results/runs.csv` |
