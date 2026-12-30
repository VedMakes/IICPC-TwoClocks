# C7.1 · Split prefill clears P10, and batch growth changes the worst gap

[Notebook](../C7_exact_decode.ipynb) · [Output files](#notebook-outputs)

**Split prefill was the only policy to clear 2× on P10.** It reached 20/20 on the four local Pressure workloads. It also delayed first tokens on six of seven Burst workloads relative to the same ordered prefix scheduler. Independent batched MLP projections preserved every tested token and made an established group slightly faster. Adding a decoder to the group delayed the next callback for existing streams in 456 of 465 matched observations.

![Measured changes in streaming gaps from splitting prefill and batching MLP projections](C7-streaming.png)

## What ran

The revised [full run](#notebook-outputs) completed on one T4 without a retry. The earlier CUDA failure did not recur. Multiple setup changes went in together, so the original cause remains open.

The audit compared extracted files with the ZIP, matched the worker and summarizer to the notebook and confirmed that the common workloads and oracle agree with C6. It reconstructed callback order, token positions, releases, admissions, the eight-commit limit, split ownership, same-replay continuation hits, deadlines, primary clocks and timing guards. Across 858 trials, 12,276 request instances and 181,038 committed IDs, every sequence and count matched the saved singleton oracle. All 286 policy–workload pairs passed the timing guards. All 22 scores reproduced.

The checks cover repeated IDs and sampled histories on this pinned stack. The independent audit uses the archived GPU oracle. The local score uses four Burst and four Pressure workloads. The other five workloads are stress tests. The private traces and judge-side IPC are unmeasured.

## One policy for the entire suite

| Policy | Burst /20 | Pressure /20 | Total /40 | Core ≥2× |
|---|---:|---:|---:|---:|
| Ordered prefix control | 19.48 | 19.48 | 38.95 | 4/8 |
| Ordered prefix + select | 19.83 | 18.53 | 38.35 | 5/8 |
| Advance only | 19.87 | 18.51 | 38.38 | 5/8 |
| Retire only | 19.44 | 19.54 | 38.98 | 4/8 |
| Fixed BMM | 19.54 | 19.32 | 38.86 | 4/8 |
| Select + BMM | 19.90 | 18.65 | 38.55 | 5/8 |
| Select + calibrated decoder + 32-token tails | **19.91** | 18.92 | 38.83 | 5/8 |
| Split prefill | 18.38 | **20.00** | 38.38 | 5/8 |
| Ordered prefix + 32-token tails | 19.44 | 19.70 | **39.13** | 5/8 |

Combining the best family scores after the fact gives 39.91/40. This is a diagnostic comparison only. The rules prohibit inferring cohort membership or fixture identity from arrival patterns, IDs or benchmark clues. A real policy must decide from the available work and observed performance.

**C6 comparison.** The C6 leader fell from 39.55 to 38.35 in this session. P24 accounts for about 1.05 points of the decline. Its optimized median gap went from 178.62 to 180.10 ms, while stock went from 365.74 to 284.21 ms. This moved the full-credit line down by 40.77 ms. C7's P24 stock runs were 349.54, 284.21 and 281.42 ms. On the same metric, P14 stock fell from 448.33 to 332.38 ms. Favor same-session differences in milliseconds. The top policy changes when each repetition is scored separately. [C6 findings](C6-findings.md) · [C7 trials](#notebook-outputs)

## What split prefill actually changes

[Split](../C7_exact_decode.ipynb) keeps a 128-token chunk intact and pauses after 14 of 28 layers when four to six decoders are active and the chunk needs computation. The next step serves decoders before resuming that same prompt. The cache stays private until the chunk completes. The [route checks](#notebook-outputs) include intervening decode work.

| Pressure workload | Ordered prefix gap, ms | Split gap, ms | Split vs stock | Headroom to 2×, ms |
|---|---:|---:|---:|---:|
| Public | 186.88 | 145.73 | 2.797× | +58.10 |
| P10 | 135.30 | 122.08 | 2.087× | +5.30 |
| P16 | 156.61 | 122.09 | 2.945× | +57.67 |
| P24 | 149.00 | 137.89 | 2.061× | +4.21 |
| P12 stress | 189.53 | 147.74 | 2.994× | +73.41 |
| P14 stress | 184.83 | 206.23 | 1.612× | −40.04 |

Two effects show up in the worst intervals.

- **P10 isolates a shorter interruption.** All three ordered runs had five decode calls and a full 128-token prefill in the worst gap. All three split runs had five decode calls and the first half of a chunk. The split gaps of 125.26, 118.98 and 122.08 ms all cleared the 127.37 ms median-based line. The worst output shifted from position 10 to 11.
- **P24 exposes a change in concurrency.** Both schedules encountered a native 32-token tail in their worst interval. The control had five decodes there and split had four. On P12 the critical 65-token tail stayed the same while the decode count fell from seven to five. Delaying prompt completion changes how many requests start decoding together. P12 p95 first-token latency rose from 3.44 to 4.43 seconds.
- **P14 exposes a limit.** Seven decodes and a native 32-token tail remained in the worst interval in all three split runs. Capturing that tail alone moved the worst gap to a full chunk, with a 179.83 ms median against a 166.19 ms target. No C7 policy reached 2× on P14.

**The cost on Burst is measurable.** B8 had 49 decode calls through p95 under ordered prefix reuse and 64 with splitting. First-token p95 rose by 315 ms. B16 rose by 509 ms and B12 unique by 788 ms. B12 unique makespan rose only 43 ms. The extra waiting largely comes from which work happens before the last first token. [Paired results](#notebook-outputs)

## What survived exactness in the MLP

The [BMM path](../C7_exact_decode.ipynb) stacks singleton MLP inputs as independent matrix products with an expanded shared weight view. Attention histories stay independent. A serial packing control uses the same schedule and separate projections. The [projection tests](#notebook-outputs) found 360/360 exact BMM observations across three layers, three projections, widths 1–8 and five blocks. All 388 [BMM decoder checks](#notebook-outputs) matched logits and KV bitwise. Fixed and selective BMM grouped 7,290 and 7,223 live IDs respectively. This demonstrates exactness on the tested paths. Hardware weight traffic was not measured.

At width eight, the [matched synthetic sweeps](#notebook-outputs) took 20.32 ms per ID for WIDE, 19.54 for serial packing and 19.33 for BMM. The first ID took 19.65 ms for WIDE and 138.06 ms for BMM. In [live sweeps](#notebook-outputs) the corresponding per-ID medians were 20.99, 20.94 and 20.37 ms. The group runs through the layers before the first vocabulary projection can commit.

### The effect of changing group size

For a stream in successive sweeps, the gap equals the time between sweep starts plus the change in that stream's callback offset from the start of its sweep. A long first callback can largely cancel across identical groups. A larger next group moves it later.

The matched callback audit pairs every consecutive decode-to-decode interval for the designated streams in all six Pressure workloads. It matches trial index, request, output position, and both steps' request order, call sizes and positions across three fixed policies. It excludes the initial prefill-to-decode transition. Entries share sweeps and are correlated. These are descriptive medians of within-pair differences.

| Next group | Intervals | BMM minus WIDE, ms | BMM minus serial packing, ms |
|---|---:|---:|---:|
| Grew by one | 465 | +16.75 | −1.97 |
| Same streams in order | 1,269 | −1.62 | −1.43 |
| Same size, changed members | 114 | +1.53 | −1.86 |
| Shrank | 348 | −18.33 | −1.40 |

On P10 trial one, request 8200 saw the gap to output 9 rise from 115.57 to 129.82 ms when the group grew from four to five. On the next token it shrank to four and the gap fell from 135.30 to 114.81 ms. The slowest gap moved one token earlier. The median growth penalty stayed positive in every Pressure fixture. The serial control experienced the same pattern, implicating when the group can emit.

## Other decisions

- **Advance versus retire.** Advance alone beat the fixed ordered control in 17/21 Burst trial pairs, retire alone in 6/21. On public Burst, advance cut 10 decodes before p95 and saved 208.75 ms. Retire cost 13.98 ms. Select + BMM beat regular select on all seven Burst medians. Its public Burst still missed 2× by 91.36 ms. [Comparisons](#notebook-outputs)
- **Combo was conservative.** [Calibration](#notebook-outputs) chose WIDE at all eight widths. The first-callback guard rejects the grouped paths. Fixed combo and fixed tail32 therefore provide nearly identical controls. Public Burst had zero tail32 uses. Select combo's 1.963× there cannot be credited to switching decoders.
- **Tail32 has a narrow use.** On P24 it replaced four tails per replay, saving 8.85 ms on the median gap and moving it just over 2×. It ran 21 times across 39 fixed-tail trials. The separate [synchronized prefill tests](#notebook-outputs) show a 10.8–17.4 ms reduction versus native at the three supported positions.
- **Continuation reuse is valuable on duplicates.** It reused 288 decode IDs across 39 trials, saving 647 ms on B24 and 228 ms on B12 reuse versus ordered prefix. On B12 unique it cost 34 ms. Test lazy snapshot creation and measure memory before adopting it broadly.
- **Deprioritize exact-length graphs.** Fixed graph hit 2,493 of 7,671 decode calls and lost all 13 medians to ordered prefix. The [44 graph builds](#notebook-outputs) cost 7.73 seconds outside timing.
- **Keep vocabulary tiling experimental.** The [isolated head](#notebook-outputs) fell from 4.69 to 2.80 ms, but zero of 25 tiled observations reproduced the logits bitwise. All 25 matched argmax on just five hidden rows repeated five times. That is weak evidence for exact greedy decoding. The [component measurements](#notebook-outputs) also show attention rising from 1.83 to 5.26 ms between histories of 1 and 768. The host readback wait overlaps GPU work.

## C8 priorities

1. **Test one scheduler that chooses the prefill action.** Keep ordered prefix, tail32, advance-only and split-only controls. Compare doing a full chunk now, pausing at the midpoint, and doing a second chunk when headroom permits. Forecast the next two callback intervals using elapsed time since each active stream's last commit, pending chunk cost, remaining output budgets and expected changes in decoder count. Track the oldest waiting prompt to limit first-token regressions.
2. **Keep established decode groups stable.** Test a fixed small group followed by singleton newcomers. Compare with ordered singleton, whole-group BMM and serial packing. Include the first switch into grouped execution in the forecast. Measure growth, replacement and shrinkage separately. Blindly switching to BMM after a stable step can create the same callback delay.
3. **Test the failure cases first.** Exercise seven or eight decoders with 32-, 65-, 127- and 128-token tails, rapid turnover, long queues and unique prompts. Check split plus tail32 against each factor separately. Use unseen randomized workloads with the policy frozen. Require every ID and timing guard, then compare worst gaps, first-token p95 and paired milliseconds across sessions.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[C7_exact_decode.ipynb](../C7_exact_decode.ipynb) → `C7_exact_decode.zip`

| Measurement | File in the export |
|---|---|
| full run | `C7_exact_decode/results/attempt.json` |
| Full board | `C7_exact_decode/results/board.csv` |
| Per-workload metrics | `C7_exact_decode/results/traces.csv` |
| C7 trials | `C7_exact_decode/results/runs.csv` |
| route checks | `C7_exact_decode/results/route_checks.csv` |
| Comparisons | `C7_exact_decode/results/paired.csv` |
| projection tests | `C7_exact_decode/results/projection_probe.csv` |
| BMM decoder checks | `C7_exact_decode/results/decode_checks.csv` |
| matched synthetic sweeps | `C7_exact_decode/results/decoder_times.csv` |
| live sweeps | `C7_exact_decode/results/sweeps.csv` |
| Calibration | `C7_exact_decode/results/dispatch.json` |
| synchronized prefill tests | `C7_exact_decode/results/sync_prefill.csv` |
| 44 graph builds | `C7_exact_decode/results/builds.csv` |
| isolated head | `C7_exact_decode/results/head.csv` |
| component measurements | `C7_exact_decode/results/components.csv` |
