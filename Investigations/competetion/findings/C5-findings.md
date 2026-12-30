# C5 · Where did the first-token savings go?

[Notebook](../C5_wide_attention.ipynb) · [Output files](#notebook-outputs)

**The scheduler can move a lot of work past the first-token deadline. That can fill all eight slots and slow down every stream already in flight.** Against WIDE, `slack` won all 15 paired Burst runs and lost all 12 Pressure runs. Prefix reuse saved real prefill work with the original call order. It helped most on B16 and B24.

![Burst savings, Pressure gaps and public Burst waits by request](C5-trace-story.png)

## 1 · Public Burst almost cancels out

Burst scores the p95 of time to first token (TTFT) from each request's release. For 12 requests the nearest-rank p95 is the maximum. For 24 it is the 23rd value. I counted calls up to the exact callback that sets p95, including only the relevant portion of its round.

| Public Burst through the p95 callback | WIDE | Slack |
|---|---:|---:|
| Rounds including the callback | 37 | 29 |
| Decodes in rounds containing prefill | 134 | 75 |
| Decode-only rounds | 7 | 14 |
| Decodes in those rounds | 56 | 112 |
| Total decodes through p95 | 190 | 187 |
| Median request TTFT within a run, ms | 1,435 | 787 |
| p95 TTFT, ms | 4,633 | 4,560 |

Slack permits up to three prompt chunks in a round. The first eight requests get started earlier. When all eight slots are occupied, new requests must wait for a completion. Of the 59 decodes displaced from mixed rounds, 56 reappear in decode-only rounds before p95.

**The queue explains the reversal between b7 and b8.** b7 got its first token 774 ms earlier. b8 got it 1,186 ms later. For b8 the median interval from release to the start of its admission round rose from 2,542 to 3,738 ms. From admission to first token it took 179 ms under either policy. The separate medians need not sum to median TTFT.

| Burst workload | Decodes through p95, WIDE → Slack | Slack saved, ms | Prefix hits through p95 | Prefix saved, ms |
|---|---:|---:|---:|---:|
| Public | 190 → 187 | 73 | 4 | 115 |
| B8 | 54 → 20 | 669 | 0 | −2 |
| B16 | 273 → 242 | 651 | 9 | 292 |
| B24 | 136 → 119 | 410 | 20 | 610 |
| B12 unique, extra diagnostic | 103 → 65 | 796 | 0 | 45 |

Savings compare each policy separately with WIDE, using differences between three-run medians. On B8, p95 fell from 1,436 to 766 ms while completion time went from 2,240 to 2,244 ms. B12 unique shows that scheduling alone can buy a large TTFT improvement without shared prefixes. The 45 ms apparent prefix gain there also gives a reason to treat small timing differences cautiously.

## 2 · Pressure exposes two costs of starting more streams

Pressure takes the p95 of the maximum inter-token gap per designated steady stream. There are four such streams, so one bad interval determines a run. The 2× threshold below is half the stock median on each workload. The 200 ms figure was Slack's internal scheduling target.

| Pressure workload | 2× threshold, ms | WIDE gap, ms | Slack gap, ms | Largest decode-only gap, WIDE → Slack, ms |
|---|---:|---:|---:|---:|
| Public | 216.62 | 183.70 | 201.33 | 81.60 → 172.34 |
| P10 | 127.25 | 138.84 | 192.31 | 80.23 → 142.99 |
| P16 | 153.83 | 155.53 | 199.94 | 80.76 → 125.10 |
| P24 | 145.45 | 163.49 | 205.19 | 82.45 → 102.91 |

- **Extra chunks delay the next callback.** All 12 WIDE worst intervals contained one prefill. Under Slack, 11 of 12 contained two or three. In each P10 run the worst interval changed from five decodes plus one prefill to five plus three. P10 p95 TTFT improved from 2,768 to 1,909 ms at the same time.
- **New streams keep consuming time in later rounds.** In every P10 replay the largest gap containing only decodes went from four calls to seven. The seven calls alone took about 143 ms, already beyond the 127 ms full-credit threshold. This is an observed interval in the changed schedule. Changing the schedule again would change which windows exist.
- **Better prediction alone cannot fix the objective.** For the three P10 worst gaps, Slack forecast 192.9, 192.2 and 195.3 ms. Actual gaps were 192.3, 191.5 and 194.7 ms. Each prediction was within 1 ms. All three decisions still cost points.
- **Shape also matters.** P24 trial 3 forecast 186.9 ms and took 226.1 ms. Its interval included a 127-token WIDE chunk and a 32-token native fallback with a logged call time of 66.1 ms. Native 32-token tails appear in two of three WIDE P24 worst gaps. Even after excluding native-containing windows, the median of the remaining maxima is 151.8 ms. That diagnostic cannot predict the effect of accelerating those tails.

Call times are host observations and can include earlier asynchronous work. Use callback intervals for latency.

## 3 · Prefix reuse has the clearest evidence of less work

The prefix arm restored matching intermediate KV snapshots within each replay and recomputed the terminal chunk. All 27 runs preserved WIDE's request, operation and position sequence. C4's predicted 9 and 20 hits through p95 materialized on B16 and B24. Both won all three pairs.

| Workload | Paired TTFT savings range | Completion time, WIDE → prefix | Prefix speedup vs stock |
|---|---:|---:|---:|
| B16 | 251–349 ms | 8,833 → 8,579 ms | 2.074× |
| B24 | 553–610 ms | 5,181 → 4,540 ms | 2.284× |

B24 had 21 hits in total, with one after p95. Public Burst still needed another 125 ms to reach 2×. None of the 12 worst Pressure intervals under prefix reuse contained a hit. On P16 the 14 hits helped completion time drop from 5,842 to 5,463 ms while the worst gap went from 155.5 to 161.5 ms. A faster total run can leave the scored interval untouched.

## 4 · The mask probe explains the C2 failure on these inputs

For five empty-history 128-token cases including one repeat, the [comparisons](#notebook-outputs) and [dispatch records](#notebook-outputs) split cleanly.

| Paths with identical final logits and KV within each group | Mask at attention | KV heads | GQA / causal flags |
|---|---|---:|---|
| Eager automatic, eager outside, graph outside | None | 2 | true / true |
| Eager explicit, graph explicit, graph automatic | Boolean triangle | 12 | false / false |

Ordinary graph capture reproduced C2's maximum absolute logit difference of 0.05078125. Its first different KV was at layer 1, counting from zero. Giving eager execution the explicit mask reproduced the captured result. Preparing the mask outside capture restored singleton agreement in all five cases. This implicates the combined change in mask and attention dispatch. The experiment does not isolate the individual contribution of head expansion, causal flags or backend selection. Cached history and other shapes remain open.

The [attention microbenchmark](#notebook-outputs) had a tempting result at layer 13 and position 128. Folding heads took about 45 µs versus 285 µs for native. Both fold and repeat failed all 48 [frozen comparisons](#notebook-outputs) each and all 16 [first-decode state checks](#notebook-outputs) each. **All 32 greedy winners still matched.** They stayed out of timed policies. Direct GQA passed the sampled strict checks and won 20 of 27 pairs, but its public gains were about 16 ms on Burst and 0.5 ms on Pressure. Bank won 10 of 27.

## 5 · How much changed since C4?

| C5 policy | Public Burst | Public Pressure | Core workloads ≥2× | Local latency /40 |
|---|---:|---:|---:|---:|
| WIDE | 1.897× | 2.358× | 1/8 | 38.30 |
| Slack | 1.927× | 2.152× | 4/8 | 35.52 |
| Order | 1.840× | 2.406× | 4/8 | 38.97 |
| Direct GQA | 1.903× | 2.365× | 2/8 | 38.77 |
| Bank | 1.889× | 2.376× | 1/8 | 38.17 |
| Prefix | 1.945× | 2.342× | 3/8 | 38.88 |

WIDE got faster in absolute time on seven of eight shared workloads, yet cleared 2× on only one, down from six in C4. Public Burst WIDE went from 4,811 to 4,633 ms (−3.7%) while stock went from 9,649 to 8,788 ms (−8.9%). The ratio fell from 2.005× to 1.897×. The archives establish the baseline change but do not identify its cause.

Order leads the [local board](#notebook-outputs) by just 0.09 points over prefix. It cost 143 ms versus WIDE on public Burst and had the same call sequence as WIDE in all three public Pressure runs. Three repetitions give limited evidence for such close rankings. The scoring formula caps credit at 2×, so B8's large gain cannot compensate for P10's loss. Hidden workloads and judge IPC timestamps are unavailable.

## What to test next

1. Keep same-session stock and WIDE controls. Carry prefix reuse as its own arm. Measure misses, memory and completion time alongside critical callbacks.
2. Compare Slack against a scheduler that forecasts the next **two** rounds. Charge the actual next chunk shape, the decodes that a finished prompt adds, and the wait for a slot when the queue is full. Test a conservative limit based on recent one-chunk rounds with comparable decoder counts. Log vetoes and subsequent gaps. Use only online state. The stock/2 numbers above are retrospective diagnostics.
3. Test mask preparation outside full forward capture on cached histories and short terminal shapes, especially 32. Require matching logits and KV before measuring speed. Measure a separate arm for short tails so any P24 effect can be attributed.

## Measurement scope

The original audit reconstructed releases, Pressure triggers, FIFO admission, positions, callback order, token sequences, primary medians and latency guards from the recorded events.

The T4 FP16 Qwen2.5-1.5B run covered seven policies, nine workloads and three repetitions. All **42,525 timed token IDs** matched the stored singleton oracle across 2,814 request instances and 189 replays. All 63 policy–workload combinations passed timing guards. The separate checks passed 60 WIDE cases, 29 prefix cases and 768 sampled history positions for WIDE, direct GQA and bank. These counts include repeats. Token agreement on these traces and sampled state equality do not establish universal exactness.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[C5_wide_attention.ipynb](../C5_wide_attention.ipynb) → `C5_wide_attention.zip`

| Measurement | File in the export |
|---|---|
| comparisons | `C5_wide_attention/results/mask_comparisons.csv` |
| dispatch records | `C5_wide_attention/results/mask_paths.json` |
| attention microbenchmark | `C5_wide_attention/results/sdpa_times.csv` |
| frozen comparisons | `C5_wide_attention/results/attention.csv` |
| first-decode state checks | `C5_wide_attention/results/decode_checks.csv` |
| local board | `C5_wide_attention/results/board.csv` |
