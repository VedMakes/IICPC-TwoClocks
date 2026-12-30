# C8 · Adaptive prefill reached the local cap. Multi-token verification changed the cache.

[C8A notebook](../C8A_adaptive_prefill.ipynb) · [C8B notebook](../C8B_lookup_verification.ipynb) · [Output files](#notebook-outputs)

**Keep C8A adaptive as the competition candidate.** It scored 40/40 on the eight local workloads with every ID correct. The ordered control came within 0.018 points. Unfamiliar terminal widths, sparse demand and the interaction between fairness and splitting are the next practical targets. Keep C8B multi-token verification out of the competition path. Its arithmetic changed greedy outputs in two distinct tests, including one after a complete rejection.

![Adaptive timing sensitivity and worst gaps during block verification](C8-results.png)

## What was checked

Both archives match the extracted files and the worker and summarizer sources embedded in their notebooks. Both report the same [T4 environment](#notebook-outputs). C8A's common workloads and singleton references agree with C7. The audit reconstructed driver release and trigger times, FIFO admission, prompt choice, skip counts, pause ownership, cache hits, token positions, callbacks, deadlines, guards and local scores. It also rebuilt C8B lookup proposals from each request's visible history, checked corrections and output counts against the recorded calls, and compared all trajectories with the saved reference. KV and logit equality come from the T4 comparison records. The tensor contents are not in the archives.

C8A completed **234 timed replays, 2,934 request instances and 42,948 emitted IDs**, all exact. All 78 policy–fixture pairs met the applicable timing guards. It passed 60 WIDE checks, 29 prefix checks and 20 route checks. C8B ran 231 controlled comparisons and 168 individual trajectories. These are separate experiments with different clocks. Official private traces and judge receipt timings remain unmeasured.

## C8A · The score and the scheduler

| Single policy | Burst /20 | Pressure /20 | Local /40 | Core ≥2× |
|---|---:|---:|---:|---:|
| Ordered prefix | 19.98 | 20.00 | 39.98 | 7/8 |
| Ordered + tail32 | 19.95 | 20.00 | 39.95 | 7/8 |
| Fixed split | 19.23 | 20.00 | 39.23 | 6/8 |
| Fixed split + tail32 | 19.15 | 20.00 | 39.15 | 6/8 |
| **Adaptive** | **20.00** | **20.00** | **40.00** | **8/8** |

The same adaptive rule ran for both families. It estimates when existing decoders will next receive tokens, allows a second prompt chunk under light load and pauses an eligible 128-token prefill midway through the model when the forecast exceeds its budget. Over 39 replays it advanced 271 times, paused 108 times and used 18 captured 32-token tails.

| Core workload | Stock ms | Ordered ms | Fixed split + tail32 ms | Adaptive ms | Adaptive speedup |
|---|---:|---:|---:|---:|---:|
| Public Burst | 9,554.38 | 4,794.17 | 4,833.74 | 4,714.17 | 2.027× |
| B8 | 2,871.18 | 1,396.41 | 1,705.78 | 1,149.72 | 2.497× |
| B16 | 13,521.29 | 6,193.24 | 6,635.84 | 6,214.75 | 2.176× |
| B24 | 7,908.62 | 3,694.78 | 3,728.66 | 3,616.15 | 2.187× |
| Public Pressure | 448.71 | 191.07 | 143.59 | 159.98 | 2.805× |
| P10 | 334.66 | 134.90 | 118.90 | 135.14 | 2.476× |
| P16 | 390.48 | 154.71 | 121.80 | 137.90 | 2.832× |
| P24 | 378.57 | 152.23 | 118.83 | 137.81 | 2.747× |

**What adaptive bought.** It beat ordered + tail32 in 20/24 core trial pairs and 27/39 across all fixtures, paired by repetition index. The [fixed split + tail32 policy](#notebook-outputs) had lower worst gaps on all four core Pressure traces by 16–19 ms. Adaptive had lower first-token p95 on all four core Burst traces by 113–556 ms. On B8, ordered, fixed split + tail32 and adaptive executed 49, 64 and 33 decodes through p95. Their makespans were all within 26 ms. Much of the first-token gain came from moving work past the scored callback.

**The 40 is sensitive to the reference.** By the published calculation, compare separate three-run medians. The adaptive result reached 2× in 22/24 individual pairings and scored 39.70, 40.00 and 39.83 if each repetition is scored separately. The tightest ratio was public Burst. Adaptive saved 80.01 ms there against ordered and cleared the cap by 63.02 ms.

As a sensitivity exercise, hold C8A's optimized medians and eligibility fixed and substitute C7's stock medians. Adaptive would score **39.48/40**, missing public Burst by 216.19 ms and P10 by 7.77 ms. On P10, C7's ordered gap was 135.30 ms and C8A adaptive was 135.14 ms. Stock moved from 254.75 to 334.66 ms. C7's fixed split already reached 122.08 ms. The change in ratio does not establish a new P10 speed record. The stock timelines show more slow decode calls in C8A's first two P10 trials. They cannot identify which system condition caused the difference.

### A fairness rule suppressed the split in 15 of 21 worst intervals

The [priority rule](../C8A_adaptive_prefill.ipynb) promotes a prompt after three skips. The [split decision](../C8A_adaptive_prefill.ipynb) consults the same counter. A request keeps that count after it starts. This means that protection from being passed over in the queue also prevents a midpoint pause for the rest of that prompt.

I reconstructed the counter for each active request from admissions and prompt selections. Across all seven Pressure fixtures and three repetitions, the critical decisions break down as follows.

| Reason for leaving the critical chunk uninterrupted | Worst gaps | Workloads |
|---|---:|---|
| Eligible full chunk forecast above budget, skip count ≥3 | 15 | Public Pressure, P10, P10 fresh, P14, P16 |
| 127-token terminal outside the split path | 3 | P24 |
| Forecast within budget | 3 | P5 |

In the 15 protected cases, the median absolute difference between the predicted maximum among all ongoing streams and the worst scored gap at that step was 1.99 ms. Those quantities can concern different streams. This is a selected subset, so it is not a general forecast accuracy estimate.

- On [P10 trial 2](#notebook-outputs), step 12 estimated 136.92 ms against a 126.01 ms limit. Request 8204 had been skipped three times. It ran a full chunk and the observed gap was 135.14 ms. The fresh P10 counterpart produced the same pattern with a different prompt.
- On [public Pressure trial 1](#notebook-outputs), the prompt was already 256 tokens into prefill. It retained its three skips. The predicted interval was 160.11 ms, the budget was 127.67 and the observed gap was 159.98. All five later full chunks of that same prompt encountered skip protection in each trial.

These observations identify a decision worth changing. They do not quantify the benefit of a change, because a pause shifts subsequent arrivals and concurrency.

### Stress results and remaining limits

| Stress workload | Adaptive vs stock | What the replay shows |
|---|---:|---|
| B3 sparse | **1.057×** | Only one active request at a time. All three endings fell back to native. The 382-token prompt set p95 with two WIDE chunks and a 126-token native tail. |
| B9 fresh | 2.111× | Zero prefix hits. Adaptive saved 80.27 ms against ordered. |
| P5 tail | **1.868×** | No adaptive pauses. Fixed split + tail32 achieved 106.43 ms vs adaptive 116.61 ms, but pushed p95 first-token time from 757 to 1,206 ms. No 32-token tail was used here. |
| P10 fresh | 2.322× | Adaptive 134.83 ms vs 135.14 on the original geometry. The stock clock differed by 21.53 ms. |
| P14 slots | 2.600× | Adaptive reduced the worst gap by 5.74 ms against ordered but added 451.12 ms to p95 first-token time. |

[Raw primary clocks, guards and actions](#notebook-outputs). B3 is the strongest reason to examine arbitrary terminal widths before expanding the scheduler. It has no queue from which to recover much time. Logged host call lengths can include earlier asynchronous work. Use a synchronized, matched terminal test before attributing all delay to the last call.

## C8B · Two different ways multi-token verification failed

| Method | Strict checks passed | Correct trajectories | Total decode time | Median worst gap |
|---|---:|---:|---:|---:|
| Stock | Reference | 42/42 | 55.40 s | 54.81 ms |
| Pieces | 77/77 | 42/42 | 25.91 s | 21.62 ms |
| Block | 0/77 | 39/42 | 20.93 s | 43.44 ms |
| Block with separate vocabulary rows | 0/77 | 39/42 | 23.52 s | 57.02 ms |

These are single-request trajectories on 14 prompts repeated three times. Time begins after stock prefill and includes reads, proposals and rollback. The median worst interval includes the first decode. This experiment has no queue or Pressure trigger. Strict equality of KV and logits is our diagnostic requirement. The competition judges emitted IDs. Both multi-token methods also failed that requirement.

### Immediate wrong decision from clean state

The [controlled harness](../C8B_lookup_verification.ipynb) starts every case from a fresh singleton history. For C1 request 2, output 14, all 11 combinations of proposal width and acceptance returned **20233 instead of 16403**, including the one-guess, zero-acceptance test. The reference margin was zero. A prior verification error is unnecessary to reproduce this failure.

In [free-running verification](#notebook-outputs), a proposal at output 12 was fully rejected and the correct token was emitted. Output 13 used singleton Pieces. The output-14 proposal was also fully rejected, but the block's correction was already wrong. Each method first disagreed at the same position on all three repeats, with 17 wrong IDs per trajectory. The six affected runs represent one repeated failure case.

### Correct correction, then a wrong singleton decision

The new 47-token prompt `new-0` exposed the more consequential failure. At output 2, forcing complete rejection emitted the correct ID **13** for proposal widths 1–4. The retained prefix had its first recorded KV difference at layer 1 K. The next ordinary stock call consumed the same correct token on each cache. The reference chose **1913** at output 3 with a zero margin. The candidate cache led to a different winner in every one of those four cases per method. The archive records the follow-up equality flag, so the alternative ID is unknown.

This happened in the forced diagnostic. In the [natural trajectory](#notebook-outputs) no proposal occurred at output 2 and the full sequence matched. Cutting away rejected rows restored the cache length while leaving changed values in retained rows. A fallback that simply returns to singleton computation on that cache is unsafe.

### What the separate vocabulary projection ruled out

Both paths had identical logged controlled outcomes for every paired case, including the error magnitude, first differing KV tensor, and emitted IDs. The first valid logit row differed in all 77 checks per method. The earliest recorded KV discrepancy was layer 0 K in 64, layer 0 V in 8 and layer 1 K in 5. These are the first differences found by scanning cache tensors. They do not isolate the first arithmetic operation that drifted. Separating the final vocabulary projection did not repair the shared transformer computation.

### Throughput and callback timing diverged

The block route reduced calls from 1,290 to 756, or **41.4%**, and accepted 534 of 1,026 offered tokens. Aggregate decode time fell **19.2%** against Pieces. Of 273 proposal calls, 99 accepted nothing and 102 accepted all four guesses. Four-guess calls took a median 40.90 ms for zero acceptance and 38.17 ms for full acceptance. Their payoff differed sharply.

The worst interval was longer in **42 of 42** comparisons. Excluding the three wrong trajectories, block finished sooner in 34/39, with 1.27× aggregate speedup on those matching sequences. Every one of those 39 still had a longer worst gap. This subset is diagnostic, not a way to select the correct path online. The earlier 44.3% offline estimate covered different prompts and a different end-of-budget convention.

## Next tests

1. **Keep priority and separate the pause decision.** Hold the C8A order and tail32 path fixed. Compare current protection against permitting a midpoint pause for a protected prompt with guaranteed next-step resumption. Include a narrower variant that lifts the veto only after the first completed chunk. Record oldest wait, protected decisions, first tokens and actual worst gaps. The narrower variant can affect the public Pressure example but leaves P10's first-chunk veto intact.
2. **Test sparse terminal coverage separately.** Use synchronized terminal measurements and live sparse workloads with unseen lengths, including one-chunk prompts. Compare exact native execution against validated WIDE widths and keep the full final projection geometry. P24's critical width 127 is a separate opportunity for depth splitting.
3. **Preserve both verification regressions.** Any future verifier must pass the clean-history output-14 case and the fresh output-3 follow-up. Require agreement after rejection before timing it in a scheduler. Continue exact prefix and continuation reuse as the lower-risk way to avoid work already done within a replay.
4. **Validate the candidate through the adapter.** Repeat on fresh sessions under the same callback boundary with a fixed one-mechanism ablation. The largest remaining competition uncertainty is how the policy transfers to unfamiliar workloads and the judge's receipt clock.

## Notebook outputs

Each notebook produces its own ZIP. The paths below are inside those exports. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[C8A_adaptive_prefill.ipynb](../C8A_adaptive_prefill.ipynb) → `C8A_adaptive_prefill.zip`

| Measurement | File in the export |
|---|---|
| T4 environment | `C8A_adaptive_prefill/results/environment.json` |
| Measured board | `C8A_adaptive_prefill/results/board.csv` |
| Per-trial results | `C8A_adaptive_prefill/results/runs.csv` |
| fixed split + tail32 policy | `C8A_adaptive_prefill/results/contrasts.csv` |
| P10 trial 2 | `C8A_adaptive_prefill/results/adaptive-p10_mix-2.json` |
| public Pressure trial 1 | `C8A_adaptive_prefill/results/adaptive-pressure-1.json` |
| Raw primary clocks, guards and actions | `C8A_adaptive_prefill/results/traces.csv` |

[C8B_lookup_verification.ipynb](../C8B_lookup_verification.ipynb) → `C8B_lookup_verification.zip`

| Measurement | File in the export |
|---|---|
| Controlled measurements | `C8B_lookup_verification/results/controlled.csv` |
| Free-running token errors | `C8B_lookup_verification/results/first_errors.json` |
| free-running verification | `C8B_lookup_verification/results/c1-2-block-1.json` |
| natural trajectory | `C8B_lookup_verification/results/new-0-block-1.json` |
