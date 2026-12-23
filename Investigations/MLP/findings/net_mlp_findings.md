# MLP inference on a T4 · Net findings from V1–V5

14 December 2026 · Internal research notes for Drafts on Two Clocks

**Keep Manual 128 as the attention control.** It combines batched decode and prefill in one layer loop, keeps their attention and MLP calls separate, and uses CUDA Graph replay. Use Up+Down 128 as the first packed comparison after the attention experiments. Keep Hybrid 128 as a speed benchmark and numerical regression case. Hybrid 64 is the low-gap comparison.

[Attention research plan and cases](Investigations/Attention/README.md) · [Public timing figure](mlp-consolidation-findings.png) · [Scoring rules](evaluation.md) · [Original hypotheses](research-experiments.csv)

## What survived all five labs

A decode row and a prefill row can use the same MLP weights even when their histories are unrelated. For a layer with normalized inputs X, the computation is

    MLP(X) = down(SiLU(gate(X)) ⊙ up(X))

Each row is mathematically independent. Combining rows can change the matrix multiplication algorithm, dispatch cost and floating-point reduction order. The experiments demonstrate faster processing on the tested shapes. They do not establish a cache hit rate, a measured DRAM reuse factor or universal FP16 equivalence.

| Lab | Decisive comparison | What it changed about the next experiment |
|---|---|---|
| [V1](mlp-t4-findings.md) | In a six-round probe, four singleton decodes plus prefill took 191.94 ms per mixed round. Native batch four took 76.96 ms. The first decode became slightly later, while the spread between the first and fourth fell from 115.21 to 0.15 ms. | Measure each commit, including the first gap. Separate batching from cross-phase packing. |
| [V2](mlp-t4-v2-findings.md) | Eight different MLP rows took 2,846.59 µs serially and 380.93 µs with packing. Identical rows took 380.91 µs. A 128 → 129 row change slowed the whole MLP by 39.8% in the early sweep. A 12-step correctness pass missed a step-27 failure. | Vary row count and content independently. Test long continuations and inspect selected kernels. |
| [V3](mlp-t4-v3-findings.md) | Swapping the altered history transferred the step-27 error under identical token inputs. At 64 prefill tokens isolated savings suggested 9.36 ms per round, while the mixed-round medians differed by only 0.68 ms. | Preserve old histories as regressions. Test dispatch outside the profiler. |
| [V4](mlp-t4-v4-findings.md) | Fixed histories, 20 shuffled blocks. At 64 tokens, packing saved 3.64 ms in prepared eager execution and 9.34 ms under replay. The median within-block increase was 6.45 ms, with a 95% bootstrap interval of 4.34–7.77 ms. | Replay exposed more of the local benefit. Include staging, changing shapes and callback costs in streaming trials. |
| [V5](mlp-consolidation-findings.md) | In Pressure, four-decode intermediate steps with a full 64-token prefill fell from 54.68 to 45.63 ms. The 9.05 ms difference persisted with growing histories. All nine alternatives cleared both public 2× thresholds. | Choose the operating point using both clocks, guards and failure history. Isolate attention next. |

The 9.36, 9.34 and 9.05 ms values refer to an extrapolation, a median of paired differences, and a difference of streaming medians respectively. Their agreement is useful replication across settings. Only within-lab controls support attribution. V4's profiled Hybrid 64 gap fell from 88.13 to 1.33 ms across the same 2,784 kernel signatures. The actual unprofiled paired wall saving from replay was 35.56 ms. Profiling inflated the apparent opportunity.

## What actually paid in streaming

Public Colab T4, Qwen2.5-1.5B base, FP16, SDPA, pinned [environment](mlp-consolidation/results/environment.json). Medians in ms over three complete replays per policy per fixture. TTFT means time from scheduled release to the first callback. The Pressure gap covers every consecutive pair on the four designated streams. Lower is better.

| Policy | Burst p95 TTFT | Pressure worst gap | Pressure p95 TTFT | Pressure makespan |
|---|---:|---:|---:|---:|
| FIFO singleton | 9,313 | 429.35 | 13,294 | 14,829 |
| Eager 128 | 2,316 | 122.60 | 3,661 | 4,665 |
| Split 128 | 1,940 | 74.11 | 3,060 | 3,753 |
| Manual 128 | 1,933 | 74.95 | 3,016 | 3,742 |
| Up+Down 128 | 1,848 | 71.95 | 2,885 | 3,606 |
| Hybrid 128 | **1,807** | 69.84 | **2,814** | **3,524** |
| Manual 124 | 2,411 | 84.41 | 3,648 | 4,390 |
| Hybrid 124 | 2,194 | 78.30 | 3,342 | 4,070 |
| Manual 64 | 2,987 | 63.23 | 5,080 | 5,778 |
| Hybrid 64 | 2,457 | **53.65** | 4,173 | 4,847 |

[Raw runs](mlp-consolidation/results/runs.csv) · [Medians and eligibility](mlp-consolidation/results/summary.csv) · [Controlled differences](mlp-consolidation/results/contrasts.csv) · [Worst gaps](mlp-consolidation/results/worst-gaps.csv)

* **Batching and scheduling.** Eager 128 already reached 4.02× Burst and 3.50× Pressure. Relative to the singleton worker it also changes KV layout, attention masks and intermediate vocabulary projection work. No individual change owns that whole gain.
* **Replay.** Manual 128 saved 383.19 ms on Burst and 47.66 ms on Pressure against Eager 128 using the same tensor path. Split 128 emits decode IDs before prefill. Its primary metrics were close to Manual 128, so retain it as a callback-order control.
* **Packing alone.** With matched schedules, Hybrid improved Burst and Pressure respectively by 17.7% and 15.1% at 64, 9.0% and 7.2% at 124, and 6.5% and 6.8% at 128. Up+Down 128 improved them by 4.4% and 4.0% while keeping gate projections separate.
* **Two clocks.** Hybrid 64 achieved 8.00× on Pressure, but took 119 steps against Hybrid 128's 67. Its p95 first token on Pressure was 1.36 s later. Hybrid 128 achieved 5.15× on Burst. Those best numbers belong to different policies. Even Manual 128 achieved 4.82× and 5.73× with a single policy.
* **The row boundary.** V2 saw a kernel change for all three projections. V5's [layer 14 sweep](mlp-consolidation/results/boundary-ratios.csv) saw a 42.8–43.8% increase at 129 rows across five decode widths. With 124 prefill rows, a fifth decode crosses the boundary. On Pressure, 31 of 62 mixed steps crossed it, and all six worst gaps from the two 124 policies ended in short eager calls. Testing captured tails separately remains worthwhile.

All 19,300 emitted IDs matched the independent oracle across 60 public and 10 stress runs. They cover only 714 fixture positions, including repeated and similar prompts. The 121 graph templates passed 242 synthetic checks. Graph preparation and validation took roughly 2.66–7.26 s per graph policy outside the timed windows. Peak allocated memory was about 3,329 MiB. Grouped policy runs on one device, public examples and local callbacks leave uncertainty about timing drift, judge IPC, unseen shapes and hidden scores.

## Numerical regressions to preserve

Decode steps start at 1 after the initial prefill token. Stream indices start at 0. V3 began four streams together, then combined the first six decode steps with 128-token chunks of a fifth prompt. Later steps used native batch four with each policy's retained history.

| Exact-prefix case | Singleton decision | Observed failure | Consequence without forcing |
|---|---|---|---|
| Step 15, stream 0, gate-only or up-only | 11 tied with 323 | 323 won by 0.015625 | 31 changed IDs per trial |
| Step 27, stream 3, Hybrid or all projections with separate activation | 6467 tied with 7236 | 7236 won by 0.015625 | 17 changed IDs per trial |

The lower token ID wins a tie. Each failing policy had one incorrect position under forced inputs. V3's [cache swaps](mlp-t4-v3/results/swaps.csv) at steps 6 and 26 transferred the step-27 error with the Hybrid K and V together. Either Manual component restored the tie in that comparison. Layer 0's first KV writes preceded the changed MLP, and the first changed writes appeared in layer 1. A singleton rerun on an altered cache cannot guarantee recovery.

[V4 history probes](mlp-t4-v4/results/regression.csv) reproduced both decisions. V5's public run changed the schedule, mask and peer histories. At the first long prefill, the four lengths were already 131, 130, 129 and 128. V5 selected the oracle ID at the same position. This does not identify which change protected it. Keep the equal-start and staggered histories as distinct tests.

## Investigation queue

| Question left open | First discriminating test | Decision |
|---|---|---|
| How much of a mixed round belongs to attention? | A0 breaks down the V5 path and the worst two-step intervals in a separate trace. | Rank targets by unprofiled end-to-end savings. |
| Is gathering the entire bank the main cost? | A1–A2 compare full, trimmed and grouped gathers with fixed projections. | Count added groups and launches as well as positions removed. |
| Does a mask change physical KV expansion? | A3–A4 use equal, fully valid histories and inspect actual SDPA inputs, kernels and copies. | Keep equivalent visibility and measure the dispatched path. |
| Can other linear maps benefit from shared rows? | A5 independently packs Q/K/V and output projections around separate attention calls. | Check row boundaries, numerical drift and full-round benefit. |
| Can we combine the wins? | A6–A8 stress causal offsets, graph coverage and slot reuse, then cross the best layout with Manual and Up+Down. | Advance only a reproducible, exact improvement on both public fixtures and the regression suite. |

**Next step.** Start with the [attention experiment plan](Investigations/Attention/README.md) and its replay fixtures. Defer new MLP kernels, adaptive scheduling and approximate head pruning until a measured bottleneck or a new failure justifies them.

## Source map

| Lab | Notebook | Direct evidence |
|---|---|---|
| 1 | [Initial probe](Investigations/MLP/mlp_t4_lab.ipynb) | [Per-policy timings](mlp-t4-quick/results/policy-summary.csv) |
| 2 | [Boundary and reuse](mlp_t4_lab_v2.ipynb) | [Row reuse](mlp-t4-v2/results/reuse.csv) · [Kernel choices](mlp-t4-v2/results/kernels.csv) |
| 3 | [Causal interventions](mlp_t4_lab_v3.ipynb) | [Top candidates](mlp-t4-v3/results/top-candidates.json) · [Cache drift](mlp-t4-v3/results/cache-bands.csv) |
| 4 | [Graph replay](mlp_t4_lab_v4.ipynb) | [Paired timings](mlp-t4-v4/results/paired.csv) · [Timeline](mlp-t4-v4/results/timeline.csv) |
| 5 | [Streaming](mlp_consolidation.ipynb) | [Worker](mlp-consolidation/streaming.py) · [Oracle](mlp-consolidation/results/oracle.json) · [Raw archive](mlp-consolidation.zip) |
