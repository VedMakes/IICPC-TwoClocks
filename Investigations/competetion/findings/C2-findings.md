# C2 · Keep singleton arithmetic and test how slots are freed

[Notebook](../C2_exact_performance.ipynb) · [Mask probe](../C2_mask_probe.ipynb) · [Output files](#notebook-outputs)

**The best measured compromise was four active requests with segmented CUDA graphs.** Its public primary metrics earned 39.02 of 40 practice latency points. It missed the Burst cap by 253.74 ms. The next experiment can keep the same inference code and move a few decode calls off the path to the last first token.

![Measured Burst and Pressure timings with a separate timing estimate for extra decodes](C2-clocks.png)

## T4 evidence

The audit recomputed output lengths, token comparisons, release times and primary metrics from 99 live replays and checked the outputs of 22 synchronized tests. Across 28,039 emitted IDs, all 147 differing IDs followed from seven first disagreements across five variants on the C1 fixture. The saved C1 singleton outputs matched the fresh oracle. All completed methods passed the public accuracy and timing guards. The stricter C2 screen includes both synchronous cases and three additional live tests.

| Method | Burst p95 TTFT | Pressure worst steady gap | C2 result |
|---|---:|---:|---|
| FIFO | 9,849 ms | 501 ms | Exact |
| Skip unused head | 10,023 ms | 479 ms | Exact |
| Pieces, 8 active | 5,225 ms · 1.88× | 214 ms · 2.33× | Exact |
| Pieces, 4 active | 5,178 ms · 1.90× | 116 ms · 4.32× | Exact |
| Rebuild | 2,855 ms · 3.45× | 1,486 ms · 0.34× | Exact on tested inputs, heuristic |
| Stay single | 3,311 ms · 2.97× | 598 ms · 0.84× | Exact on tested inputs, heuristic |
| Packed | 1,394 ms · 7.07× | 54 ms · 9.22× | Failed both C1 decisions |

Values are medians of three runs, rounded independently. Each completed policy generated 2,549 IDs including repeated public trials. The public proxy does not include judge IPC. [All variants and guards](#notebook-outputs) · [First disagreements](#notebook-outputs)

### Why four slots looked so good on Pressure

All four initial streams hold their slots for most of their generation. Across the three runs, the first long prompt's median TTFT rose from 787 ms to 3,981 ms when admission dropped from eight to four. Yet p95 TTFT across the 12 requests barely moved, from 7,860 ms to 7,830 ms. Here p95 is the maximum, so it hides the delay to earlier arrivals. The four-slot policy did begin some long-prompt work before the last steady stream completed. It gained substantial isolation by delaying admission.

On Burst, the four-slot and eight-slot trial ranges overlap. The four-slot version actually performs **203** singleton decodes before the last first token, versus **190** at eight slots. Both process 30 prefill chunks. The observed 47 ms median advantage for four slots is too small to infer a scheduling win. Holding call durations fixed in the timing model favors eight slots on the public Burst input.

### Why reconstruction is costly

On the C1 test, rebuilding at a top-two gap of at most 1/32 corrected both decisions. Checking ties alone missed stream 2 at output 14. On public Pressure, all 15 rebuilds across the three trials confirmed the original proposal. The measured rebuild intervals occupied 96–97% of the worst gap in each trial. In [trial 3](#notebook-outputs), 1,437 ms of the 1,486 ms gap went to rebuilding. A threshold offers no protection against a wrong proposal with a larger margin.

### One row alone does not settle exactness

Both masked singleton variants picked 20233 instead of 16403 at stream 2, output 14. Their fixed bank, mask, attention path and capture differ from Pieces. This comparison cannot isolate which change caused the error. Both Pieces variants preserved the greedy outputs and matched full last-token logits and KV in all eight synthetic decode probes in each of three setups per variant. These checks repeat the same positions.

The twelfth policy, [pieces_prefill](#notebook-outputs), stopped during setup. The first 128-token prefill at empty history had unequal KV and a maximum absolute logit difference of 0.05078125, with the same winning ID. There is no timing result for this variant. To isolate it, compare stock, eager template and captured template on identical input buffers before testing the cache copy separately.

## Next T4 test

The rules allow decisions based on arrived work, observed queue and cache state. They prohibit inferring the benchmark family or steady cohort. Run one policy on every trace.

1. Use eight slots and the Pieces decode path. Advance each existing decoder once in admission order and run one oldest prefill chunk.
2. If the queue still has waiting work, all slots remain occupied and no request finished, select the previously decoding request with the fewest remaining outputs. Break ties in admission order.
3. Give it up to two further singleton decodes, committing each immediately. Then return to the driver. No request receives more than three tokens per step. Compare against the same engine with the bonus disabled.

This rule prioritizes opening a slot. On the public Burst sequence it moved 33 of 190 decode calls past the last first token. It keeps the total work and the per-request token order unchanged. Earlier arrivals can still wait longer. Measure individual TTFTs, every token, the worst gap, makespan and IPC overhead on fresh GPU trials.

## Timing replay only

I screened 35 scheduling choices using six recorded call sequences per public workload, from both Pieces variants. The selected eight-slot rule with two extra tokens estimates **4,470 ms Burst** (4,194–4,691) and **207 ms Pressure** (196–227). The measured baseline half-times are 4,925 and 250 ms. These are exploratory estimates selected on the same traces. No new model outputs were produced.

The simulator preserves the per-request sequence of host call durations, distributes residual driver time across each step's calls and regenerates the Pressure trigger from simulated commits. Reconstructing the original schedules recovers their measured primary metrics within 0.11 ms. This checks bookkeeping only. Changing order may alter asynchronous GPU work, cache effects, host overhead and numerics. The simulation cannot measure those changes.

For each family and request count, 60 resamples drew public requests with replacement and reassigned their content across sampled offsets. Pressure kept the four initial streams. The comparison uses eight-slot Pieces without a bonus on the same draw. Changes under 1 ms count as neutral. At 12 Burst requests the rule helped 58 times and hurt zero. At 16 it helped 22 times and hurt 25, with a worst regression of 558 ms. At 12 Pressure requests it helped 31 times and hurt 24. These draws reuse public content, budgets and costs. They do not estimate hidden success probabilities. Include uneven budgets, long queues and counts around admission boundaries in the next real run.

The [next scheduling study](C3-findings.md) tested changes to admission and extra decode calls on the T4.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[C2_exact_performance.ipynb](../C2_exact_performance.ipynb) → `C2_exact_performance.zip`

| Measurement | File in the export |
|---|---|
| All variants and guards | `C2_exact_performance/results/public.csv` |
| First disagreements | `C2_exact_performance/results/first_wrong.json` |
| trial 3 | `C2_exact_performance/results/rebuild-pressure-3.json` |
| pieces_prefill | `C2_exact_performance/results/pieces_prefill-setup-1.json` |
