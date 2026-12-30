# T4 lab 05 — MLP consolidation on real arrival schedules

[Notebook](../mlp_consolidation.ipynb) · [Previous findings](mlp-t4-v4-findings.md) · [Output files](#notebook-outputs)

**All nine alternatives cleared the 2× latency cap on both public fixtures.** Hybrid 128 gave the shortest Burst delay. Hybrid 64 gave the shortest Pressure gap. For further research, carry Manual 128 as the control and Up+Down 128 as the main packed candidate. Keep Hybrid 128 for speed and numerical regression testing. V3 and V4 still supply a concrete counterexample for that policy.

## What the public runs establish

Times below are medians over three fresh runs per policy per fixture in milliseconds. Burst uses p95 first-token delay. Pressure uses the largest consecutive gap across the four steady streams. The last two columns show Pressure's guard metrics. Lower is better.

| Policy | Burst | Speedup | Pressure gap | Speedup | Pressure p95 first token | Pressure makespan |
|---|---:|---:|---:|---:|---:|---:|
| FIFO singleton | 9,313 | 1.00× | 429.35 | 1.00× | 13,294 | 14,829 |
| Eager 128 | 2,316 | 4.02× | 122.60 | 3.50× | 3,661 | 4,665 |
| Split 128 | 1,940 | 4.80× | 74.11 | 5.79× | 3,060 | 3,753 |
| Manual 128 | 1,933 | 4.82× | 74.95 | 5.73× | 3,016 | 3,742 |
| Up+Down 128 | 1,848 | 5.04× | 71.95 | 5.97× | 2,885 | 3,606 |
| Hybrid 128 | **1,807** | **5.15×** | 69.84 | 6.15× | **2,814** | **3,524** |
| Manual 124 | 2,411 | 3.86× | 84.41 | 5.09× | 3,648 | 4,390 |
| Hybrid 124 | 2,194 | 4.25× | 78.30 | 5.48× | 3,342 | 4,070 |
| Manual 64 | 2,987 | 3.12× | 63.23 | 6.79× | 5,080 | 5,778 |
| Hybrid 64 | 2,457 | 3.79× | **53.65** | **8.00×** | 4,173 | 4,847 |

The [practice scoring checks](../../../audit.py) cap credit at half the baseline time. Here that means 4,656.39 ms on Burst and 214.68 ms on Pressure. Every alternative met both cutoffs and all associated guards. The single public examples would each earn 20/20 under that formula. These are local callback clocks on one T4 session. The hidden traces and judge IPC have not been measured.

**Audit.** I checked the archive against its extraction, both generated workers against the notebook, and public inputs against V4. From the raw JSON I reconstructed arrival order, trigger timestamps, FIFO admission, slot ownership, chunk sizes, per-request token counts, all 5,640 scored steady-stream gaps, TTFT, makespans, eligibility and speedups. All 19,300 emitted IDs matched the stored independent singleton oracle across 60 public and 10 stress runs. That includes repeated trials and policies on just 714 fixture positions. The 121 captured shapes across policies passed 242 synthetic output and KV comparisons. Both workers exited successfully. Peak allocated GPU memory across public runs was at most 3,329 MiB. Recorded graph preparation including checks took 2.66–7.26 seconds per graph policy outside the clocks.

## What MLP packing actually bought

The baseline-to-Eager change combines batch execution, different KV storage, masked attention and fewer intermediate vocabulary projections. The Eager-to-Manual 128 change holds that path constant and adds graph replay. It saved 383 ms on Burst and 47.66 ms on Pressure. The [matched packing comparisons](#notebook-outputs) hold the chunk size fixed. I verified that Manual and Hybrid used the same sequence of decode groups, prefill requests, chunk lengths and terminal flags in all six runs per fixture and size.

| Candidate vs same-size Manual | Burst saved | Pressure gap saved | Pressure makespan saved |
|---|---:|---:|---:|
| Hybrid 64 | 529.68 ms (17.7%) | 9.58 ms (15.1%) | 930.04 ms |
| Hybrid 124 | 217.52 ms (9.0%) | 6.10 ms (7.2%) | 320.25 ms |
| Hybrid 128 | 126.00 ms (6.5%) | 5.11 ms (6.8%) | 218.29 ms |
| Up+Down 128 | 84.54 ms (4.4%) | 3.00 ms (4.0%) | 136.12 ms |

The strongest direct comparison to V4 is the four-decode, 64-token intermediate prefill step. Across the Pressure runs, median host step time fell from 54.68 to 45.63 ms. That 9.05 ms difference is close to V4's paired 9.34 ms on a fixed history. The absolute times grew. Cache layout, attention masks, history lengths and host staging all changed. The experiment cannot assign the extra time to one of them. Policy runs were grouped on one GPU, so small differences need independent repetition.

**Why the two winners differ.** Hybrid 64 cut the gap by 16.19 ms relative to Hybrid 128, while Pressure p95 first-token delay grew by 1,359 ms and makespan grew by 1,324 ms. The smaller chunks took 119 scheduler steps against 67. Hybrid 64 pays for smoother streams with slower admission and completion. Keep both as fixed operating points rather than switching on a workload label.

**Why 124 lost.** In the [layer 14 sweep](#notebook-outputs), increasing total packed rows from 128 to 129 raised median Hybrid time by 42.8–43.8% for every tested decode width. Yet 124 only stays under that boundary with at most four decode rows. Of 62 mixed Pressure steps, 31 crossed it. Each run also had 12 short eager calls. The worst gap ended in a 4- or 24-token eager tail in all six Manual and Hybrid 124 runs. A captured-tail control would be needed to isolate that penalty.

## Why the known failure did not recur

The singleton still had the exact tie on stream 3 at decode step 27, output token 28. Hybrid 128 returned 6467 in all three Pressure runs. [V4](#notebook-outputs) returned 7236 when fed the V3 Hybrid history. V3 initialized the four streams together at equal length, then mixed six rounds. In [V5](#notebook-outputs) the first three decode groups have one, two and three rows respectively. At the first long prefill their past lengths are already 131, 130, 129 and 128. Later groups grow beyond four, and attention uses a padded 832-position mask. Those are different numerical histories. This run cannot say which change preserved the tie winner. Retain the old case alongside any new correctness tests. Up+Down 128 passed the tested cases and remains unproven on unseen inputs.

## The next experiment belongs at the attention and KV boundary

For every Manual 128 and Hybrid 128 Pressure trial, the [worst gap](#notebook-outputs) starts in a six-decode step that finishes a prefill and ends in the following seven-decode step. In Hybrid 128 trial 1, about 3.43 ms remained after the earlier decode callback and 67.06 ms elapsed through the next callback. The new step starts with past lengths **155, 154, 153, 152, 780, 774, 768**. The prior step's final vocabulary projection contributes to that interval. The seven-row shape and the admission transition coincide, so this does not isolate attention cost.

In [WriteKV.update](../mlp_consolidation.ipynb) each layer selects all 832 stored positions for each participating row. For the example above the decode gather selects 5,824 positions per K or V tensor, of which 2,943 are live after the write. This calculation counts logical positions for each step. It excludes prefill and does not measure DRAM reads, kernel time or achievable speedup.

| Decode layout, 128-token policy | Burst positions per layer | Pressure positions per layer |
|---|---:|---:|
| Current full capacity | 229,632 | 256,256 |
| Trim each batch to its longest live history | 144,046 | 220,656 |
| Round each row up to a 128-position bucket, capped at 832 | 123,648 | 147,968 |
| Sum of live positions | 91,632 | 121,696 |

**The important distinction is where padding happens.** On Pressure the steady streams average 152 live positions, while sequences from the long prompts average 776. In 41 of 66 decoding steps, short and long histories coexist. A single batch-wide trim removes only 13.9% of selected positions. The per-row bucket estimate removes 42.3%, before accounting for extra dispatch, regrouping and graph shapes.

For the next lab, keep Manual 128's scheduler and MLP fixed. First compare full-width gathering, batch-length trimming and length-grouped attention with original row order restored before the MLP. Measure KV movement, attention time, extra launches, graph coverage and the six-to-seven transition separately. Recheck exact IDs on all three fixtures and the old tied histories before combining a winner with Up+Down.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[mlp_consolidation.ipynb](../mlp_consolidation.ipynb) → `mlp-consolidation.zip`

| Measurement | File in the export |
|---|---|
| matched packing comparisons | `results/contrasts.csv` |
| layer 14 sweep | `results/boundary-ratios.csv` |
| V5 | `results/hybrid128-pressure-1.json` |
| worst gap | `results/worst-gaps.csv` |
| Public medians | `results/summary.csv` |
| Every run | `results/runs.csv` |

[mlp_t4_lab_v4.ipynb](../mlp_t4_lab_v4.ipynb) → `mlp-t4-v4.zip`

| Measurement | File in the export |
|---|---|
| V4 | `results/regression.csv` |
