# T4 lab 03 — the step-27 winner followed the cache

[Notebook](../mlp_t4_lab_v3.ipynb) · [Previous findings](mlp-t4-v2-findings.md) · [Output files](#notebook-outputs)

**Decision.** Retain native batched decode and Manual 128 as controls. Advance Up+Down 128 as a partial batching candidate, with Hybrid 124 as the alternative that keeps each packed MLP at or under 128 rows. Retire the four observed failing paths from competition consideration in their present form. The passing policies need independent inputs and full replays.

## Reproduction and evidence

The extracted worker matches the notebook. The singleton ID list matches V2. The [environment](#notebook-outputs) records one T4, the pinned base checkpoint, torch 2.12.0+cu126 and Transformers 5.15.1 in FP16 with SDPA. I recomputed the mismatches in [the emitted sequences](#notebook-outputs) against the [reference](#notebook-outputs). All 48 trials began with matching IDs. Twelve of 16 configurations matched every position in each of three trials. Each of the other four failed all three times. These repetitions use the same workload.

| Which MLP projections were shared across prefill and decode at 128? | First differing decode step, zero-based request | Singleton → variant | Different IDs per free-running trial |
|---|---|---|---:|
| Gate only | 15, 0 | 11 → 323 | 31 |
| Up only | 15, 0 | 11 → 323 | 31 |
| Gate, up and down, separate activation | 27, 3 | 6467 → 7236 | 17 |
| Gate, up and down, packed activation (Hybrid) | 27, 3 | 6467 → 7236 | 17 |

Each failed at just one position when fed the exact singleton prefixes. The larger free-running counts include consequences of earlier different inputs. The three tied singleton positions in the Manual 128 comparison were steps 9, 15 and 27 on streams 2, 0 and 3, respectively. Two produced a mismatch in some policies. Down only, all three two-projection combinations, native, manual and the other hybrid schedules passed on these prompts. The interaction is nonmonotonic. Jointly packing gate and up passed even though packing either alone failed.

[Top candidates](#notebook-outputs) show that at step 27 the reference tied IDs 6467 and 7236 at 17.453125. The lower ID wins by contract. Hybrid lowered 6467 to 17.437500 while 7236 remained at 17.453125. At step 15 the reference tied 11 and 323 at 24.218750. Packing only gate or only up raised 323 to 24.234375. In both cases one local FP16 spacing (0.015625) changed the winner. The earliest differing score can occur before the earliest different ID. The logs do not imply every future mismatch will involve a tie.

## The causal experiment

[Raw swaps](#notebook-outputs) contain 77 branches. All 16 [cache controls](#notebook-outputs) and 94 [hook comparisons](#notebook-outputs) reproduced the expected winner. At both checkpoints, all continuations used native four-row decoding and identical token inputs. After step 6, 21 decode calls remained through the decision. After step 26, one remained.

| Keys | Values | Winner at step 27 from either checkpoint |
|---|---|---|
| Manual | Manual | 6467, tie |
| Manual | Hybrid | 6467, tie |
| Hybrid | Manual | 6467, tie |
| Hybrid | Hybrid | 7236, unique |

For these tested histories, moving all hybrid state into the manual path reproduced the error. Moving manual state into the hybrid path reversed it. Both components together were required to transfer it in this 2×2 comparison. This isolates history as a sufficient carrier under the tested continuation. It does not identify one bad head, neuron or key.

After step 26, replacing only the original prompt KV did nothing. The two paths already had identical prompt KV. Replacing only steps 1–6 restored the tie. Replacing only steps 7–26 also restored it. Either position range could stay hybrid if the other was replaced. Replacing just K or just V in either generated range also restored the tie. These are diagnostic interventions, not deployable corrections. They require a second history and the restored decision is still on the tie boundary.

At step 26, 22 of 28 individual layer replacements recovered the reference winner. The six that left 7236 were layers 0, 12, 14, 23, 25 and 26. Layer 0 is a useful negative control because its KV write precedes the first changed MLP. Layer group 14–20 did not restore the winner at step 6 but did at step 26. The sensitivity of this near-tie depends on the intervention time and surrounding state. Do not rank intrinsic layer importance by this single example.

## How differences enter the cache

[Layer drift](#notebook-outputs) tracks stream 3. Step 1, layer 0 began with equal normalized MLP inputs. Gate differed in 41 elements, up in 37, the product in 59 and the output in 128 of 1,536. The first different new keys (38 elements) and values (71) appeared in layer 1. The layer ordering explains this offset.

[Fixed-input probes](#notebook-outputs) across layers and steps 1 and 6 changed 0.31% of gate, 0.50% of up, 2.35% of down and 12.62% of full MLP output elements. These compare four rows with the same rows packed alongside the prefill. They isolate shape effects. They do not measure prediction impact directly.

[Hybrid versus manual KV](#notebook-outputs) after step 26 on the fourth stream, aggregated across layers:

| Positions | Keys changed | Values changed |
|---|---:|---:|
| Prompt | 0% | 0% |
| Mixed steps 1–6 | 63.86% | 77.75% |
| Native steps 7–26 | 61.10% | 76.13% |

Counts indicate unequal floating-point elements, not loss of that fraction of information. The later writes still differ because attention consumes earlier cached state. No changed input IDs were needed for this effect.

## Timing and what to measure next

Medians in milliseconds over three trials from [the summary](#notebook-outputs). The first four streams already had their initial tokens. The fifth request starts at time zero. Worst gap excludes the wait for the first timed decode. Timing includes host transfers, no judge IPC.

| Path | First decode | Fifth TTFT | Worst gap | 47 rounds | All checks |
|---|---:|---:|---:|---:|---|
| Native 128 | 41.0 | 611.0 | 118.9 | 2554.1 | Pass |
| Manual 128 | 79.5 | 472.1 | 84.9 | 2099.1 | Pass |
| Up+Down 128 | 85.6 | 468.5 | 81.5 | 2144.4 | Pass |
| Hybrid 124 | 78.9 | 528.3 | 84.6 | 2122.3 | Pass |
| Hybrid balanced | 81.7 | 519.6 | 81.9 | 2129.2 | Pass |
| Hybrid 64 | 77.3 | 878.4 | 84.3 | 2398.2 | Pass |
| Hybrid 128 | 98.5 | 459.9 | 88.9 | 2549.4 | Fail |

Native 128's individual TTFTs were about 611, 459 and 627 ms and its worst gaps were 119, 83 and 243 ms. The 243 ms spike occurred at step 15, after prefill ended. Native also delivers the first timed decode much earlier. A few milliseconds between policies is weak evidence given this variation. The published guard checks cannot be computed from this lab.

[Local timings](#notebook-outputs) show that at 64 rows the joint MLP saved 334 µs per sampled layer versus manual. Multiplying by 28 suggests 9.36 ms. The observed median mixed rounds differed by just 0.68 ms. At 128 rows the analogous estimates are 3.60 and 6.78 ms. The estimates are not additive predictions. Execution overlap and variation in short trials matter.

The [separate profiler](#notebook-outputs) captured Hybrid 128 with 37.93 ms of active kernels/copies in 126.37 ms, versus Hybrid 64 with 32.06 ms in 121.99 ms. The gaps stayed near 89 ms. Matching GPU events to CUDA runtime events using correlation IDs, 55.1 ms and 57.8 ms of those gaps occurred before the next matched launch began. The calculation sums positive intervals from the running end of GPU work to the next event's matched CPU launch start, capped by that GPU event's start. 2,730/2,843 and 2,646/2,815 activities were matched, respectively. It implicates late submission in the profiled process. The timing overhead is substantial, so these ratios cannot be applied directly to the unprofiled execution.

1. **Performance.** Alternate native, manual and Up+Down 128 with identical input shapes and warmed state. Compare eager versus CUDA Graph replay on a fixed-shape segment with stable buffers and identical masks. Keep host-visible commits outside capture. Record unprofiled timing, kernel gaps separately and exactness across both paths.
2. **Fidelity.** Add new low-margin prefixes, peer changes, unequal lengths and different chunk alignments. Keep both known failures as regression cases. Log first differing IDs before counting downstream divergence. A singleton retry using previously altered KV cannot guarantee recovery.
3. **Competition.** Run the actual public Burst and Pressure replays including admission and full first-to-second gaps before choosing a submission. Manual 128 is the conservative comparison, not a proven safe winner.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[mlp_t4_lab_v3.ipynb](../mlp_t4_lab_v3.ipynb) → `mlp-t4-v3.zip`

| Measurement | File in the export |
|---|---|
| environment | `results/environment.json` |
| the emitted sequences | `results/commits.json` |
| reference | `results/reference.json` |
| Top candidates | `results/top-candidates.json` |
| Raw swaps | `results/swaps.csv` |
| cache controls | `results/swap-controls.csv` |
| hook comparisons | `results/hook-control.csv` |
| Layer drift | `results/layer-drift.csv` |
| Fixed-input probes | `results/fixed-input.csv` |
| Hybrid versus manual KV | `results/cache-bands.csv` |
| the summary | `results/summary.csv` |
| Local timings | `results/local-summary.csv` |
| separate profiler | `results/timeline.csv` |
