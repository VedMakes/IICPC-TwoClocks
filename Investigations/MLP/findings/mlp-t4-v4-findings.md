# T4 lab 04 — When faster MLPs reach the end of the round

[Notebook](../mlp_t4_lab_v4.ipynb) · [Previous findings](mlp-t4-v3-findings.md) · [Output files](#notebook-outputs)

**At 64 prefill tokens, packing four decode rows into the prefill MLP saved 9.34 ms per round under CUDA Graph replay.** V3’s estimate from isolated MLPs was 9.36 ms. The strongest evidence comes from within V4. On the same fixed histories, packing saved 3.64 ms in prepared eager mode and 9.34 ms under replay. Its advantage increased in 17 of 20 blocks. Replay also cut the median four-stream decode time from 40.26 to 20.23 ms without packing anything.

## Where the time went

Manual runs the decode and prefill MLPs separately after independent attention. Hybrid combines their rows for all three MLP projections. Up+Down keeps the gate projection separate. All paths use the same model weights. The row count in a policy name is the prefill length, so Hybrid 64 feeds 68 rows to the MLP.

The 64-row traces let us check whether the MLP kernels became faster under replay. I summed GPU durations of the gate, up and down matrix multiplications in each of 28 layers. The repeated kernel order gives four attention projections per stream, then six MLP projections for Manual or three for Hybrid, followed by one vocabulary projection after the last layer. The counts match 393 and 309 GEMMs respectively. The sums exclude activations, concatenations, reductions and inter-kernel gaps.

| Execution at 64 | Manual MLP GEMMs | Hybrid MLP GEMMs | GPU time saved in GEMMs | Unprofiled paired round saving |
|---|---:|---:|---:|---:|
| Eager | 23.31 ms | 13.82 ms | 9.49 ms | 3.64 ms |
| One graph | 23.56 ms | 14.10 ms | 9.47 ms | 9.34 ms |

The local advantage was already present in eager execution. In the replay trace, the separate decode GEMMs cost 10.18 ms and the prefill GEMMs cost 13.38 ms. Packing added only about 0.71 ms over prefill alone. This is consistent with amortizing the cost of processing the same weights. These traces do not measure DRAM bytes or establish a particular cache hit rate.

**Why the savings can disappear.** A GPU that finishes one operation earlier can end up waiting longer for the next one to be submitted. For Hybrid 64, median host submission fell from 65.22 to 1.58 ms while unprofiled wall time fell from 67.31 to 31.80 ms. These intervals overlap. The [separate trace](#notebook-outputs) shows 2,784 kernels in both runs, with 2,784 individual kernel launches replaced by one graph launch. The uncovered time between GPU activities fell from 88.13 to 1.33 ms. Kernel names, grid sizes and block sizes matched in order across eager and replay for all five profiled pairs.

The profiled eager span was 117.76 ms, much longer than the unprofiled median. The 88 ms figure cannot be used as recoverable latency. The measured paired saving for replaying Hybrid 64 was **35.56 ms**. This supports a host submission bottleneck. It does not separate Python, framework, allocator and driver costs.

## Does the finding generalize across the tested shapes?

Each row compares a candidate with Manual at the same prefill size. Positive values favor the candidate. The final column takes the replay saving minus the eager saving inside each block, then takes the median. Medians do not generally subtract. Brackets give within-session 95% bootstrap intervals across 20 blocks.

| Candidate | Eager saving, ms | Replay saving, ms | Extra saving with replay, ms |
|---|---:|---:|---:|
| Hybrid 64 | 3.64 | 9.34 [9.22, 10.16] | 6.45 [4.34, 7.77] |
| Hybrid 124 | 3.58 | 10.84 [10.26, 11.66] | 7.28 [5.74, 9.62] |
| Hybrid 128 | 2.71 | 7.48 [6.91, 7.94] | 4.60 [3.77, 8.35] |
| Up+Down 128 | −0.88 | 4.80 [4.36, 5.15] | 4.98 [1.36, 7.61] |

All four candidates beat their Manual graph control in every block. V3’s rough local extrapolation also came close at 124 rows (10.45 ms), but underestimated the 128-row result (3.60 ms). V3’s 0.68 ms difference at 64 came from a different, changing workload. V4’s within-block interaction is the better test of masking. The standard run omitted 125, so it cannot isolate a performance discontinuity at 129 packed rows.

[One graph versus several](#notebook-outputs) gives us some flexibility. The paired cost of four graphs over one was 0.06 ms for decode and 0.08 ms for Hybrid 64, with both intervals crossing zero. With 28 graphs it was 0.32 and 0.69 ms. These are consecutive launches without scheduling or synchronization between pieces. They show that layer boundaries can be inexpensive under these conditions.

## What the run actually validates

I verified the ZIP against the extracted files, both workers against the notebook and the public inputs against V3. Both workers exited successfully with [no capture failures](#notebook-outputs). I recomputed the wall medians, p95s and primary paired effects from 640 trials across 32 configurations. All 54 [tensor comparisons](#notebook-outputs) passed, including changed and restored input buffers. The independent four-stream IDs through decode step 27 matched V3. The 640 timed observations all returned the correct four IDs for the **same second decode step**.

The [history probes](#notebook-outputs) changed KV contents at fixed addresses. With Manual history the singleton ties survived. With Gate 128 history, step 15 on stream 0 changed from 11 to 323. With Hybrid 128 history, step 27 on stream 3 changed from 6467 to 7236. Native, prepared and replayed final steps agreed in both failures. The altered histories were built eagerly. Accurate replay cannot undo earlier numerical drift.

## Next experiment — can one graph survive a growing history?

**Start with Manual decode and stable KV buffers.** The timed past length here was always 129 for decode and 128 for prefill. A graph keyed by exact past length might run once per stream group. The [warmup and capture estimates](#notebook-outputs) imply about nine uses for decode or Hybrid 64, ten for Hybrid 124 and eighteen for Up+Down 128 to pay back setup if fully charged. The rules exclude setup and warmup and require fresh request and KV state. Report cold costs separately and count any new captures during replay.

1. Compare dynamic eager, fixed-capacity eager and replay with identical live lengths and positions. Advance the cache on every step. Check all IDs against independent singletons, including tied positions, uneven lengths, slot reuse and changes in batch size. Isolate changes from padding or masks before attributing any differences to capture.
2. If that holds, compare sequential decode-first replay, Manual 128, Hybrid 124 and Up+Down 128. Keep Hybrid 128 as a failure control. A 768-token prompt takes seven chunks at 124 versus six at 128. Hybrid 64 needs twelve. A faster round can still delay the first token.
3. Measure host-visible first commits, every consecutive gap, p95 TTFT, makespan, peak memory, graph hits and misses on both public traces. Include staging and fallback costs. Under the [practice scoring checks](../../../audit.py), even one wrong ID can remove a trace from latency scoring. V4 establishes a fixed-round opportunity and leaves full serving performance open.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[mlp_t4_lab_v4.ipynb](../mlp_t4_lab_v4.ipynb) → `mlp-t4-v4.zip`

| Measurement | File in the export |
|---|---|
| separate trace | `results/timeline.csv` |
| One graph versus several | `results/summary.csv` |
| no capture failures | `results/failures.json` |
| tensor comparisons | `results/parity.json` |
| history probes | `results/regression.csv` |
| warmup and capture estimates | `results/setup.csv` |
| Raw V4 trials | `results/trials.csv` |
| Paired comparisons | `results/paired.csv` |
