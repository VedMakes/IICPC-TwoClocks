# C11 · Exact prefill transfers, Expanded wins under load

[Notebook](../C11_exact_prefill_and_serving.ipynb) · [Output files](#notebook-outputs)

Keep **C8A Adaptive + Expanded** as the competition control. Test whether a waiting request can start immediately in two parts. Keep **Scratch** when memory is tight. For the isolated 768-token problem, **Gate6** and **Trim4** both help, but neither reliably clears 2×.

All phases completed on a Tesla T4. The audit checked all 13,824 IDs in 448 single runs and all 24,036 IDs in 108 serving runs against stock. No mismatches. All 1,239 [decode checks](#notebook-outputs) and 28 [prefill checks](#notebook-outputs) passed. Only the untimed checks compare internals. These results cover the tested prompts, shapes and software versions.

## Serving

| Policy | Local subtotal / 70 | Core traces at least 2× | Public Burst p95 TTFT | Public Pressure worst gap |
|---|---:|---:|---:|---:|
| Stock | 50.00 | 0/8 | 9,265 ms | 442.13 ms |
| C8A Adaptive + Pieces | 69.69 | 6/8 | 4,696 ms | 163.66 ms |
| C8A Adaptive + Expanded | 69.92 | 7/8 | 4,380 ms | 145.61 ms |
| C8A Adaptive + Scratch | 69.84 | 7/8 | 4,518 ms | 150.52 ms |

All guards passed. Expanded improved the primary metric over Adaptive in 27 of 27 same-trace, same-round comparisons, including the additional stress trace. Scratch won 26 of 27. The score caps each trace at 2×, masking gains on already fast traces. Only three repetitions were taken. The local suite and synchronous host acknowledgements approximate the competition. The serving arms used the same C8A chunked prefill. They did not incorporate the isolated layer-by-layer plans.

### Why p10_mix missed

The stock median of 255.56 ms sets a 127.78 ms target. Expanded reached 129.85 ms. The [worst windows](#notebook-outputs) all contain five decodes and a 128-token WIDE prefill. The trace reconstructs the same decision at zero-based step 12 every time.

| Replay | Predicted gap | Scheduler limit | Observed worst | Largest gap outside that transition |
|---|---:|---:|---:|---:|
| 1 | 129.76 | 117.53 | 129.85 | 124.09 |
| 2 | 130.39 | 116.98 | 130.55 | 123.18 |
| 3 | 129.82 | 117.48 | 129.62 | 124.29 |

All values in ms. Request 8204 had waited through three other prefill starts. The [split condition](../C11_exact_prefill_and_serving.ipynb) forbids interruption at three skips. The [selection rule](../C11_exact_prefill_and_serving.ipynb) already gives waiting requests priority.

**Next experiment.** Preserve priority and start the waiting request immediately. Permit a split when the forecast exceeds the limit and guarantee resumption on the next step. Compare against unchanged Expanded on all traces. Inspect the next gap, TTFT and makespan for displaced delay. The last column describes the recorded schedule. It cannot predict the revised schedule.

## Isolated 768-token requests

| Change | Median paired time to first token saved | Faster pairs |
|---|---:|---:|
| WIDE to layer-by-layer serial | 1.78 ms | 45/56 |
| Serial to Gate4 | 10.88 ms | 56/56 |
| Serial to Gate6 | 14.26 ms | 56/56 |
| Gate4 to Trim4 | 4.51 ms | 55/56 |
| WIDE to Trim4 | 16.72 ms | 56/56 |

Each comparison pairs runs by prompt and rotation round. Medians need not add. The projection audit on long-0 found zero changed gate or up values across 642,252,800 comparisons including overlapping four- and six-chunk checks. Packing down changed 25,136,808 of 55,050,240 values. Keep down separate.

| Prompt | Outputs | WIDE + Expanded | Gate6 + Expanded | Trim4 + Expanded |
|---|---:|---:|---:|---:|
| hold-1 | 8 | 1.530× | 1.605× | 1.616× |
| hold-0 | 16 | 1.867× | 1.920× | 1.928× |
| long-0 | 16 | 1.685× | 1.735× | 1.731× |
| long-1 | 32 | 1.804× | 1.846× | 1.844× |
| new-2 | 32 | 1.968× | 2.003× | 2.004× |
| long-2 | 48 | 1.870× | 1.902× | 1.900× |
| long-3 | 64 | 1.903× | 1.922× | 1.928× |

Only new-2 crossed 2× by the ratio of medians. Gate6 and Trim4 had 1.03 and 1.48 ms to spare. Each cleared the threshold in only four of eight paired rounds. Prompts vary with budget.

### Why the ratios fell from C10

Across the five identical requests, the median of per-case decode times per generated token after the first, including migration, moved from **42.92 to 39.25 ms for stock** and **19.71 to 19.61 ms for Expanded**. C10 used four rounds and C11 used eight. The cause of the shift in stock time is unresolved. At C11's median stock time, half is about 19.62 ms. That leaves little room for decode to offset a slower-than-half prefill. Use fresh paired stock measurements and report absolute times alongside ratios.

## Compact prepared KV

Scratch preserved 12-head products while cutting private prepared capacity from 273 to 45.5 MiB per request plus a common 9.75 MiB buffer. The median paired steady decode penalty was 1.33 ms per token across 56 comparisons. Scratch was slower in all 56. On the public Burst trace, median peak allocated memory fell from 5,446 to 3,619 MiB. On p8_768 it fell from 4,832 to 3,697 MiB while the worst gap rose from 137.68 to 142.12 ms. The measured peaks include graphs, weights and temporary storage. Eight admitted requests do not necessarily hold eight migrated caches at the same instant.

## Notebook outputs

Run the linked notebook to generate the export. The paths below are inside the ZIP. The repository contains the notebook source. The exported data and separate audit scripts were kept outside GitHub.

[C11_exact_prefill_and_serving.ipynb](../C11_exact_prefill_and_serving.ipynb) → `C11_exact_prefill_and_serving.zip`

| Measurement | File in the export |
|---|---|
| decode checks | `C11_exact_prefill_and_serving/qualification/gates.csv` |
| prefill checks | `C11_exact_prefill_and_serving/single/prefill_checks.csv` |
| Scores | `C11_exact_prefill_and_serving/results/board.csv` |
| Per-trace medians | `C11_exact_prefill_and_serving/results/traces.csv` |
| Paired comparisons | `C11_exact_prefill_and_serving/results/contrasts.csv` |
| worst windows | `C11_exact_prefill_and_serving/results/worst.csv` |
| P10 trial 1 | `C11_exact_prefill_and_serving/results/expanded-p10_mix-1.json` |
| P10 trial 2 | `C11_exact_prefill_and_serving/results/expanded-p10_mix-2.json` |
| P10 trial 3 | `C11_exact_prefill_and_serving/results/expanded-p10_mix-3.json` |
| Individual cases | `C11_exact_prefill_and_serving/single/cases.csv` |
| Projection audit | `C11_exact_prefill_and_serving/single/projections.csv` |
| Raw timings | `C11_exact_prefill_and_serving/single/live.json` |
