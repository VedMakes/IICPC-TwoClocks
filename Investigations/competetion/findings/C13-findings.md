# C13 · Frozen engine validation

[Notebook](../C13_consolidation.ipynb) · [Frozen adapter](../../../submission.py) · [Offline audit](../../../audit.py) · [Later public rerun](../../../results/practice.json)

**Run provenance.** The numbers below come from the original C13 validation. The repository’s [public practice JSON](../../../results/practice.json) records a later run of the same adapter, with 2.32× on Burst and 3.72× on Pressure. Compare each variant to its own run’s baseline.

Keep ANY + WIDE + Expanded as the competition candidate. The extracted adapter matched the source package byte for byte. All 68 qualification cases completed. The independent replay audit verified 14,436 emitted IDs across 81 timed runs, including repetitions and controls. Every measured variant passed the exactness, makespan and applicable first-token guards on every workload. All measurements use the local callback clock on a Colab T4. Only the organizers can measure the hidden suite.

## Public practice

| Workload and metric | Stock | Pieces with ANY | Expanded with ANY | Expanded vs stock |
|---|---:|---:|---:|---:|
| Burst p95 TTFT | 9,650.04 ms | 4,553.89 ms | 4,273.88 ms | 2.258× |
| Pressure worst steady gap | 448.64 ms | 148.03 ms | 130.20 ms | 3.446× |

The original C13 archive contains the public validation tables under `consolidation/results/practice_evidence/` in `trials.csv` and `summary.csv`.

Expanded beat Pieces and halved stock time in all six matched public comparisons. Relative to Pieces the primary times fell 6.15% on Burst and 12.05% on Pressure. The cost was higher peak allocation, about 2,089 MiB extra on Burst and 1,346 MiB on Pressure.

Burst provides the cleanest attribution. After normalizing decoder labels, the request order, operation sequence and token widths matched in all three pairs. Both optimized arms recorded medians of 189 decodes through p95, 4 cache hits, 10 pauses and 6 advances. On Pressure the scheduler used the same rule but responded to different observed decode costs. The operations in the worst gap included six decodes and one partial prefill in every optimized trial.

## Stress coverage

The original seven workloads are defined in [the stress fixtures](../../../tests/stress.json). The C13 export contains the original trial and summary tables under `consolidation/results/stress_evidence/`.

Expanded cleared 2× in all three repetitions on P10 Mix, B16 Waves, P8 768, Turn and Reuse. Sparse (1.229×) and Opaque (1.693×) missed in all three. Sparse repeatedly selected the same 382-token prompt at p95. Its final 126-token chunk used native execution, and the requests arrived in isolation. The decoder had little opportunity to improve first-token time. In Opaque the p95 request used WIDE throughout despite 14 native calls elsewhere in the trace. These traces do not establish how much an additional captured width would save.

P10's 124.55 ms gap cleared the current half-stock target by 13.53 ms. The earlier C12 ANY median was 127.02 ms against a different stock result and receipt path. The speedup increase cannot be attributed solely to the refactor.

## Reproduction

Use the [C13 notebook](../C13_consolidation.ipynb) to generate a new validation archive. The first run included 18 public and 63 stress replays. The repository retains a separate public rerun. From the repository root, check its 18 replays with the following command.

```sh
python3 audit.py results/practice.json
```

The [practice instructions](../../../README.md#reproduce-public-practice) describe how to collect fresh timings. To inspect a measured pause, compare [the rerun’s Pressure trial 2](../../../results/practice_evidence/pressure-optimized-2.json) at steps 36–37 with the [scheduler](../../../submission.py#L423-L443).
