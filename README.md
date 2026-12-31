# Drafts on Two Clocks

The competition adapter serves greedy Qwen2.5-1.5B requests on a single NVIDIA T4. The Burst workload measures how soon requests receive their first token. Pressure measures the longest pauses during generation for four steady streams.

## Reproduce public practice

Run this command from the repository root on a fresh Colab T4 with model download access. Use a disposable checkout because the run replaces the saved practice files.

```bash
python benchmark/setup_t4.py && python practice.py
```

The setup script removes TorchAudio in that runtime and installs the pinned PyTorch 2.12.0+cu126, TorchVision and Transformers 5.15.1 environment. The root `requirements.txt` is empty because the adapter uses only the supplied dependencies. Keep Python assertions enabled.

[practice.py](practice.py) checks the model and cache against the reference, warms up the engine and runs three trials per variant on each public workload. It rotates the execution order and writes [results/practice.json](results/practice.json) and the [supporting traces](results/practice_evidence/). Public measurements use host callback times. The official judge records when it receives each token.

## Check the saved run

The offline audit uses the Python standard library. It checks request admission, emitted tokens, timestamps and timing guards, then rebuilds the per-trial and summary CSVs beside the traces.

```bash
python audit.py results/practice.json
```

| Additional check | Command |
|---|---|
| Tiny CPU model with PyTorch and Transformers installed | `python -m unittest discover -s tests -v` |
| Official public canary after T4 setup | `python canary.py` |
| Short optimized replay after T4 setup | `python practice.py --mini` |
| Public practice plus seven local stress workloads | `python practice.py --stress` |

## How the engine serves a request

While you’re reading a reply, someone sends a 768-token prompt. How much of it can the GPU read before you notice a pause?

[![One turn through the engine. Up to eight requests enter in arrival order. Live streams get one token each before the scheduler resumes a paused prompt, restores a matching prefix or runs a new chunk.](docs/architecture.png)](docs/architecture.png)

Each turn, the engine fills up to eight slots in arrival order. It decodes one token per live stream, emits each ID immediately, then reads part of a prompt. Finished requests release their slots.

### Four decisions behind the diagram

| Key | Mechanism | What it changes |
|---|---|---|
| **A** | [CUDA graph replay](https://github.com/VedMakes/IICPC-TwoClocks/blob/bfab0704841cb8fca88c5f4301ddd3b17268c77a/submission.py#L49-L137) | Replay fixed operations around attention to reduce CPU launches. Attention reads the actual history length. Untested prefill shapes use the original model without padding. |
| **B** | [Exact prefix reuse](https://github.com/VedMakes/IICPC-TwoClocks/blob/bfab0704841cb8fca88c5f4301ddd3b17268c77a/submission.py#L355-L385) | When all prompt IDs through a nonfinal chunk match, restore a private copy of the saved keys and values (KV). Always run the final chunk for fresh scores. Snapshots expire with the replay. |
| **C** | [Adaptive prefill](https://github.com/VedMakes/IICPC-TwoClocks/blob/bfab0704841cb8fca88c5f4301ddd3b17268c77a/submission.py#L411-L445) | With up to three live decoders, a second chunk can run if both timing checks pass. With four to seven, a 128-token chunk can pause after layer 14 of 28. The next turn decodes live streams before resuming it. |
| **D** | [Prepared KV](https://github.com/VedMakes/IICPC-TwoClocks/blob/bfab0704841cb8fca88c5f4301ddd3b17268c77a/submission.py#L139-L164) | On the first decode, prepare FP32 keys and values for each query head. Later steps prepare only the new position. Attention still reads the full visible history. |

Why serve requests individually? In a [four-prompt experiment](Investigations/competetion/findings/C1-findings.md), batching changed two of 128 greedy decisions. Retrying the last step alone fixed neither because earlier rounding differences had already entered the saved KV.

### Between tokens 37 and 38

In [Pressure trial 2](results/practice_evidence/pressure-optimized-2.json), five streams were live when the engine picked prompt `p3` at step 36. The [scheduler](https://github.com/VedMakes/IICPC-TwoClocks/blob/bfab0704841cb8fca88c5f4301ddd3b17268c77a/submission.py#L338-L353) forecast a **139.53 ms** gap if the whole chunk ran. That exceeded its **113.24 ms** threshold, so it [paused after layer 14](https://github.com/VedMakes/IICPC-TwoClocks/blob/bfab0704841cb8fca88c5f4301ddd3b17268c77a/submission.py#L125-L130).

Stream `s1` received token 37 at 3,908.25 ms and token 38 at 4,036.21 ms. Six decode calls took about 122 ms and the partial prefill took 5.70 ms. The observed gap was **127.96 ms**. The threshold triggers a pause, but the remaining decode work can still push the gap above it.

## Public practice results

The [raw timings](results/practice.json) give these medians over three runs per variant on a single Colab T4 with Qwen2.5-1.5B base in FP16. Speedups are relative to the FIFO baseline.

| Reader wait | Baseline | Ablation | Optimized | Speedup |
|---|---:|---:|---:|---:|
| Burst · p95 time to first token | 9,724.05 ms | 4,479.10 ms | 4,187.80 ms | **2.32×** |
| Pressure · p95 worst gap | 476.26 ms | 143.51 ms | 127.96 ms | **3.72×** |

All **5,472 token IDs** across 18 runs matched the [saved singleton oracle](results/practice_evidence/oracle.json). Burst includes queue time. Pressure takes the worst consecutive-token gap for each of the four designated streams, then computes p95 across those four values.

**Memory trade-off.** The ablation keeps the scheduler and restores native attention with a dynamic FP16 cache. On Burst, prepared KV reduced p95 by 291.3 ms while increasing peak GPU allocation by 2,089.4 MiB. Call order and chunk widths matched across all three Burst pairs. On Pressure, changes in decode speed can also change the schedule.

## Code entry points

- [submission.py](https://github.com/VedMakes/IICPC-TwoClocks/blob/bfab0704841cb8fca88c5f4301ddd3b17268c77a/submission.py#L450-L455) exports `make_engine(context, variant)` for `optimized` and `ablation`. Each call returns a fresh engine. The driver passes new requests to `step(arrivals, emit)`. The engine emits Python integer IDs until each request reaches its output budget, even after EOS.
- [replay.py](replay.py) implements the singleton reference, FIFO baseline and arrival clock. [audit.py](audit.py) checks recorded runs. Only the separate [canary check](canary.py) reads the official expected IDs from [public-oracle.json](public-oracle.json).
- The [MLP notebooks](Investigations/MLP/) and [competition notebooks](Investigations/competetion/) document the experiments behind the engine. Neither directory is needed at runtime.
