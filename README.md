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

## Code entry points

- [submission.py](submission.py) exports `make_engine(context, variant)`. Each call returns an engine with its own request state. The driver passes newly released requests to `step(arrivals, emit)`. The engine emits Python integer token IDs until each request reaches its budget, including tokens after EOS.
- In the adapter, `Engine.choose`, `forecast` and `step` schedule decoding and prompt work. `Wide` captures common prefill shapes. `Expanded` prepares key and value tensors for reuse during optimized decoding. The ablation uses native attention with a dynamic cache under the same scheduling policy.
- [replay.py](replay.py) owns the reference model calls, FIFO baseline and arrival clock. [audit.py](audit.py) checks the recorded runs. Only the separate [canary check](canary.py) reads the official expected IDs from [public-oracle.json](public-oracle.json).

The [MLP notebooks](Investigations/MLP/) and [competition notebooks](Investigations/competetion/) document the experiments that led to this implementation. The runtime is independent of both directories.
