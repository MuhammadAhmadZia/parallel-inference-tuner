---
name: parallel-inference-tuner
description: "Tunes threads, worker processes and micro-batching for ML model serving (XGBoost, LightGBM, scikit-learn, ONNX) on the target machine. Use for slow or costly CPU inference or container threads."
license: MIT
metadata:
  author: Ahmad Zia (https://www.ahmadzia.com)
  version: "0.1.0"
  companion-package: parallel-inference-tuner
---

# Tune parallel inference

Set threads, workers and batching for a model server from measurements on the machine it runs on, not from defaults or guesses.

## Step 1: Find how the model is served

Look in the code and deployment files for:

- the model library and file (XGBoost `.json`/`.ubj`, LightGBM `.txt`, CatBoost `.cbm`, joblib/pickle, ONNX),
- how requests reach it: web framework, worker count (gunicorn `-w`, uvicorn `--workers`, Celery concurrency, Kubernetes replicas), batch scoring jobs,
- thread settings: `n_jobs`, `nthread`, `num_threads`, `thread_count`, `intra_op_num_threads`, `OMP_NUM_THREADS`, `torch.set_num_threads`,
- CPU limits: Kubernetes `resources.limits.cpu`, Docker `--cpus`, the instance type,
- the traffic (requests per second at peak) and the latency target, from the user or monitoring.

Flag at once any setup where workers x threads is above the CPU limit, or where thread counts are left at defaults inside a CPU-limited container.

## Step 2: Measure on the target machine

Run on the same instance type and container limits as production (not a laptop). Use a few thousand real feature rows without the target column.

```bash
pip install "parallel-inference-tuner[all]"
parallel-inference-tuner model.json --data rows.csv --drop target --rate PEAK_RPS --slo-ms TARGET_MS --md tuning.md
```

Add `--oversubscribe` to show the user what the current oversubscribed setup costs. For final numbers use `--min-time 0.5 --repeats 5` on a quiet machine. On bare-metal Linux as root, energy is measured with RAPL; elsewhere it is an estimate, and the report says so.

## Step 3: Apply the settings

- Set the worker count and the per-worker thread count from "Settings". Put the environment variables (`OMP_NUM_THREADS` and the BLAS ones) in the container or process manager so they apply before the model library loads.
- Also set the library's own option explicitly (for example XGBoost `nthread`, LightGBM `num_threads`), so a library upgrade cannot change it.
- If the recommendation uses micro-batching, add a small batching layer in front of `predict` (collect requests up to max batch or max wait, predict once, return each result). Keep the wait under half the latency target.
- For ONNX Runtime, keep `session.intra_op.allow_spinning` at `"0"` unless the last fraction of a millisecond matters.

## Step 4: Verify

Load-test the changed service at the planned rate and compare p95/p99 latency and CPU use with the prediction and with the old setup. The simulator assumes steady random arrivals; leave headroom for bursts.

## Report

Before and after: settings, predicted and measured latency, throughput per instance, and energy per prediction. Say whether energy was measured (RAPL) or estimated, and that the results hold for this machine type only.
