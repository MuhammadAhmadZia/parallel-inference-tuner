"""Command line: parallel-inference-tuner MODEL --data X.csv [--rate 500 --slo-ms 20]"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from .report import format_markdown, format_text
from .tune import tune


def load_data(path: str, drop, max_rows: int):
    """Numeric feature rows as float32 (the same input greeninfer uses)."""
    if path.endswith(".npy"):
        return np.asarray(np.load(path, allow_pickle=False)[:max_rows], dtype=np.float32)
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover
        with open(path) as f:
            header = f.readline().strip().split(",")
        keep = [i for i, c in enumerate(header) if c not in drop]
        X = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=keep, max_rows=max_rows, dtype=np.float32)
        return X if X.ndim == 2 else X.reshape(-1, 1)
    df = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path, nrows=max_rows)
    df = df.head(max_rows).drop(columns=[c for c in drop if c in df.columns])
    return df.select_dtypes(include=["number", "bool"]).to_numpy(dtype=np.float32)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="parallel-inference-tuner", description="Find the fastest and most energy-efficient threads, processes and batching for a model on this machine.")
    p.add_argument("model", help="Model file (.json/.ubj XGBoost, .txt LightGBM, .cbm CatBoost, .joblib, .pkl, .onnx) or module:function factory")
    p.add_argument("--data", required=True, help="Sample input rows: .csv, .parquet or .npy (features only, or use --drop)")
    p.add_argument("--drop", nargs="*", default=[], help="Columns to drop from the data (for example the target)")
    p.add_argument("--rows", type=int, default=5000, help="Rows to read (default 5000)")
    p.add_argument("--threads", type=lambda s: [int(x) for x in s.split(",")], help="Thread counts to try, e.g. 1,2,4,8")
    p.add_argument("--batches", type=lambda s: [int(x) for x in s.split(",")], help="Batch sizes to try, e.g. 1,8,64,512")
    p.add_argument("--rate", type=float, help="Requests per second to plan online serving for")
    p.add_argument("--slo-ms", type=float, help="Latency target in milliseconds")
    p.add_argument("--quantile", default="p95", choices=["p50", "p95", "p99", "mean"], help="Which latency the target applies to")
    p.add_argument("--no-scaling", action="store_true", help="Skip the multi-process measurement")
    p.add_argument("--oversubscribe", action="store_true", help="Also try twice as many processes as fit")
    p.add_argument("--duration", type=float, default=2.0, help="Seconds per multi-process run (default 2)")
    p.add_argument("--min-time", type=float, default=0.2, help="Seconds per timing loop (default 0.2)")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--energy", default="auto", choices=["auto", "rapl", "cpu-time"])
    p.add_argument("--tdp", type=float, default=85.0, help="CPU TDP in watts for the CPU-time energy model")
    p.add_argument("--idle-seconds", type=float, default=2.0, help="Seconds to measure idle power with RAPL (0 to skip)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--md", help="Save a Markdown report")
    a = p.parse_args(argv)
    if (a.rate is None) != (a.slo_ms is None):
        p.error("--rate and --slo-ms go together")
    X = load_data(a.data, a.drop, a.rows)
    log = (lambda m: None) if a.json else (lambda m: print(f"> {m}", file=sys.stderr))
    r = tune(a.model, X, threads=a.threads, batches=a.batches, rate=a.rate, slo_ms=a.slo_ms, quantile=a.quantile,
             scale=not a.no_scaling, duration=a.duration, min_time=a.min_time, repeats=a.repeats, energy=a.energy,
             tdp_watts=a.tdp, idle_seconds=a.idle_seconds, oversubscribe=a.oversubscribe, log=log)
    if a.json:
        print(json.dumps(r, indent=2, default=str))
    else:
        print(format_text(r))
    if a.md:
        with open(a.md, "w") as f:
            f.write(format_markdown(r))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
