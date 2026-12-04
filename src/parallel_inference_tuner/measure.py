"""Measurements: the service-time curve of one process, and throughput when several processes share the CPU."""

from __future__ import annotations

import multiprocessing as mp
import os
import statistics
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .threads import limit_threads, load, predictor, thread_env


def _rows(X: Any, n: int):
    """First n rows of X, repeating rows if X is shorter."""
    m = len(X)
    if n <= m:
        return X[:n]
    idx = np.arange(n) % m
    return X.iloc[idx] if hasattr(X, "iloc") else np.asarray(X)[idx]


def _meter(energy: str, tdp_watts: float):
    from greeninfer.energy import make_meter
    return make_meter(energy=energy, tdp_watts=tdp_watts)


def idle_watts(energy: str = "auto", seconds: float = 2.0, tdp_watts: float = 85.0) -> Tuple[float, str]:
    """Package power with nothing running (RAPL only; the CPU-time model has no idle power)."""
    m = _meter(energy, tdp_watts)
    if m.method != "rapl" or seconds <= 0:
        return 0.0, m.method
    m.start()
    time.sleep(seconds)
    r = m.stop()
    return r.joules / r.seconds, m.method


def service_curve(spec: Any, X: Any, threads: Sequence[int], batches: Sequence[int], *, min_time: float = 0.2,
                  repeats: int = 3, warmup: int = 2, energy: str = "auto", tdp_watts: float = 85.0,
                  idle_w: float = 0.0, log=lambda m: None) -> List[Dict]:
    """Seconds, CPU seconds and joules per predict call for every (threads, batch) pair, in this process.

    Each point runs the call in a loop for at least `min_time` seconds, `repeats` times, and keeps the
    median. Energy is RAPL package energy minus idle power when available, otherwise CPU time x TDP per
    logical core (Green Algorithms model).
    """
    model = load(spec)
    out = []
    for t in threads:
        with limit_threads(t):
            fn = predictor(model, t)
            for b in batches:
                Xb = _rows(X, b)
                for _ in range(warmup):
                    fn(Xb)
                secs, cpus, joules = [], [], []
                for _ in range(repeats):
                    m = _meter(energy, tdp_watts)
                    calls = 0
                    c0 = time.process_time()
                    m.start()
                    t0 = time.perf_counter()
                    while True:
                        fn(Xb)
                        calls += 1
                        if time.perf_counter() - t0 >= min_time:
                            break
                    r = m.stop()
                    wall = time.perf_counter() - t0
                    secs.append(wall / calls)
                    cpus.append((time.process_time() - c0) / calls)
                    joules.append(max(0.0, (r.joules - idle_w * r.seconds) / calls))
                s = statistics.median(secs)
                out.append({
                    "threads": int(t), "batch": int(b), "sec_per_call": s, "cpu_sec_per_call": statistics.median(cpus),
                    "joules_per_call": statistics.median(joules), "rows_per_sec": b / s,
                    "cv": (statistics.pstdev(secs) / s) if s > 0 and len(secs) > 1 else 0.0, "energy_method": m.method,
                })
                log(f"threads={t} batch={b}: {s * 1000:.3f} ms/call, {b / s:,.0f} rows/s")
    return out


def _worker(spec, Xb, threads, warmup, ready, start, stop_at, results):
    with limit_threads(threads):
        fn = predictor(load(spec), threads)
        for _ in range(warmup):
            fn(Xb)
        ready.wait()
        start.wait()
        calls = 0
        c0 = time.process_time()
        t0 = time.perf_counter()
        deadline = t0 + stop_at
        while time.perf_counter() < deadline:
            fn(Xb)
            calls += 1
        results.put({"calls": calls, "cpu": time.process_time() - c0, "wall": time.perf_counter() - t0})


def scaling(spec: Any, X: Any, configs: Sequence[Tuple[int, int]], batch: int, *, duration: float = 2.0,
            warmup: int = 2, energy: str = "auto", tdp_watts: float = 85.0, idle_w: float = 0.0,
            log=lambda m: None) -> List[Dict]:
    """Throughput and energy with `procs` worker processes of `threads` threads each, all busy.

    The model spec must be loadable in a new process: a file path or a "module:function" factory.
    Thread environment variables are set before each worker starts, so libraries that read them at
    import time (OpenMP, BLAS) see the limit.
    """
    if not isinstance(spec, str):
        raise TypeError("scaling() needs a model file path or a 'module:function' factory so workers can load it")
    ctx = mp.get_context("spawn")
    Xb = _rows(X, batch)
    logical = os.cpu_count() or 1
    out = []
    for procs, threads in configs:
        saved = {k: os.environ.get(k) for k in thread_env(threads)}
        os.environ.update(thread_env(threads))
        try:
            ready = ctx.Barrier(procs + 1)
            start = ctx.Event()
            q = ctx.Queue()
            ps = [ctx.Process(target=_worker, args=(spec, Xb, threads, warmup, ready, start, duration, q), daemon=True) for _ in range(procs)]
            for p in ps:
                p.start()
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        ready.wait()
        m = _meter(energy, tdp_watts)
        m.start()
        start.set()
        res = [q.get(timeout=duration + 120) for _ in range(procs)]
        r = m.stop()
        for p in ps:
            p.join(timeout=30)
        calls = sum(x["calls"] for x in res)
        wall = max(x["wall"] for x in res)
        cpu = sum(x["cpu"] for x in res)
        if m.method == "rapl":
            joules = max(0.0, r.joules - idle_w * r.seconds)
        else:
            joules = cpu * tdp_watts / logical
        rows = calls * batch
        out.append({
            "procs": procs, "threads": threads, "batch": batch, "rows_per_sec": rows / wall, "calls_per_sec": calls / wall,
            "joules_per_row": joules / rows if rows else None, "cpu_util": cpu / wall, "energy_method": m.method,
        })
        log(f"{procs} x {threads} threads, batch {batch}: {rows / wall:,.0f} rows/s")
    return out


def default_threads(usable: int) -> List[int]:
    xs = [1]
    while xs[-1] * 2 <= usable:
        xs.append(xs[-1] * 2)
    if usable not in xs:
        xs.append(usable)
    return xs


def default_batches(max_batch: int = 1024) -> List[int]:
    xs = [1]
    while xs[-1] * 2 <= max_batch:
        xs.append(xs[-1] * 2)
    return xs


def process_grid(usable: int, threads: Optional[Sequence[int]] = None, oversubscribe: bool = False) -> List[Tuple[int, int]]:
    """(processes, threads) pairs that fill the usable CPUs without oversubscribing (unless asked)."""
    ts = threads or default_threads(usable)
    grid = []
    for t in ts:
        p = max(1, usable // t)
        grid.append((p, t))
        if oversubscribe:
            grid.append((p * 2, t))
    return sorted(set(grid))
