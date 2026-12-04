"""Turn measurements into settings: fastest single request, best batch throughput, best online setup under a latency target."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from .simulate import Curve, simulate

WAITS_MS = (0, 0.5, 1, 2, 5, 10, 20, 50)


def best_latency(curve: Sequence[Dict], tolerance: float = 0.05) -> Optional[Dict]:
    """Fastest batch-of-one setting; fewer threads win when within `tolerance` (they leave cores free and use less energy)."""
    ones = sorted((p for p in curve if p["batch"] == 1), key=lambda p: p["threads"])
    if not ones:
        return None
    fastest = min(p["sec_per_call"] for p in ones)
    return next(p for p in ones if p["sec_per_call"] <= fastest * (1 + tolerance))


def best_offline(scaling: Sequence[Dict], curve: Sequence[Dict]) -> Dict:
    """Highest throughput and lowest energy per row for bulk scoring."""
    pool = list(scaling) or [dict(p, procs=1, joules_per_row=(p["joules_per_call"] / p["batch"]) if p.get("joules_per_call") else None) for p in curve]
    fastest = max(pool, key=lambda p: p["rows_per_sec"])
    with_e = [p for p in pool if p.get("joules_per_row")]
    greenest = min(with_e, key=lambda p: p["joules_per_row"]) if with_e else None
    return {"fastest": fastest, "greenest": greenest}


def contention_factors(curve: Sequence[Dict], scaling: Sequence[Dict]) -> Dict[tuple, Dict]:
    """How much slower (and costlier in energy) each call gets when all workers run at once."""
    by = {(p["threads"], p["batch"]): p for p in curve}
    out = {}
    for s in scaling:
        single = by.get((s["threads"], s["batch"]))
        if not single:
            continue
        ideal = single["rows_per_sec"] * s["procs"]
        c = max(1.0, ideal / s["rows_per_sec"]) if s["rows_per_sec"] else 1.0
        single_j = single["joules_per_call"] / single["batch"] if single.get("joules_per_call") else None
        ef = (s["joules_per_row"] / single_j) if single_j and s.get("joules_per_row") else 1.0
        out[(s["procs"], s["threads"], s["batch"])] = {"contention": c, "energy_factor": max(ef, 0.5)}
    return out


def _factor(factors: Dict[tuple, Dict], procs: int, threads: int, batch: int) -> Dict:
    """Contention measured for this worker layout at the batch size closest to `batch` (log scale)."""
    import math
    keys = [k for k in factors if k[0] == procs and k[1] == threads]
    if not keys:
        return {"contention": 1.0, "energy_factor": 1.0}
    k = min(keys, key=lambda k: abs(math.log(k[2]) - math.log(batch)))
    return factors[k]


def best_serving(curve: Sequence[Dict], scaling: Sequence[Dict], rate: float, slo_s: float, *, quantile: str = "p95",
                 usable: int = 1, idle_w: float = 0.0, requests: int = 10000) -> Dict:
    """Workers x threads x max batch x max wait that meets the latency target at `rate` requests/s with the least energy."""
    factors = contention_factors(curve, scaling)
    configs = sorted({(k[0], k[1]) for k in factors}) if factors else sorted({(max(1, usable // t), t) for t in {p["threads"] for p in curve}})
    tried: List[Dict] = []
    feasible: List[Dict] = []
    for procs, threads in configs:
        pts = [p for p in curve if p["threads"] == threads]
        if not pts:
            continue
        curve_t = Curve(pts)
        for b in sorted({p["batch"] for p in pts}):
            f = _factor(factors, procs, threads, b)
            if b > 1024:
                continue
            for wait_ms in WAITS_MS:
                if wait_ms / 1000 > slo_s / 2 or (b == 1 and wait_ms):
                    continue
                r = simulate(curve_t, rate, workers=procs, max_batch=b, max_wait=wait_ms / 1000, contention=f["contention"],
                             energy_factor=f["energy_factor"], idle_w=idle_w, requests=requests)
                r.update({"threads": threads, "contention": f["contention"]})
                tried.append(r)
                if r["stable"] and r[quantile] <= slo_s:
                    feasible.append(r)
    feasible.sort(key=lambda r: (r["joules_per_request"], r[quantile]))
    fastest = min((r for r in tried if r["stable"]), key=lambda r: r[quantile], default=None)
    quickest = min(feasible, key=lambda r: (r[quantile], r["joules_per_request"]), default=None)
    return {"best": feasible[0] if feasible else None, "quickest": quickest, "fastest": fastest, "feasible": len(feasible), "tried": len(tried),
            "measured_contention": bool(factors), "quantile": quantile}


def advice(topo: Dict, curve: Sequence[Dict], scaling: Sequence[Dict], lib: str) -> List[str]:
    """Plain warnings about the machine and the library defaults."""
    notes = []
    if topo.get("cgroup_quota") is not None and topo["cgroup_quota"] < topo["host_logical"]:
        notes.append(f"This container may use {topo['cgroup_quota']:g} CPUs but sees {topo['host_logical']}. Libraries that default to all logical cores (XGBoost, LightGBM, OpenMP) will oversubscribe: set threads explicitly.")
    if topo.get("smt"):
        notes.append("Hyper-threading is on. Tree models rarely gain from the second thread of a core; compare threads equal to physical cores against all logical CPUs.")
    lat = best_latency(curve)
    if lat and lat["threads"] == 1 and max(p["threads"] for p in curve) > 1:
        notes.append("Single predictions are fastest on one thread: thread start-up costs more than it saves for small batches. Serve one request per call with 1 thread per worker and add workers instead.")
    if scaling:
        over = [s for s in scaling if s["procs"] * s["threads"] > topo["usable"]]
        fit = [s for s in scaling if s["procs"] * s["threads"] <= topo["usable"]]
        if over and fit and max(s["rows_per_sec"] for s in over) < max(s["rows_per_sec"] for s in fit):
            notes.append("Running more threads than CPUs lowered throughput here (oversubscription). Keep processes x threads at or below the usable CPUs.")
    if lib == "onnxruntime":
        notes.append("ONNX Runtime sessions here run with thread spinning off. Keep it off in production unless you need the last bit of latency: spinning threads burn CPU while waiting.")
    return notes
