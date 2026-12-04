"""One call that measures, simulates and recommends."""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from .measure import default_batches, default_threads, idle_watts, process_grid, scaling, service_curve
from .recommend import advice, best_latency, best_offline, best_serving
from .threads import library_of, load, thread_env
from .topology import topology


def tune(spec: Any, X: Any, *, threads: Optional[Sequence[int]] = None, batches: Optional[Sequence[int]] = None,
         rate: Optional[float] = None, slo_ms: Optional[float] = None, quantile: str = "p95", scale: bool = True,
         duration: float = 2.0, min_time: float = 0.2, repeats: int = 3, energy: str = "auto", tdp_watts: float = 85.0,
         idle_seconds: float = 2.0, oversubscribe: bool = False, log=lambda m: None) -> Dict:
    """Measure a model and recommend thread, process and batching settings.

    spec: a model object, a model file (XGBoost, LightGBM, CatBoost, joblib, pickle, ONNX) or a
    "module:function" factory. Process scaling needs a file or factory (workers load the model themselves).
    """
    topo = topology()
    usable = topo["usable"]
    ts = sorted(set(threads or default_threads(usable)))
    bs = sorted(set(batches or default_batches(min(1024, max(1, len(X)) * 8))))
    idle_w, method = idle_watts(energy, idle_seconds, tdp_watts)
    model = load(spec)
    lib = library_of(model)
    log(f"Usable CPUs: {usable} (host {topo['host_logical']}); energy: {method}")
    curve = service_curve(model, X, ts, bs, min_time=min_time, repeats=repeats, energy=energy, tdp_watts=tdp_watts, idle_w=idle_w, log=log)
    sc = []
    if scale and isinstance(spec, str) and usable > 1:
        big = max(b for b in bs if b <= 256) if any(b <= 256 for b in bs) else bs[0]
        for b in sorted({1, big}):
            sc += scaling(spec, X, process_grid(usable, ts, oversubscribe), b, duration=duration, energy=energy, tdp_watts=tdp_watts, idle_w=idle_w, log=log)
    elif scale and not isinstance(spec, str):
        log("Process scaling skipped: pass a model file or 'module:function' so worker processes can load the model.")
    lat = best_latency(curve)
    off = best_offline(sc, curve)
    serving = best_serving(curve, sc, rate, slo_ms / 1000, quantile=quantile, usable=usable, idle_w=idle_w) if rate and slo_ms else None
    settings = None
    if serving and serving["best"]:
        b = serving["best"]
        settings = {"workers": b["workers"], "threads_per_worker": b["threads"], "max_batch": b["max_batch"], "max_wait_ms": b["max_wait"] * 1000, "env": thread_env(b["threads"])}
    return {
        "library": lib, "topology": topo, "energy_method": method, "idle_watts": idle_w, "curve": curve, "scaling": sc,
        "latency": lat, "offline": off, "serving": serving, "settings": settings, "advice": advice(topo, curve, sc, lib),
        "request": {"rate": rate, "slo_ms": slo_ms, "quantile": quantile},
    }
