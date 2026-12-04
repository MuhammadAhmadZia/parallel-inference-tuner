"""Find the fastest and most energy-efficient threads, processes and micro-batching for model inference."""

from .measure import default_batches, default_threads, idle_watts, process_grid, scaling, service_curve
from .recommend import advice, best_latency, best_offline, best_serving, contention_factors
from .report import format_markdown, format_text
from .simulate import Curve, simulate
from .threads import limit_threads, load, predictor, thread_env
from .topology import cgroup_cpu_limit, topology
from .tune import tune

__version__ = "0.1.0"
__all__ = [
    "Curve", "advice", "best_latency", "best_offline", "best_serving", "cgroup_cpu_limit", "contention_factors", "default_batches",
    "default_threads", "format_markdown", "format_text", "idle_watts", "limit_threads", "load", "predictor", "process_grid",
    "scaling", "service_curve", "simulate", "thread_env", "topology", "tune",
]
