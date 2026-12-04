"""Simulate an online prediction server with micro-batching, from measured service times.

Requests arrive at random (Poisson) at `rate` per second. `workers` processes take requests from one
queue. A free worker waits until `max_batch` requests are queued or the oldest has waited `max_wait`
seconds, then predicts them in one call. Service time and energy for a batch of n come from the measured
curve (linear between measured batch sizes), times a contention factor measured with all workers busy.

The simulator is checked against queueing theory in the tests (M/D/1 mean waiting time).
"""

from __future__ import annotations

import bisect
import heapq
import math
import random
from typing import Dict, List, Sequence


class Curve:
    """Service time and energy for any batch size, from (batch, seconds, joules) points."""

    def __init__(self, points: Sequence[Dict]):
        pts = sorted({int(p["batch"]): p for p in points}.values(), key=lambda p: p["batch"])
        if not pts:
            raise ValueError("empty curve")
        self.b = [p["batch"] for p in pts]
        self.s = [p["sec_per_call"] for p in pts]
        self.j = [p.get("joules_per_call", 0.0) or 0.0 for p in pts]

    def _interp(self, ys: List[float], n: float) -> float:
        b = self.b
        if len(b) == 1:
            return ys[0] * (n / b[0] if n > b[0] else 1.0)
        if n <= b[0]:
            return ys[0]
        i = bisect.bisect_left(b, n)
        if i >= len(b):
            i = len(b) - 1  # extrapolate from the last two points
        x0, x1, y0, y1 = b[i - 1], b[i], ys[i - 1], ys[i]
        return max(ys[0], y0 + (y1 - y0) * (n - x0) / (x1 - x0))

    def seconds(self, n: int) -> float:
        return self._interp(self.s, n)

    def joules(self, n: int) -> float:
        return self._interp(self.j, n)


def _pct(xs: List[float], q: float) -> float:
    if not xs:
        return math.nan
    k = (len(xs) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def simulate(curve: Curve, rate: float, workers: int = 1, max_batch: int = 1, max_wait: float = 0.0, *,
             contention: float = 1.0, energy_factor: float = 1.0, idle_w: float = 0.0,
             requests: int = 20000, warmup_share: float = 0.05, seed: int = 1) -> Dict:
    """Latency percentiles, throughput, utilisation and energy per request for one serving setup."""
    if rate <= 0 or workers < 1 or max_batch < 1:
        raise ValueError("rate, workers and max_batch must be positive")
    capacity = workers * max_batch / (curve.seconds(max_batch) * contention)
    if rate >= 0.98 * capacity:
        return {"stable": False, "capacity": capacity}
    rnd = random.Random(seed)
    arr = []
    t = 0.0
    for _ in range(requests):
        t += rnd.expovariate(rate)
        arr.append(t)
    free = [(0.0, w) for w in range(workers)]
    heapq.heapify(free)
    lat = [0.0] * requests
    head = 0
    busy = 0.0
    joules = 0.0
    batches = 0
    while head < requests:
        f, w = heapq.heappop(free)
        earliest = max(f, arr[head])
        full_at = arr[head + max_batch - 1] if head + max_batch - 1 < requests else math.inf
        d = max(earliest, min(full_at, arr[head] + max_wait))
        end = bisect.bisect_right(arr, d, lo=head, hi=min(requests, head + max_batch))
        n = max(1, end - head)
        service = curve.seconds(n) * contention
        finish = d + service
        for i in range(head, head + n):
            lat[i] = finish - arr[i]
        busy += service
        joules += curve.joules(n) * energy_factor
        batches += 1
        head += n
        heapq.heappush(free, (finish, w))
    skip = int(requests * warmup_share)
    xs = sorted(lat[skip:])
    span = max(arr[-1], max(f for f, _ in free)) - arr[0]
    dynamic = joules / requests
    static = idle_w * span / requests
    return {
        "stable": True, "capacity": capacity, "rate": rate, "workers": workers, "max_batch": max_batch, "max_wait": max_wait,
        "mean": sum(xs) / len(xs), "p50": _pct(xs, 0.5), "p95": _pct(xs, 0.95), "p99": _pct(xs, 0.99),
        "utilisation": busy / (workers * span), "mean_batch": requests / batches,
        "joules_per_request": dynamic + static, "dynamic_joules_per_request": dynamic, "static_joules_per_request": static,
    }
