"""How many CPUs this process may really use.

``os.cpu_count()`` reports the host's logical CPUs. Inside a container or a cgroup with a CPU quota, or
with a restricted affinity mask, the usable number is often much lower, and libraries that default to
"all logical cores" (XGBoost, LightGBM, OpenMP in general) then run more threads than they get CPU time
for. This module reads the affinity mask, the cgroup v2 or v1 quota and the core topology on Linux.
"""

from __future__ import annotations

import glob
import math
import os
from typing import Dict, List, Optional


def _read(path: str) -> Optional[str]:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def cgroup_cpu_limit(root: str = "/sys/fs/cgroup") -> Optional[float]:
    """CPU quota in CPUs (for example 2.5), or None when there is no limit."""
    v2 = _read(os.path.join(root, "cpu.max"))
    if v2:
        parts = v2.split()
        if parts and parts[0] != "max":
            try:
                return int(parts[0]) / int(parts[1] if len(parts) > 1 else 100000)
            except (ValueError, ZeroDivisionError):
                return None
        return None
    quota = _read(os.path.join(root, "cpu", "cpu.cfs_quota_us")) or _read(os.path.join(root, "cpu,cpuacct", "cpu.cfs_quota_us"))
    period = _read(os.path.join(root, "cpu", "cpu.cfs_period_us")) or _read(os.path.join(root, "cpu,cpuacct", "cpu.cfs_period_us"))
    try:
        if quota and period and int(quota) > 0:
            return int(quota) / int(period)
    except (ValueError, ZeroDivisionError):
        pass
    return None


def allowed_cpus() -> List[int]:
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return list(range(os.cpu_count() or 1))


def core_map(cpus: List[int], sysfs: str = "/sys/devices/system/cpu") -> Dict[int, tuple]:
    """Logical CPU -> (package, core). Empty when the topology is not readable."""
    out = {}
    for c in cpus:
        pkg = _read(f"{sysfs}/cpu{c}/topology/physical_package_id")
        core = _read(f"{sysfs}/cpu{c}/topology/core_id")
        if pkg is None or core is None:
            return {}
        out[c] = (int(pkg), int(core))
    return out


def topology(cgroup_root: str = "/sys/fs/cgroup", sysfs: str = "/sys/devices/system/cpu") -> dict:
    """Usable CPUs, physical cores among them, SMT, NUMA nodes and the cgroup quota."""
    cpus = allowed_cpus()
    cores = core_map(cpus, sysfs)
    physical = len(set(cores.values())) if cores else None
    quota = cgroup_cpu_limit(cgroup_root)
    usable = len(cpus)
    if quota is not None:
        usable = max(1, min(usable, math.floor(quota + 1e-9) or 1))
    numa = len(glob.glob(f"{sysfs.rsplit('/cpu', 1)[0]}/node/node[0-9]*")) or None
    # Physical cores you can expect to get: limited by the quota too.
    usable_physical = min(physical, usable) if physical else usable
    return {
        "host_logical": os.cpu_count() or 1,
        "allowed_logical": len(cpus),
        "cgroup_quota": quota,
        "physical_cores": physical,
        "smt": bool(physical and physical < len(cpus)),
        "numa_nodes": numa,
        "usable": usable,
        "usable_physical": usable_physical,
    }
