"""Text and Markdown reports."""

from __future__ import annotations

from typing import Dict


def _ms(s):
    return "n/a" if s is None else (f"{s * 1000:.2f} ms" if s < 1 else f"{s:.2f} s")


def _j(x):
    if x is None:
        return "n/a"
    return f"{x * 1000:.3f} mJ" if x < 1 else f"{x:.3f} J"


def format_text(r: Dict) -> str:
    t = r["topology"]
    L = ["Parallel inference tuning", f"Model library: {r['library']}   usable CPUs: {t['usable']} (host {t['host_logical']}{', quota ' + format(t['cgroup_quota'], 'g') if t['cgroup_quota'] else ''})   energy: {r['energy_method']}", ""]
    L.append("Time per call (ms) by threads and batch size:")
    threads = sorted({p["threads"] for p in r["curve"]})
    batches = sorted({p["batch"] for p in r["curve"]})
    by = {(p["threads"], p["batch"]): p for p in r["curve"]}
    L.append("  batch " + "".join(f"{f'{t} thr':>11}" for t in threads))
    for b in batches:
        L.append(f"  {b:>5} " + "".join(f"{by[(t, b)]['sec_per_call'] * 1000:>11.3f}" if (t, b) in by else f"{'':>11}" for t in threads))
    lat = r["latency"]
    if lat:
        L += ["", f"Fastest single prediction: {lat['threads']} thread(s), {_ms(lat['sec_per_call'])} per call."]
    off = r["offline"]
    f = off["fastest"]
    L.append(f"Bulk scoring, highest throughput: {f.get('procs', 1)} process(es) x {f['threads']} thread(s), batch {f['batch']}: {f['rows_per_sec']:,.0f} rows/s.")
    if off["greenest"]:
        g = off["greenest"]
        L.append(f"Bulk scoring, least energy: {g.get('procs', 1)} process(es) x {g['threads']} thread(s), batch {g['batch']}: {_j(g['joules_per_row'])} per row.")
    if r["scaling"]:
        L += ["", "All workers busy at once:"]
        for s in r["scaling"]:
            L.append(f"  {s['procs']:>2} proc x {s['threads']:>2} thr, batch {s['batch']:>4}: {s['rows_per_sec']:>12,.0f} rows/s  {_j(s['joules_per_row'])}/row")
    sv = r["serving"]
    if sv:
        q = sv["quantile"]
        L.append("")
        if sv["best"]:
            b = sv["best"]
            L.append(f"Online serving at {r['request']['rate']:g} requests/s with {q} under {r['request']['slo_ms']:g} ms ({sv['feasible']} of {sv['tried']} setups qualify):")
            qk = sv.get("quickest")

            def line(label, x):
                L.append(f"  {label}: {x['workers']} worker(s) x {x['threads']} thread(s), micro-batches of up to {x['max_batch']}, waiting at most {x['max_wait'] * 1000:g} ms")
                L.append(f"    predicted p50 {_ms(x['p50'])}, p95 {_ms(x['p95'])}, p99 {_ms(x['p99'])}, utilisation {x['utilisation']:.0%}, {_j(x['joules_per_request'])} per request")
            line("Least energy", b)
            if qk and (qk["workers"], qk["threads"], qk["max_batch"], qk["max_wait"]) != (b["workers"], b["threads"], b["max_batch"], b["max_wait"]):
                line("Lowest latency", qk)
                L.append("    Waiting a little to fill batches saves energy per request; choose the lowest-latency setup if the extra wait matters more.")
            if r["energy_method"] != "rapl":
                L.append("  (energy here is the CPU-time model, which has no idle power, so waiting to fill batches looks free; with RAPL on bare metal, idle power is included)")
            if not sv["measured_contention"]:
                L.append("  (workers were not measured together, so contention between them is not included; run with a model file to measure it)")
        else:
            fx = sv["fastest"]
            L.append(f"No setting meets {q} under {r['request']['slo_ms']:g} ms at {r['request']['rate']:g} requests/s." + (f" The best found: {q} {_ms(fx[q])} with {fx['workers']} x {fx['threads']} threads, batch {fx['max_batch']}." if fx else " The machine cannot keep up with that rate."))
    if r["settings"]:
        s = r["settings"]
        L += ["", "Settings:", f"  workers={s['workers']} threads_per_worker={s['threads_per_worker']} max_batch={s['max_batch']} max_wait_ms={s['max_wait_ms']:g}", "  env: " + " ".join(f"{k}={v}" for k, v in list(s["env"].items())[:3])]
    if r["advice"]:
        L += ["", "Notes:"] + [f"  - {a}" for a in r["advice"]]
    return "\n".join(L)


def format_markdown(r: Dict) -> str:
    lines = ["# Parallel inference tuning", "", "```", format_text(r), "```", "", "Method: service times measured per thread count and batch size (median of repeated timed loops); workers measured together to capture contention; online serving simulated with Poisson arrivals and micro-batching (checked against M/D/1 queueing theory). Energy from RAPL with idle power removed, or the Green Algorithms CPU-time model.", "", "_Made with [parallel-inference-tuner](https://www.ahmadzia.com/tools/parallel-inference-tuner)._"]
    return "\n".join(lines)
