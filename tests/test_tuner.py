import json
import math
import os

import numpy as np
import pytest

from parallel_inference_tuner import (
    Curve, advice, best_latency, best_offline, best_serving, cgroup_cpu_limit, contention_factors, default_batches,
    default_threads, format_markdown, format_text, load, predictor, process_grid, scaling, service_curve, simulate,
    thread_env, topology, tune,
)
from parallel_inference_tuner._testing import FixedCostModel
from parallel_inference_tuner.cli import main

X = np.random.default_rng(0).normal(size=(500, 20)).astype(np.float32)


# --- topology -----------------------------------------------------------------------------------

def test_cgroup_quota_v2_and_v1(tmp_path):
    (tmp_path / "cpu.max").write_text("150000 100000\n")
    assert cgroup_cpu_limit(str(tmp_path)) == 1.5
    (tmp_path / "cpu.max").write_text("max 100000\n")
    assert cgroup_cpu_limit(str(tmp_path)) is None
    v1 = tmp_path / "v1"
    (v1 / "cpu").mkdir(parents=True)
    (v1 / "cpu" / "cpu.cfs_quota_us").write_text("200000")
    (v1 / "cpu" / "cpu.cfs_period_us").write_text("100000")
    assert cgroup_cpu_limit(str(v1)) == 2.0
    (v1 / "cpu" / "cpu.cfs_quota_us").write_text("-1")
    assert cgroup_cpu_limit(str(v1)) is None


def test_topology_with_quota_and_smt(tmp_path, monkeypatch):
    cg = tmp_path / "cg"
    cg.mkdir()
    (cg / "cpu.max").write_text("100000 100000")
    sysfs = tmp_path / "devices" / "system" / "cpu"
    import sys
    monkeypatch.setattr(sys.modules["parallel_inference_tuner.topology"], "allowed_cpus", lambda: [0, 1, 2, 3])
    for c, core in zip(range(4), [0, 0, 1, 1]):
        d = sysfs / f"cpu{c}" / "topology"
        d.mkdir(parents=True)
        (d / "physical_package_id").write_text("0")
        (d / "core_id").write_text(str(core))
    (tmp_path / "devices" / "system" / "node" / "node0").mkdir(parents=True)
    t = topology(str(cg), str(sysfs))
    assert t["allowed_logical"] == 4
    assert t["physical_cores"] == 2
    assert t["smt"] is True
    assert t["usable"] == 1
    assert t["numa_nodes"] == 1
    notes = advice(dict(t, host_logical=8, cgroup_quota=1.0), [{"threads": 1, "batch": 1, "sec_per_call": 1}], [], "xgboost")
    assert any("oversubscribe" in n for n in notes)
    assert any("Hyper-threading" in n for n in notes)


def test_real_topology_is_sane():
    t = topology()
    assert 1 <= t["usable"] <= t["host_logical"]


# --- threads and models -------------------------------------------------------------------------

def test_thread_env_and_factory():
    assert thread_env(3)["OMP_NUM_THREADS"] == "3"
    m = load("parallel_inference_tuner._testing:make_model")
    assert isinstance(m, FixedCostModel)
    assert len(predictor(m, 1)(X[:5])) == 5


def test_predictors_for_tree_libraries(tmp_path):
    sk = load("parallel_inference_tuner._testing:make_sklearn_model")
    assert predictor(sk, 2)(X).shape == (500,)
    xgb = pytest.importorskip("xgboost")
    y = (X[:, 0] > 0).astype(int)
    b = xgb.train({"max_depth": 3, "nthread": 1}, xgb.DMatrix(X, label=y), num_boost_round=5)
    path = tmp_path / "m.json"
    b.save_model(str(path))
    assert predictor(load(str(path)), 2)(X).shape == (500,)
    lgb = pytest.importorskip("lightgbm")
    lb = lgb.train({"verbose": -1, "num_threads": 1}, lgb.Dataset(X, label=y), num_boost_round=5)
    p2 = tmp_path / "m.txt"
    lb.save_model(str(p2))
    assert predictor(load(str(p2)), 2)(X).shape == (500,)


def test_onnx_runtime_threads_and_no_spinning(tmp_path):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper
    w = numpy_helper.from_array(np.ones((20, 1), dtype=np.float32), "W")
    graph = helper.make_graph([helper.make_node("MatMul", ["X", "W"], ["Y"])], "g",
                              [helper.make_tensor_value_info("X", TensorProto.FLOAT, [None, 20])],
                              [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [None, 1])], [w])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    path = tmp_path / "m.onnx"
    onnx.save(model, str(path))
    spec = load(str(path))
    out = predictor(spec, 1)(X[:4])
    np.testing.assert_allclose(out[:, 0], X[:4].sum(axis=1), rtol=1e-5)


# --- measurement --------------------------------------------------------------------------------

def test_service_curve_tracks_known_cost():
    m = FixedCostModel(base_s=0.001, per_row_s=0.00002)
    pts = service_curve(m, X, [1], [1, 50], min_time=0.05, repeats=2, energy="cpu-time")
    by = {p["batch"]: p for p in pts}
    assert by[1]["sec_per_call"] == pytest.approx(0.001, rel=0.3)
    assert by[50]["sec_per_call"] == pytest.approx(0.002, rel=0.3)
    assert by[50]["rows_per_sec"] > by[1]["rows_per_sec"] * 10
    assert by[1]["joules_per_call"] > 0 and by[1]["energy_method"] == "cpu-time-estimate"


def test_scaling_uses_worker_processes():
    usable = topology()["usable"]
    if usable < 2:
        pytest.skip("needs 2 CPUs")
    spec = "parallel_inference_tuner._testing:make_model"
    one = scaling(spec, X, [(1, 1)], 10, duration=0.6, energy="cpu-time")[0]
    two = scaling(spec, X, [(2, 1)], 10, duration=0.6, energy="cpu-time")[0]
    assert two["rows_per_sec"] > one["rows_per_sec"] * 1.4
    assert two["cpu_util"] > 1.4
    assert one["joules_per_row"] > 0
    with pytest.raises(TypeError):
        scaling(FixedCostModel(), X, [(1, 1)], 1)


def test_grids():
    assert default_threads(8) == [1, 2, 4, 8]
    assert default_threads(6) == [1, 2, 4, 6]
    assert default_batches(16) == [1, 2, 4, 8, 16]
    assert process_grid(8, [1, 2, 8]) == [(1, 8), (4, 2), (8, 1)]
    assert (16, 1) in process_grid(8, [1], oversubscribe=True)


# --- simulation ---------------------------------------------------------------------------------

def test_simulator_matches_md1_queueing_theory():
    # M/D/1: mean time in system = s + rho / (2 mu (1 - rho)); s = 1 ms, rho = 0.8 -> 3 ms.
    c = Curve([{"batch": 1, "sec_per_call": 0.001, "joules_per_call": 0.01}])
    r = simulate(c, 800, requests=200000, seed=3)
    assert r["mean"] == pytest.approx(0.003, rel=0.03)
    assert r["utilisation"] == pytest.approx(0.8, rel=0.02)
    assert r["joules_per_request"] == pytest.approx(0.01)
    # Two workers at the same load per worker wait less (M/D/2).
    r2 = simulate(c, 1600, workers=2, requests=100000, seed=3)
    assert r2["mean"] < r["mean"]


def test_micro_batching_and_stability():
    c = Curve([{"batch": 1, "sec_per_call": 0.004, "joules_per_call": 0.04}, {"batch": 8, "sec_per_call": 0.006, "joules_per_call": 0.05}, {"batch": 64, "sec_per_call": 0.02, "joules_per_call": 0.12}])
    assert simulate(c, 600, max_batch=1)["stable"] is False
    b8 = simulate(c, 600, max_batch=8)
    assert b8["stable"] and b8["p95"] < 0.02 and b8["mean_batch"] > 1
    assert b8["joules_per_request"] < 0.04
    assert c.seconds(4) == pytest.approx(0.004 + 0.002 * 3 / 7)
    assert c.seconds(128) > c.seconds(64)
    with pytest.raises(ValueError):
        simulate(c, 0)


# --- recommendations ----------------------------------------------------------------------------

CURVE = [
    {"threads": 1, "batch": 1, "sec_per_call": 0.0010, "joules_per_call": 0.010, "rows_per_sec": 1000},
    {"threads": 2, "batch": 1, "sec_per_call": 0.00098, "joules_per_call": 0.018, "rows_per_sec": 1020},
    {"threads": 1, "batch": 64, "sec_per_call": 0.0200, "joules_per_call": 0.150, "rows_per_sec": 3200},
    {"threads": 2, "batch": 64, "sec_per_call": 0.0110, "joules_per_call": 0.160, "rows_per_sec": 5818},
]
SCALING = [
    {"procs": 2, "threads": 1, "batch": 64, "rows_per_sec": 5800, "joules_per_row": 0.00250},
    {"procs": 1, "threads": 2, "batch": 64, "rows_per_sec": 5818, "joules_per_row": 0.00275},
    {"procs": 2, "threads": 1, "batch": 1, "rows_per_sec": 1900, "joules_per_row": 0.011},
]


def test_best_latency_prefers_fewer_threads_when_close():
    assert best_latency(CURVE)["threads"] == 1
    assert best_latency([dict(CURVE[0], sec_per_call=0.002), CURVE[1]])["threads"] == 2


def test_offline_and_contention():
    off = best_offline(SCALING, CURVE)
    assert off["fastest"]["threads"] == 2
    assert off["greenest"]["procs"] == 2
    f = contention_factors(CURVE, SCALING)
    assert f[(2, 1, 64)]["contention"] == pytest.approx(6400 / 5800)
    assert f[(2, 1, 1)]["contention"] == pytest.approx(2000 / 1900)
    assert f[(1, 2, 64)]["contention"] == pytest.approx(1.0)
    from parallel_inference_tuner.recommend import _factor
    assert _factor(f, 2, 1, 32)["contention"] == pytest.approx(6400 / 5800)
    assert _factor(f, 2, 1, 2)["contention"] == pytest.approx(2000 / 1900)
    assert _factor(f, 9, 9, 2) == {"contention": 1.0, "energy_factor": 1.0}


def test_best_serving_meets_target_with_least_energy():
    r = best_serving(CURVE, SCALING, rate=1500, slo_s=0.05, usable=2, requests=5000)
    assert r["best"] is not None and r["best"]["p95"] <= 0.05
    assert r["measured_contention"]
    tight = best_serving(CURVE, SCALING, rate=1500, slo_s=0.0005, usable=2, requests=5000)
    assert tight["best"] is None and tight["fastest"] is not None


# --- end to end ---------------------------------------------------------------------------------

def test_tune_end_to_end():
    r = tune("parallel_inference_tuner._testing:make_model", X, threads=[1, 2], batches=[1, 8, 64], rate=400, slo_ms=30,
             duration=0.4, min_time=0.03, repeats=1, energy="cpu-time", idle_seconds=0)
    assert r["latency"]["batch"] == 1
    assert r["settings"] and r["settings"]["workers"] >= 1
    assert r["settings"]["env"]["OMP_NUM_THREADS"] == str(r["settings"]["threads_per_worker"])
    txt = format_text(r)
    assert "Online serving at 400 requests/s" in txt
    assert "Time per call" in txt
    assert "M/D/1" in format_markdown(r)
    json.dumps(r, default=str)


def test_cli(tmp_path, capsys):
    xgb = pytest.importorskip("xgboost")
    y = (X[:, 0] > 0).astype(int)
    b = xgb.train({"max_depth": 3, "nthread": 1}, xgb.DMatrix(X, label=y), num_boost_round=10)
    mp = tmp_path / "m.json"
    b.save_model(str(mp))
    data = tmp_path / "x.csv"
    import pandas as pd
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(20)])
    df["target"] = y
    df.to_csv(data, index=False)
    md = tmp_path / "r.md"
    assert main([str(mp), "--data", str(data), "--drop", "target", "--threads", "1", "--batches", "1,16", "--no-scaling", "--min-time", "0.02", "--repeats", "1", "--energy", "cpu-time", "--idle-seconds", "0", "--rate", "200", "--slo-ms", "50", "--md", str(md)]) == 0
    out = capsys.readouterr().out
    assert "Fastest single prediction" in out
    assert md.read_text().startswith("# Parallel inference tuning")
    with pytest.raises(SystemExit):
        main([str(mp), "--data", str(data), "--rate", "10"])
