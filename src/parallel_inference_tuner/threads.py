"""Load a model with a fixed number of threads and return a predict function.

Thread counts are set three ways, because libraries listen to different knobs:

* the library's own setting (XGBoost ``nthread``, LightGBM ``num_threads``, CatBoost ``thread_count``,
  scikit-learn ``n_jobs``, ONNX Runtime ``intra_op_num_threads``, PyTorch ``set_num_threads``),
* ``threadpoolctl`` limits for OpenMP and BLAS pools inside the process, when installed,
* ``OMP_NUM_THREADS`` and the BLAS variables for worker processes, set before the model is imported.

ONNX Runtime sessions are created with thread spinning off (``session.intra_op.allow_spinning = 0``):
spinning makes idle threads busy-wait, which the ONNX Runtime documentation notes costs CPU and power.
"""

from __future__ import annotations

import contextlib
import importlib
import os
from typing import Any, Callable, Union

THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")

ModelSpec = Union[str, Any]


def thread_env(n: int) -> dict:
    return {k: str(int(n)) for k in THREAD_ENV}


@contextlib.contextmanager
def limit_threads(n: int):
    """Limit OpenMP and BLAS pools in this process (no-op without threadpoolctl)."""
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:  # optional
        yield
        return
    with threadpool_limits(limits=int(n)):
        yield


def load(spec: ModelSpec, kind: str = "auto") -> Any:
    """A model object from: an object, a file path (XGBoost .json/.ubj, LightGBM .txt, CatBoost .cbm,
    .joblib, .pkl, .onnx) or a factory "package.module:function"."""
    if not isinstance(spec, str):
        return spec
    if ":" in spec and not os.path.exists(spec) and not spec.lower().endswith(".onnx"):
        mod, fn = spec.split(":", 1)
        return getattr(importlib.import_module(mod), fn)()
    if spec.lower().endswith(".onnx") or kind == "onnx":
        return {"onnx_path": spec}
    from greeninfer.models import load_model
    return load_model(spec, kind)


def predictor(model: Any, threads: int) -> Callable:
    """predict(X) for this model using `threads` threads."""
    n = int(threads)
    if isinstance(model, dict) and "onnx_path" in model:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = n
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess = ort.InferenceSession(model["onnx_path"], so, providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        import numpy as np
        return lambda X: sess.run(None, {name: np.asarray(X, dtype=np.float32)})[0]
    mod = type(model).__module__
    if mod.startswith("torch"):
        import torch
        torch.set_num_threads(n)
        def run(X):  # noqa: E306
            with torch.inference_mode():
                return model(torch.as_tensor(X, dtype=torch.float32))
        return run
    from greeninfer.models import predict_fn, set_threads
    set_threads(model, n)
    fn, _ = predict_fn(model, n_threads=n)
    return fn


def library_of(model: Any) -> str:
    if isinstance(model, dict) and "onnx_path" in model:
        return "onnxruntime"
    return type(model).__module__.split(".")[0] or "unknown"
