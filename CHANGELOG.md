# Changelog

## 0.1.0 (unreleased)

- First release: reads usable CPUs (affinity, cgroup v1/v2 quota, physical cores, SMT, NUMA), measures time, CPU time and energy per call by thread count and batch size, measures several worker processes together for contention, simulates online serving with Poisson arrivals and micro-batching (checked against M/D/1), and recommends single-request, bulk and online settings with environment variables. XGBoost, LightGBM, CatBoost, scikit-learn, joblib/pickle, ONNX Runtime (spinning off) and PyTorch. Energy via greeninfer (RAPL or Green Algorithms model). Text, Markdown and JSON output. Tested on Python 3.9 and 3.13.
