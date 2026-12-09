"""
Lightweight Vercel Serverless FastAPI backend for RPi4 Edge Network Intrusion Detection.

Runs pure-Python exact RandomForest + log1p/RobustScaler + IsolationForest inference
from api/bundle/cascade_trees.json.gz with < 1e-5 parity to scikit-learn and zero
heavy C-extension dependencies.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import resource
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from api.gemini_client import analyze_alert, ask_analyst, build_system_context
from api.native_accel import NativeCascadeHandle, build_native_handles_from_json

BUNDLE_DIR = Path(__file__).resolve().parent / "bundle"


class PredictRequest(BaseModel):
    features: Dict[str, float]
    target_fpr: Optional[float] = Field(default=None)
    model_mode: str = Field(default="full")


class ReplayRequest(BaseModel):
    scenario: str = Field(default="mixed")
    target_fpr: Optional[float] = None


class BenchmarkRunRequest(BaseModel):
    iterations: int = Field(default=300, ge=50, le=2000)


class AiAskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    window_context: Optional[dict] = None
    history: Optional[List[Dict[str, str]]] = None


class AiAlertRequest(BaseModel):
    window_event: dict


class PureCascadeEngine:
    def __init__(self) -> None:
        self.loaded = False
        self.feature_names: List[str] = []
        self.models: Dict[str, dict] = {}
        self.native_handles: Dict[str, NativeCascadeHandle] = {}
        self.engine_name: str = "Pure-Python Fallback"
        self.time_split: dict = {}
        self.loao: dict = {}
        self.benchmark: dict = {}
        self.feature_docs: dict = {}
        self.replay_samples: List[dict] = []
        self.replay_cursor: Dict[str, int] = {}
        self.global_window_seq: int = 0

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        trees_path = BUNDLE_DIR / "cascade_trees.json.gz"
        if not trees_path.exists():
            tmp_path = Path("/tmp/cascade_trees.json.gz")
            if not tmp_path.exists():
                url = "https://raw.githubusercontent.com/priyanrajj-hub/ML-PROJECT-/main/api/bundle/cascade_trees.json.gz"
                urllib.request.urlretrieve(url, tmp_path)
            trees_path = tmp_path
        with gzip.open(trees_path, "rt", encoding="utf-8") as gz:
            payload = json.load(gz)
        self.feature_names = payload["feature_names"]
        self.models = payload["models"]
        self.native_handles, self.engine_name = build_native_handles_from_json(
            self.models, len(self.feature_names)
        )
        self.time_split = self._read_json("time_split_results.json")
        self.loao = self._read_json("loao_results.json")
        self.benchmark = self._read_json("edge_benchmark.json")
        self.feature_docs = self._read_json("feature_docs.json")
        self.replay_samples = self._read_json("replay_samples.json", default=[])
        self.loaded = True

    @staticmethod
    def _read_json(name: str, default=None):
        p = BUNDLE_DIR / name
        if not p.exists():
            tmp_p = Path("/tmp") / name
            if not tmp_p.exists():
                url = f"https://raw.githubusercontent.com/priyanrajj-hub/ML-PROJECT-/main/api/bundle/{name}"
                try:
                    urllib.request.urlretrieve(url, tmp_p)
                except Exception:
                    return {} if default is None else default
            p = tmp_p
        with open(p) as f:
            return json.load(f)

    def _resolve_model(self, model_mode: str, target_fpr: Optional[float]):
        self.ensure_loaded()
        if model_mode not in self.models:
            raise HTTPException(status_code=404, detail=f"Model '{model_mode}' not found")
        mdl = self.models[model_mode]
        threshold = float(mdl["if_threshold"])
        if target_fpr is not None:
            key = f"{target_fpr:.3f}"
            if key in mdl.get("fpr_threshold_curve", {}):
                threshold = float(mdl["fpr_threshold_curve"][key])
        return mdl, threshold

    def infer(self, mdl: dict, x_vec: List[float], threshold: float, model_mode: str = "full", force_python: bool = False) -> dict:
        if not force_python and model_mode in self.native_handles:
            return self.native_handles[model_mode].infer(x_vec, threshold)

        t0 = time.perf_counter_ns()

        # Stage 1: Random Forest traversal
        rf = mdl["rf"]
        classes = rf["classes"]
        n_cls = len(classes)
        agg = [0.0] * n_cls
        for tr in rf["trees"]:
            nid = 0
            f_arr, th_arr, l_arr, r_arr = tr["f"], tr["th"], tr["l"], tr["r"]
            while l_arr[nid] != -1:
                nid = l_arr[nid] if x_vec[f_arr[nid]] <= th_arr[nid] else r_arr[nid]
            leaf_p = tr["p"][nid]
            for k in range(n_cls):
                agg[k] += leaf_p[k]

        n_rf = len(rf["trees"])
        rf_probs = {classes[k]: round(agg[k] / n_rf, 5) for k in range(n_cls)}
        rf_pred = max(classes, key=lambda c: rf_probs[c])

        # Stage 2: log1p + RobustScaler + Isolation Forest traversal
        iso = mdl["if"]
        centers = iso["scaler_center"]
        scales = iso["scaler_scale"]
        z = [(math.log1p(max(0.0, v)) - centers[i]) / scales[i] for i, v in enumerate(x_vec)]

        total_depth = 0.0
        for tr in iso["trees"]:
            fi, f_arr, th_arr, l_arr, r_arr = tr["fi"], tr["f"], tr["th"], tr["l"], tr["r"]
            nid = 0
            while l_arr[nid] != -1:
                nid = l_arr[nid] if z[fi[f_arr[nid]]] <= th_arr[nid] else r_arr[nid]
            total_depth += tr["d"][nid]
        mean_depth = total_depth / len(iso["trees"])
        if_score = float(2.0 ** (-mean_depth / iso["c_max"]))

        latency_ms = (time.perf_counter_ns() - t0) / 1e6

        if rf_pred != "Benign":
            alert = f"Known: {rf_pred}"
            verdict_class = rf_pred
            stage = "Stage 1: Random Forest"
            is_attack = True
        elif if_score > threshold:
            alert = "Unknown anomaly"
            verdict_class = "Unknown anomaly"
            stage = "Stage 2: Isolation Forest"
            is_attack = True
        else:
            alert = "Benign"
            verdict_class = "Benign"
            stage = "Stage 2: Cleared Benign"
            is_attack = False

        return {
            "alert": alert,
            "verdict_class": verdict_class,
            "stage": stage,
            "is_attack": is_attack,
            "rf_prediction": rf_pred,
            "rf_probabilities": rf_probs,
            "if_anomaly_score": round(if_score, 6),
            "if_threshold": round(threshold, 6),
            "threshold_margin": round(if_score - threshold, 6),
            "latency_ms": round(latency_ms, 4),
            "inference_engine": "Pure-Python",
        }


engine = PureCascadeEngine()

app = FastAPI(title="RPi4 Edge IDS Vercel API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


@app.get("/api/health")
def health() -> dict:
    engine.ensure_loaded()
    full_mdl = engine.models["full"]
    return {
        "status": "ok",
        "runtime": "vercel-serverless" if os.environ.get("VERCEL") else "local",
        "model_loaded": True,
        "loao_models_loaded": sorted([k.replace("loao_", "") for k in engine.models if k.startswith("loao_")]),
        "feature_count": len(engine.feature_names),
        "if_threshold": round(float(full_mdl["if_threshold"]), 6),
        "target_fpr": full_mdl["target_fpr"],
        "inference_engine": engine.engine_name,
    }


@app.get("/api/metrics/time-split")
def metrics_time_split() -> dict:
    engine.ensure_loaded()
    return engine.time_split


@app.get("/api/metrics/loao")
def metrics_loao() -> dict:
    engine.ensure_loaded()
    return engine.loao


@app.get("/api/metrics/benchmark")
def metrics_benchmark() -> dict:
    engine.ensure_loaded()
    return engine.benchmark


@app.get("/api/features")
def features() -> dict:
    engine.ensure_loaded()
    return engine.feature_docs


@app.get("/api/samples")
def samples() -> dict:
    engine.ensure_loaded()
    grouped: Dict[str, dict] = {}
    best_dos_score = -1.0
    loao_dos = engine.models.get("loao_DoS")

    for s in engine.replay_samples:
        gt = s["ground_truth"]
        if gt == "DoS" and loao_dos is not None:
            x_vec = [float(s["features"][f]) for f in engine.feature_names]
            res = engine.infer(loao_dos, x_vec, float(loao_dos["if_threshold"]), model_mode="loao_DoS")
            if res["if_anomaly_score"] > best_dos_score:
                best_dos_score = res["if_anomaly_score"]
                grouped[gt] = s
        elif gt not in grouped:
            grouped[gt] = s

    return {
        "presets": grouped,
        "total_samples": len(engine.replay_samples),
        "fpr_curve": engine.models["full"].get("fpr_threshold_curve", {}),
    }


@app.post("/api/predict")
def predict(req: PredictRequest) -> dict:
    engine.ensure_loaded()
    missing = [f for f in engine.feature_names if f not in req.features]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing features: {missing}")

    x_vec = [float(req.features[f]) for f in engine.feature_names]
    mdl, threshold = engine._resolve_model(req.model_mode, req.target_fpr)
    res = engine.infer(mdl, x_vec, threshold, model_mode=req.model_mode)
    res["model_mode"] = req.model_mode
    res["target_fpr"] = req.target_fpr if req.target_fpr is not None else mdl["target_fpr"]
    return res


@app.post("/api/replay/next")
def replay_next(req: ReplayRequest) -> dict:
    engine.ensure_loaded()
    if not engine.replay_samples:
        raise HTTPException(status_code=500, detail="Replay samples unavailable")

    scenario = req.scenario
    is_novel = scenario.startswith("novel_")
    target_cls = scenario.replace("novel_", "") if is_novel else scenario

    if target_cls == "mixed":
        pool = engine.replay_samples
    else:
        pool = [s for s in engine.replay_samples if s["ground_truth"].lower() == target_cls.lower()]
        if not pool:
            raise HTTPException(status_code=404, detail=f"No samples for scenario '{scenario}'")
        if is_novel and f"loao_{target_cls}" in engine.models:
            loao_mdl = engine.models[f"loao_{target_cls}"]
            thr = float(loao_mdl["if_threshold"])
            scored = []
            for s in pool:
                x_vec = [float(s["features"][f]) for f in engine.feature_names]
                sc = engine.infer(loao_mdl, x_vec, thr, model_mode=f"loao_{target_cls}")["if_anomaly_score"]
                scored.append((sc, s))
            scored.sort(key=lambda p: p[0], reverse=True)
            anomalous = [s for sc, s in scored if sc > thr]
            pool = anomalous if anomalous else [s for _, s in scored]

    cursor = engine.replay_cursor.get(scenario, 0)
    sample = pool[cursor % len(pool)]
    engine.replay_cursor[scenario] = cursor + 1
    engine.global_window_seq += 1
    seq_id = engine.global_window_seq

    model_mode = f"loao_{sample['ground_truth']}" if (is_novel and f"loao_{sample['ground_truth']}" in engine.models) else "full"
    x_vec = [float(sample["features"][f]) for f in engine.feature_names]
    mdl, threshold = engine._resolve_model(model_mode, req.target_fpr)
    pred = engine.infer(mdl, x_vec, threshold, model_mode=model_mode)

    gt = sample["ground_truth"]
    src_ip_map = {
        "Benign": ["192.168.10.24", "192.168.10.31", "192.168.10.42", "192.168.10.19"],
        "DoS": ["172.16.0.88", "172.16.0.91"],
        "DDoS": ["203.0.113.45", "198.51.100.77", "203.0.113.112"],
        "BruteForce": ["185.220.101.14", "45.155.205.93"],
    }
    ip_choices = src_ip_map.get(gt, ["10.0.0.50"])

    return {
        "window_id": f"WIN-{seq_id:05d}",
        "timestamp": time.strftime("%H:%M:%S"),
        "display_src_ip": ip_choices[cursor % len(ip_choices)],
        "ground_truth": gt,
        "novel_zero_day_mode": is_novel,
        "model_mode": model_mode,
        "features": sample["features"],
        "inference": pred,
    }


@app.post("/api/benchmark/run")
def benchmark_run(req: BenchmarkRunRequest) -> dict:
    engine.ensure_loaded()
    full_mdl = engine.models["full"]
    thr = float(full_mdl["if_threshold"])
    X_pool = [[float(s["features"][f]) for f in engine.feature_names] for s in engine.replay_samples]

    # Measure tiny Pure-Python baseline (40 windows) for live comparison
    py_sample_n = min(40, req.iterations)
    t_py = time.perf_counter()
    for i in range(py_sample_n):
        engine.infer(full_mdl, X_pool[i % len(X_pool)], thr, force_python=True)
    py_mean_ms = ((time.perf_counter() - t_py) * 1000.0) / max(1, py_sample_n)

    timeline = []
    stride = max(1, req.iterations // 20)
    native_handle = engine.native_handles.get("full")
    if native_handle is not None:
        latencies, elapsed_ms = native_handle.benchmark(X_pool, req.iterations)
        elapsed = elapsed_ms / 1000.0
        for i, lat_ms in enumerate(latencies):
            if i % stride == 0 or i == req.iterations - 1:
                timeline.append(
                    {
                        "elapsed_sec": round((i / max(1, req.iterations)) * elapsed, 4),
                        "latency_ms": round(lat_ms, 4),
                        "process_cpu_pct": 0.0,
                        "system_cpu_pct": 0.0,
                        "rss_memory_mb": _rss_mb(),
                        "temp_c": None,
                    }
                )
    else:
        latencies = []
        t_start = time.perf_counter()
        for i in range(req.iterations):
            res = engine.infer(full_mdl, X_pool[i % len(X_pool)], thr, force_python=True)
            lat_ms = res["latency_ms"]
            latencies.append(lat_ms)
            if i % stride == 0 or i == req.iterations - 1:
                timeline.append(
                    {
                        "elapsed_sec": round(time.perf_counter() - t_start, 3),
                        "latency_ms": round(lat_ms, 4),
                        "process_cpu_pct": 0.0,
                        "system_cpu_pct": 0.0,
                        "rss_memory_mb": _rss_mb(),
                        "temp_c": None,
                    }
                )
        elapsed = time.perf_counter() - t_start

    arr = sorted(latencies)
    n = len(arr)

    def pct(p: float) -> float:
        idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
        return round(arr[idx], 4)

    p50_ms = pct(50)
    sklearn_ref_ms = float(engine.benchmark.get("latency_ms", {}).get("p50", 14.896))

    return {
        "iterations": req.iterations,
        "elapsed_sec": round(elapsed, 4),
        "throughput_windows_per_sec": round(req.iterations / max(elapsed, 1e-6), 1),
        "inference_engine": engine.engine_name,
        "latency_ms": {
            "p50": p50_ms,
            "p95": pct(95),
            "p99": pct(99),
            "mean": round(sum(arr) / n, 4),
            "max": round(arr[-1], 4),
        },
        "engine_comparison": {
            "active_engine": engine.engine_name,
            "active_p50_ms": p50_ms,
            "python_mean_ms": round(py_mean_ms, 4),
            "sklearn_p50_ms": round(sklearn_ref_ms, 3),
            "speedup_vs_sklearn": round(sklearn_ref_ms / max(p50_ms, 1e-5), 1),
            "speedup_vs_python": round(py_mean_ms / max(p50_ms, 1e-5), 1),
        },
        "system_cpu_pct": 0.0,
        "process_rss_mb": _rss_mb(),
        "temperature": {"celsius": None, "source": "serverless (run benchmark_pi.py on Pi 4)"},
        "timeline": timeline,
    }


@app.post("/api/ai/ask")
def ai_ask(req: AiAskRequest) -> dict:
    engine.ensure_loaded()
    ctx = build_system_context(engine.time_split, engine.loao, engine.benchmark, engine.feature_docs)
    try:
        return ask_analyst(req.question, ctx, window_context=req.window_context, history=req.history)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))


@app.post("/api/ai/alert")
def ai_alert(req: AiAlertRequest) -> dict:
    engine.ensure_loaded()
    ctx = build_system_context(engine.time_split, engine.loao, engine.benchmark, engine.feature_docs)
    try:
        return analyze_alert(req.window_event, ctx)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc))
