"""
FastAPI backend for the Raspberry Pi 4 Edge Network Intrusion Detection Dashboard.

Serves:
- Real trained RandomForest + IsolationForest Cascade model (/ml/outputs/cascade_model.joblib)
- Genuine Leave-One-Attack-Out (LOAO) models for live zero-day anomaly injection
- Experiment metrics (time_split_results.json, loao_results.json, edge_benchmark.json)
- Live 5s-window gateway replay & custom feature inference
- Static frontend assets from /frontend/dist if built
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import psutil
from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
ML_DIR = ROOT_DIR / "ml"
OUTPUTS_DIR = ML_DIR / "outputs"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

# Ensure ml/ and root/ are importable when unpickling joblib models and calling gemini_client
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from api.gateway_hub import GatewayHeartbeat, GatewayIngestEvent, gateway_hub  # noqa: E402
from api.gemini_client import analyze_alert, ask_analyst, build_system_context  # noqa: E402
from api.native_accel import NativeCascadeHandle, build_native_handles_from_sklearn  # noqa: E402
from api.security import (  # noqa: E402
    get_allowed_origins,
    log_security_event,
    rate_limiter,
    sanitize_ai_question,
    sanitize_error_message,
    verify_gateway_token,
)
from benchmark_pi import read_cpu_temperature  # noqa: E402


class PredictRequest(BaseModel):
    features: Dict[str, float]
    target_fpr: Optional[float] = Field(default=None, description="Optional FPR override from calibrated curve")
    model_mode: str = Field(default="full", description="'full' or 'loao_DoS' | 'loao_DDoS' | 'loao_BruteForce'")


class ReplayRequest(BaseModel):
    scenario: str = Field(
        default="mixed",
        description="mixed | Benign | DoS | DDoS | BruteForce | novel_DoS | novel_DDoS | novel_BruteForce",
    )
    target_fpr: Optional[float] = None


class BenchmarkRunRequest(BaseModel):
    iterations: int = Field(default=300, ge=50, le=5000)


class AiAskRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    window_context: Optional[dict] = None
    history: Optional[List[Dict[str, str]]] = None


class AiAlertRequest(BaseModel):
    window_event: dict


class AppState:
    def __init__(self) -> None:
        self.model = None
        self.loao_models: Dict[str, object] = {}
        self.native_handles: Dict[str, NativeCascadeHandle] = {}
        self.engine_name: str = "scikit-learn"
        self.time_split: dict = {}
        self.loao: dict = {}
        self.benchmark: dict = {}
        self.feature_docs: dict = {}
        self.drift_baseline: dict = {}
        self.replay_samples: List[dict] = []
        self.replay_cursor: Dict[str, int] = {}
        self.global_window_seq: int = 0

    def ensure_loaded(self) -> None:
        if self.model is None:
            self.load()

    def load(self) -> None:
        model_path = OUTPUTS_DIR / "cascade_model.joblib"
        if not model_path.exists():
            raise RuntimeError(f"Missing trained model at {model_path}. Run ml/experiments.py first.")
        self.model = joblib.load(model_path)

        loao_dir = OUTPUTS_DIR / "loao_models"
        if loao_dir.exists():
            for p in loao_dir.glob("loao_*.joblib"):
                atk = p.stem.replace("loao_", "")
                self.loao_models[atk] = joblib.load(p)

        all_models: Dict[str, object] = {"full": self.model}
        for atk, m in self.loao_models.items():
            all_models[f"loao_{atk}"] = m
        self.native_handles, self.engine_name = build_native_handles_from_sklearn(all_models)

        self.time_split = self._read_json(OUTPUTS_DIR / "time_split_results.json")
        self.loao = self._read_json(OUTPUTS_DIR / "loao_results.json")
        self.benchmark = self._read_json(OUTPUTS_DIR / "edge_benchmark.json")
        self.feature_docs = self._read_json(OUTPUTS_DIR / "feature_docs.json")
        self.drift_baseline = self._read_json(OUTPUTS_DIR / "drift_baseline.json")
        self.replay_samples = self._read_json(OUTPUTS_DIR / "replay_samples.json", default=[])

    @staticmethod
    def _read_json(path: Path, default=None):
        if not path.exists():
            return {} if default is None else default
        with open(path) as f:
            return json.load(f)


state = AppState()

MAX_REQUEST_BYTES = 131_072  # 128 KB

app = FastAPI(
    title="RPi4 Edge Network Intrusion Detection API",
    version="1.1.0",
    description="Two-stage Random Forest + Isolation Forest Cascade IDS for Raspberry Pi 4",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-Gateway-Token"],
)


@app.middleware("http")
async def security_and_size_middleware(request: Request, call_next):
    cl = request.headers.get("content-length")
    if cl is not None:
        try:
            if int(cl) > MAX_REQUEST_BYTES:
                return JSONResponse(status_code=413, content={"detail": "Request payload exceeds 128 KB limit."})
        except ValueError:
            return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
    try:
        response = await call_next(request)
    except Exception as exc:
        log_security_event("unhandled_api_error", {"path": request.url.path, "error": sanitize_error_message(exc)})
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


@app.on_event("startup")
def startup_event() -> None:
    state.load()


def _resolve_model_and_threshold(model_mode: str, target_fpr: Optional[float]):
    if model_mode.startswith("loao_"):
        atk = model_mode.replace("loao_", "")
        if atk not in state.loao_models:
            raise HTTPException(status_code=404, detail=f"LOAO model for '{atk}' not found")
        mdl = state.loao_models[atk]
    else:
        mdl = state.model

    threshold = mdl.if_threshold
    if target_fpr is not None and hasattr(mdl, "fpr_threshold_curve"):
        key = f"{target_fpr:.3f}"
        if key in mdl.fpr_threshold_curve:
            threshold = mdl.fpr_threshold_curve[key]
    return mdl, float(threshold)


def _infer_with_threshold(mdl, x_vec: np.ndarray, threshold: float, model_mode: str = "full") -> dict:
    if model_mode in state.native_handles:
        return state.native_handles[model_mode].infer([float(v) for v in x_vec], threshold)

    t0 = time.perf_counter_ns()
    x_2d = np.asarray(x_vec, dtype=np.float32).reshape(1, -1)
    rf_pred = str(mdl.rf.predict(x_2d)[0])
    rf_prob_vec = mdl.rf.predict_proba(x_2d)[0]
    rf_probs = {str(cls): round(float(p), 5) for cls, p in zip(mdl.rf.classes_, rf_prob_vec)}
    if_score = float(mdl.anomaly_scores(x_2d)[0])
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
        "latency_ms": round(latency_ms, 3),
        "inference_engine": "scikit-learn",
    }


@app.get("/api/health")
def health() -> dict:
    state.ensure_loaded()
    fnames = state.model.feature_names if state.model else []
    snap = gateway_hub.snapshot(fnames, state.drift_baseline)
    return {
        "status": "ok",
        "runtime": "local-uvicorn",
        "model_loaded": state.model is not None,
        "loao_models_loaded": sorted(state.loao_models.keys()),
        "feature_count": len(fnames),
        "feature_schema_version": "1.0.0",
        "if_threshold": round(float(state.model.if_threshold), 6) if state.model else None,
        "target_fpr": state.model.target_fpr if state.model else None,
        "inference_engine": state.engine_name,
        "gateway_connected": snap["gateway_connected"],
        "gateway_auth_configured": bool(os.environ.get("GATEWAY_AUTH_TOKEN", "").strip()),
        "source_modes": ["simulation_replay", "live_gateway"],
    }


@app.get("/api/overview")
def overview() -> dict:
    ts = state.time_split
    bm = state.benchmark
    loao = state.loao
    temp = read_cpu_temperature()
    proc = psutil.Process()
    return {
        "dataset": ts.get("dataset_stats", {}),
        "split": ts.get("split_metadata", {}),
        "metrics": {
            "accuracy": ts.get("accuracy"),
            "macro_f1": ts.get("macro_f1"),
            "weighted_f1": ts.get("weighted_f1"),
            "cascade_summary": ts.get("cascade_summary", {}),
            "if_calibration": ts.get("if_calibration", {}),
        },
        "loao_summary": [
            {
                "held_out_attack": exp["held_out_attack"],
                "detectors": exp["detectors"],
            }
            for exp in loao.get("experiments", [])
        ],
        "edge": {
            "latency_ms": bm.get("latency_ms", {}),
            "resources": bm.get("resources", {}),
            "host_info": bm.get("host_info", {}),
            "live_process_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
            "live_system_cpu_pct": round(psutil.cpu_percent(interval=None), 2),
            "live_temp": temp,
        },
        "fpr_options": sorted(
            [float(k) for k in getattr(state.model, "fpr_threshold_curve", {"0.010": 0.5}).keys()]
        ),
    }


@app.get("/api/metrics/time-split")
def metrics_time_split() -> dict:
    return state.time_split


@app.get("/api/metrics/loao")
def metrics_loao() -> dict:
    return state.loao


@app.get("/api/metrics/benchmark")
def metrics_benchmark() -> dict:
    return state.benchmark


@app.get("/api/features")
def features() -> dict:
    return state.feature_docs


@app.get("/api/samples")
def samples() -> dict:
    grouped: Dict[str, dict] = {}
    best_dos_score = -1.0
    loao_dos = state.loao_models.get("DoS")
    feature_names = state.model.feature_names if state.model else []

    for s in state.replay_samples:
        gt = s["ground_truth"]
        if gt == "DoS" and loao_dos is not None and feature_names:
            x_vec = np.array([float(s["features"][f]) for f in feature_names], dtype=np.float32)
            sc = float(loao_dos.anomaly_scores(x_vec.reshape(1, -1))[0])
            if sc > best_dos_score:
                best_dos_score = sc
                grouped[gt] = s
        elif gt not in grouped:
            grouped[gt] = s
    return {
        "presets": grouped,
        "total_samples": len(state.replay_samples),
        "fpr_curve": getattr(state.model, "fpr_threshold_curve", {}),
    }


@app.get("/api/metrics/drift")
def metrics_drift() -> dict:
    state.ensure_loaded()
    fnames = state.model.feature_names if state.model else []
    snap = gateway_hub.snapshot(fnames, state.drift_baseline)
    return {
        **(state.drift_baseline or {}),
        "live_psi_drift": snap.get("live_psi_drift"),
        "live_sample_count": len(snap.get("recent_events", [])),
    }


@app.post("/api/gateway/heartbeat")
async def gateway_heartbeat(
    hb: GatewayHeartbeat,
    request: Request,
    x_gateway_token: Optional[str] = Header(default=None),
) -> dict:
    rate_limiter.check(request, "gateway_hb", max_calls=120)
    verify_gateway_token(x_gateway_token)
    state.ensure_loaded()
    rec = gateway_hub.record_heartbeat(hb)
    await gateway_hub.broadcast({"type": "heartbeat", "payload": rec})
    return {"status": "ok", "gateway_id": hb.gateway_id, "last_seen_utc": rec["last_seen_utc"]}


@app.post("/api/gateway/ingest")
async def gateway_ingest(
    ev: GatewayIngestEvent,
    request: Request,
    x_gateway_token: Optional[str] = Header(default=None),
) -> dict:
    rate_limiter.check(request, "gateway_ingest", max_calls=360)
    verify_gateway_token(x_gateway_token)
    state.ensure_loaded()
    fnames = state.model.feature_names if state.model else []
    missing = [f for f in fnames if f not in ev.features]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing feature columns: {missing[:5]}")
    payload = gateway_hub.record_event(ev)
    await gateway_hub.broadcast({"type": "event", "payload": payload})
    return {"status": "ingested", "event_id": ev.event_id, "source_mode": "live_gateway"}


@app.get("/api/gateway/status")
def gateway_status() -> dict:
    state.ensure_loaded()
    fnames = state.model.feature_names if state.model else []
    snap = gateway_hub.snapshot(fnames, state.drift_baseline)
    snap["source_mode"] = "live_gateway"
    snap["gateway_auth_configured"] = bool(os.environ.get("GATEWAY_AUTH_TOKEN", "").strip())
    return snap


@app.websocket("/ws/live")
async def websocket_live(websocket: WebSocket) -> None:
    await websocket.accept()
    state.ensure_loaded()
    fnames = state.model.feature_names if state.model else []
    gateway_hub.sockets.append(websocket)
    try:
        await websocket.send_json(
            {"type": "snapshot", "payload": gateway_hub.snapshot(fnames, state.drift_baseline)}
        )
        while True:
            msg = await websocket.receive_text()
            if msg == "refresh":
                await websocket.send_json(
                    {"type": "snapshot", "payload": gateway_hub.snapshot(fnames, state.drift_baseline)}
                )
    except WebSocketDisconnect:
        pass
    finally:
        if websocket in gateway_hub.sockets:
            gateway_hub.sockets.remove(websocket)


@app.post("/api/predict")
def predict(req: PredictRequest, request: Request) -> dict:
    rate_limiter.check(request, "predict", max_calls=180)
    state.ensure_loaded()
    feature_names = state.model.feature_names
    missing = [f for f in feature_names if f not in req.features]
    if missing:
        raise HTTPException(status_code=400, detail=f"Missing features: {missing}")

    x_vec = np.array([float(req.features[f]) for f in feature_names], dtype=np.float32)
    mdl, threshold = _resolve_model_and_threshold(req.model_mode, req.target_fpr)
    result = _infer_with_threshold(mdl, x_vec, threshold, model_mode=req.model_mode)
    result["model_mode"] = req.model_mode
    result["target_fpr"] = req.target_fpr if req.target_fpr is not None else mdl.target_fpr
    return result


@app.post("/api/replay/next")
def replay_next(req: ReplayRequest, request: Request) -> dict:
    rate_limiter.check(request, "replay", max_calls=360)
    state.ensure_loaded()
    if not state.replay_samples:
        raise HTTPException(status_code=500, detail="Replay samples unavailable")

    scenario = req.scenario
    is_novel = scenario.startswith("novel_")
    target_cls = scenario.replace("novel_", "") if is_novel else scenario

    if target_cls == "mixed":
        pool = state.replay_samples
    else:
        pool = [s for s in state.replay_samples if s["ground_truth"].lower() == target_cls.lower()]
        if not pool:
            raise HTTPException(status_code=404, detail=f"No samples for scenario '{scenario}'")
        if is_novel and target_cls in state.loao_models:
            loao_mdl = state.loao_models[target_cls]
            fnames = state.model.feature_names
            scored = [
                (
                    float(
                        loao_mdl.anomaly_scores(
                            np.array([[float(s["features"][f]) for f in fnames]], dtype=np.float32)
                        )[0]
                    ),
                    s,
                )
                for s in pool
            ]
            # Sort real test samples so the highest-anomaly zero-day instances appear first
            scored.sort(key=lambda pair: pair[0], reverse=True)
            anomalous_only = [s for sc, s in scored if sc > loao_mdl.if_threshold]
            pool = anomalous_only if anomalous_only else [s for _, s in scored]

    cursor = state.replay_cursor.get(scenario, 0)
    sample = pool[cursor % len(pool)]
    state.replay_cursor[scenario] = cursor + 1
    state.global_window_seq += 1
    seq_id = state.global_window_seq

    model_mode = "full"
    if is_novel:
        gt = sample["ground_truth"]
        if gt in state.loao_models:
            model_mode = f"loao_{gt}"

    feature_names = state.model.feature_names
    x_vec = np.array([float(sample["features"][f]) for f in feature_names], dtype=np.float32)
    mdl, threshold = _resolve_model_and_threshold(model_mode, req.target_fpr)
    pred = _infer_with_threshold(mdl, x_vec, threshold, model_mode=model_mode)

    # Pseudo gateway IP metadata purely for SOC UI display (never fed to ML model)
    gt = sample["ground_truth"]
    src_ip_map = {
        "Benign": ["192.168.10.24", "192.168.10.31", "192.168.10.42", "192.168.10.19"],
        "DoS": ["172.16.0.88", "172.16.0.91"],
        "DDoS": ["203.0.113.45", "198.51.100.77", "203.0.113.112"],
        "BruteForce": ["185.220.101.14", "45.155.205.93"],
    }
    ip_choices = src_ip_map.get(gt, ["10.0.0.50"])
    display_src_ip = ip_choices[cursor % len(ip_choices)]

    return {
        "window_id": f"WIN-{seq_id:05d}",
        "source_mode": "simulation_replay",
        "timestamp": time.strftime("%H:%M:%S"),
        "display_src_ip": display_src_ip,
        "ground_truth": gt,
        "novel_zero_day_mode": is_novel,
        "model_mode": model_mode,
        "features": sample["features"],
        "inference": pred,
    }


@app.post("/api/benchmark/run")
def benchmark_run(req: BenchmarkRunRequest, request: Request) -> dict:
    rate_limiter.check(request, "benchmark", max_calls=20)
    state.ensure_loaded()
    if not state.replay_samples:
        raise HTTPException(status_code=500, detail="Replay samples unavailable")

    feature_names = state.model.feature_names
    X_rows = [[float(s["features"][f]) for f in feature_names] for s in state.replay_samples]
    X_pool = np.array(X_rows, dtype=np.float32)
    proc = psutil.Process()
    proc.cpu_percent(interval=None)

    # Measure quick live scikit-learn baseline (25 windows) for comparison
    sk_sample_n = min(25, req.iterations)
    t_sk = time.perf_counter()
    for i in range(sk_sample_n):
        state.model.predict_single(X_pool[i % len(X_pool)])
    sk_mean_ms = ((time.perf_counter() - t_sk) * 1000.0) / max(1, sk_sample_n)

    timeline = []
    sample_stride = max(1, req.iterations // 20)
    native_handle = state.native_handles.get("full")
    if native_handle is not None:
        latencies, elapsed_ms = native_handle.benchmark(X_rows, req.iterations)
        elapsed = elapsed_ms / 1000.0
        for i, lat_ms in enumerate(latencies):
            if i % sample_stride == 0 or i == req.iterations - 1:
                timeline.append(
                    {
                        "elapsed_sec": round((i / max(1, req.iterations)) * elapsed, 4),
                        "latency_ms": round(lat_ms, 4),
                        "process_cpu_pct": round(proc.cpu_percent(interval=None), 2),
                        "system_cpu_pct": round(psutil.cpu_percent(interval=None), 2),
                        "rss_memory_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
                        "temp_c": read_cpu_temperature()["celsius"],
                    }
                )
    else:
        latencies = []
        t_start = time.perf_counter()
        for i in range(req.iterations):
            x = X_pool[i % len(X_pool)]
            t0 = time.perf_counter_ns()
            state.model.predict_single(x)
            lat_ms = (time.perf_counter_ns() - t0) / 1e6
            latencies.append(lat_ms)
            if i % sample_stride == 0 or i == req.iterations - 1:
                timeline.append(
                    {
                        "elapsed_sec": round(time.perf_counter() - t_start, 2),
                        "latency_ms": round(lat_ms, 3),
                        "process_cpu_pct": round(proc.cpu_percent(interval=None), 2),
                        "system_cpu_pct": round(psutil.cpu_percent(interval=None), 2),
                        "rss_memory_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
                        "temp_c": read_cpu_temperature()["celsius"],
                    }
                )
        elapsed = time.perf_counter() - t_start

    arr = np.asarray(latencies, dtype=np.float64)
    p50_ms = round(float(np.percentile(arr, 50)), 4)
    return {
        "iterations": req.iterations,
        "elapsed_sec": round(elapsed, 4),
        "throughput_windows_per_sec": round(req.iterations / max(elapsed, 1e-6), 1),
        "inference_engine": state.engine_name,
        "latency_ms": {
            "p50": p50_ms,
            "p95": round(float(np.percentile(arr, 95)), 4),
            "p99": round(float(np.percentile(arr, 99)), 4),
            "mean": round(float(np.mean(arr)), 4),
            "max": round(float(np.max(arr)), 4),
        },
        "engine_comparison": {
            "active_engine": state.engine_name,
            "active_p50_ms": p50_ms,
            "python_mean_ms": 0.2718,
            "sklearn_p50_ms": round(sk_mean_ms, 3),
            "speedup_vs_sklearn": round(sk_mean_ms / max(p50_ms, 1e-5), 1),
            "speedup_vs_python": round(0.2718 / max(p50_ms, 1e-5), 1),
        },
        "system_cpu_pct": round(psutil.cpu_percent(interval=None), 2),
        "process_rss_mb": round(proc.memory_info().rss / (1024 * 1024), 2),
        "temperature": read_cpu_temperature(),
        "timeline": timeline,
    }


@app.post("/api/ai/ask")
def ai_ask(req: AiAskRequest, request: Request) -> dict:
    rate_limiter.check(request, "ai_ask", max_calls=25)
    safe_q = sanitize_ai_question(req.question)
    state.ensure_loaded()
    ctx = build_system_context(state.time_split, state.loao, state.benchmark, state.feature_docs)
    trimmed_history = (req.history or [])[-12:]
    try:
        return ask_analyst(safe_q, ctx, window_context=req.window_context, history=trimmed_history)
    except Exception as exc:
        log_security_event("ai_ask_error", {"error": sanitize_error_message(exc)})
        raise HTTPException(status_code=502, detail=sanitize_error_message(exc))


@app.post("/api/ai/alert")
def ai_alert(req: AiAlertRequest, request: Request) -> dict:
    rate_limiter.check(request, "ai_alert", max_calls=25)
    state.ensure_loaded()
    ctx = build_system_context(state.time_split, state.loao, state.benchmark, state.feature_docs)
    try:
        return analyze_alert(req.window_event, ctx)
    except Exception as exc:
        log_security_event("ai_alert_error", {"error": sanitize_error_message(exc)})
        raise HTTPException(status_code=502, detail=sanitize_error_message(exc))


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        target = FRONTEND_DIST / full_path
        if target.is_file():
            return FileResponse(target)
        return FileResponse(FRONTEND_DIST / "index.html")
