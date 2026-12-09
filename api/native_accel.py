"""
Zero-dependency ctypes bridge to the native C++17 (-O3) / Rust (--release LTO)
flat-array Two-Stage Cascade inference kernel.

Supports building native handles directly from:
1. Exported Vercel JSON model dictionaries (api/bundle/cascade_trees.json.gz)
2. Trained scikit-learn CascadeIDS objects (backend/main.py)

Automatically falls back cleanly if a platform-compatible .so is unavailable.
"""

from __future__ import annotations

import ctypes
import math
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
EULER_GAMMA = 0.5772156649015329


def _avg_path_length(n: float) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1.0) + EULER_GAMMA) - 2.0 * (n - 1.0) / n


def _load_native_lib():
    candidates = [
        ROOT_DIR / "engine" / "rust" / "target" / "release" / "librpi4_cascade_rs.so",
        ROOT_DIR / "engine" / "cpp" / "libcascade_fast.so",
        ROOT_DIR / "api" / "bundle" / "libcascade_fast.so",
        Path("/tmp/libcascade_fast.so"),
    ]
    if not any(p.exists() for p in candidates):
        tmp_so = Path("/tmp/libcascade_fast.so")
        try:
            url = "https://raw.githubusercontent.com/priyanrajj-hub/ML-PROJECT-/main/api/bundle/libcascade_fast.so"
            urllib.request.urlretrieve(url, tmp_so)
        except Exception:
            pass
    for path in candidates:
        if not path.exists():
            continue
        try:
            lib = ctypes.CDLL(str(path))
            lib.cascade_engine_name.restype = ctypes.c_char_p
            lib.cascade_create.restype = ctypes.c_void_p
            lib.cascade_create.argtypes = [
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_double,
            ]
            lib.cascade_free.argtypes = [ctypes.c_void_p]
            lib.cascade_infer.restype = ctypes.c_int
            lib.cascade_infer.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            lib.cascade_benchmark.restype = ctypes.c_int
            lib.cascade_benchmark.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            name = lib.cascade_engine_name().decode("utf-8", errors="replace")
            return lib, name, str(path)
        except OSError:
            continue
    return None, "Pure-Python Fallback", ""


class NativeCascadeHandle:
    """Flattened native handle for one full or LOAO two-stage cascade model."""

    def __init__(self, lib, engine_name: str, classes: List[str], n_features: int, c_params: tuple):
        self._lib = lib
        self.engine_name = engine_name
        self.classes = classes
        self.n_classes = len(classes)
        self.n_features = n_features
        self._handle = lib.cascade_create(*c_params)
        if not self._handle:
            raise RuntimeError("Failed to allocate native cascade handle")

        # Reusable output buffers for zero-alloc per-request inference
        self._x_buf = (ctypes.c_double * n_features)()
        self._p_buf = (ctypes.c_double * self.n_classes)()
        self._pred_idx = ctypes.c_int(0)
        self._if_score = ctypes.c_double(0.0)
        self._lat_ms = ctypes.c_double(0.0)

    def __del__(self) -> None:
        if getattr(self, "_handle", None) and getattr(self, "_lib", None):
            try:
                self._lib.cascade_free(self._handle)
            except Exception:
                pass
            self._handle = None

    def infer(self, x_vec: List[float], threshold: float) -> dict:
        x_buf = self._x_buf
        for i, v in enumerate(x_vec):
            x_buf[i] = float(v)

        rc = self._lib.cascade_infer(
            self._handle,
            x_buf,
            self._p_buf,
            ctypes.byref(self._pred_idx),
            ctypes.byref(self._if_score),
            ctypes.byref(self._lat_ms),
        )
        if rc != 0:
            raise RuntimeError(f"Native cascade_infer failed with code {rc}")

        probs = {self.classes[k]: round(float(self._p_buf[k]), 5) for k in range(self.n_classes)}
        rf_pred = self.classes[int(self._pred_idx.value)]
        if_score = float(self._if_score.value)
        lat_ms = float(self._lat_ms.value)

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
            "rf_probabilities": probs,
            "if_anomaly_score": round(if_score, 6),
            "if_threshold": round(threshold, 6),
            "threshold_margin": round(if_score - threshold, 6),
            "latency_ms": round(lat_ms, 4),
            "inference_engine": self.engine_name,
        }

    def benchmark(self, x_matrix: List[List[float]], iterations: int) -> Tuple[List[float], float]:
        n_samples = len(x_matrix)
        flat_x = (ctypes.c_double * (n_samples * self.n_features))()
        idx = 0
        for row in x_matrix:
            for v in row:
                flat_x[idx] = float(v)
                idx += 1

        out_lats = (ctypes.c_double * iterations)()
        total_ms = ctypes.c_double(0.0)
        rc = self._lib.cascade_benchmark(
            self._handle,
            n_samples,
            flat_x,
            iterations,
            out_lats,
            ctypes.byref(total_ms),
        )
        if rc != 0:
            raise RuntimeError(f"Native cascade_benchmark failed with code {rc}")
        return [float(out_lats[i]) for i in range(iterations)], float(total_ms.value)


def _flatten_json_model(mdl: dict, n_features: int) -> Tuple[List[str], tuple]:
    rf = mdl["rf"]
    classes = [str(c) for c in rf["classes"]]
    n_classes = len(classes)

    rf_roots: List[int] = []
    rf_feat: List[int] = []
    rf_thresh: List[float] = []
    rf_left: List[int] = []
    rf_right: List[int] = []
    rf_probs: List[float] = []

    offset = 0
    for tr in rf["trees"]:
        rf_roots.append(offset)
        f_arr, th_arr, l_arr, r_arr, p_arr = tr["f"], tr["th"], tr["l"], tr["r"], tr["p"]
        n_nodes = len(l_arr)
        for nid in range(n_nodes):
            l_val = int(l_arr[nid])
            r_val = int(r_arr[nid])
            rf_feat.append(int(f_arr[nid]))
            rf_thresh.append(float(th_arr[nid]))
            rf_left.append(-1 if l_val == -1 else offset + l_val)
            rf_right.append(-1 if r_val == -1 else offset + r_val)
            rf_probs.extend(float(v) for v in p_arr[nid])
        offset += n_nodes

    iso = mdl["if"]
    if_roots: List[int] = []
    if_feat: List[int] = []
    if_thresh: List[float] = []
    if_left: List[int] = []
    if_right: List[int] = []
    if_depth: List[float] = []

    offset = 0
    for tr in iso["trees"]:
        if_roots.append(offset)
        fi, f_arr, th_arr, l_arr, r_arr, d_arr = tr["fi"], tr["f"], tr["th"], tr["l"], tr["r"], tr["d"]
        n_nodes = len(l_arr)
        for nid in range(n_nodes):
            l_val = int(l_arr[nid])
            r_val = int(r_arr[nid])
            raw_f = int(f_arr[nid])
            if_feat.append(-1 if l_val == -1 or raw_f < 0 else int(fi[raw_f]))
            if_thresh.append(float(th_arr[nid]))
            if_left.append(-1 if l_val == -1 else offset + l_val)
            if_right.append(-1 if r_val == -1 else offset + r_val)
            if_depth.append(float(d_arr[nid]))
        offset += n_nodes

    return classes, _pack_c_params(
        n_features,
        n_classes,
        rf_roots,
        rf_feat,
        rf_thresh,
        rf_left,
        rf_right,
        rf_probs,
        if_roots,
        if_feat,
        if_thresh,
        if_left,
        if_right,
        if_depth,
        [float(v) for v in iso["scaler_center"]],
        [float(v) for v in iso["scaler_scale"]],
        float(iso["c_max"]),
    )


def _flatten_sklearn_model(cascade_obj) -> Tuple[List[str], int, tuple]:
    rf = cascade_obj.rf
    iso = cascade_obj.iso_forest
    scaler = getattr(cascade_obj, "if_scaler", getattr(cascade_obj, "scaler", None))
    classes = [str(c) for c in rf.classes_]
    n_classes = len(classes)
    n_features = len(cascade_obj.feature_names)

    rf_roots: List[int] = []
    rf_feat: List[int] = []
    rf_thresh: List[float] = []
    rf_left: List[int] = []
    rf_right: List[int] = []
    rf_probs: List[float] = []

    offset = 0
    for est in rf.estimators_:
        t = est.tree_
        rf_roots.append(offset)
        vals = t.value[:, 0, :]
        row_sums = vals.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        probs_mat = vals / row_sums
        n_nodes = t.node_count
        for nid in range(n_nodes):
            l_val = int(t.children_left[nid])
            r_val = int(t.children_right[nid])
            th_val = float(t.threshold[nid])
            rf_feat.append(int(t.feature[nid]))
            rf_thresh.append(th_val if th_val > -1e30 else -1.0)
            rf_left.append(-1 if l_val == -1 else offset + l_val)
            rf_right.append(-1 if r_val == -1 else offset + r_val)
            rf_probs.extend(float(v) for v in probs_mat[nid])
        offset += n_nodes

    if_roots: List[int] = []
    if_feat: List[int] = []
    if_thresh: List[float] = []
    if_left: List[int] = []
    if_right: List[int] = []
    if_depth: List[float] = []

    offset = 0
    for est, feat_idx in zip(iso.estimators_, iso.estimators_features_):
        t = est.tree_
        if_roots.append(offset)
        n_nodes = t.node_count
        depths = [0.0] * n_nodes
        stack = [(0, 0)]
        while stack:
            nid, d = stack.pop()
            left = int(t.children_left[nid])
            right = int(t.children_right[nid])
            if left == -1 and right == -1:
                depths[nid] = d + _avg_path_length(float(t.n_node_samples[nid]))
            else:
                if left != -1:
                    stack.append((left, d + 1))
                if right != -1:
                    stack.append((right, d + 1))

        for nid in range(n_nodes):
            l_val = int(t.children_left[nid])
            r_val = int(t.children_right[nid])
            raw_f = int(t.feature[nid])
            if_feat.append(-1 if l_val == -1 or raw_f < 0 else int(feat_idx[raw_f]))
            if_thresh.append(float(t.threshold[nid]))
            if_left.append(-1 if l_val == -1 else offset + l_val)
            if_right.append(-1 if r_val == -1 else offset + r_val)
            if_depth.append(float(depths[nid]))
        offset += n_nodes

    c_max = _avg_path_length(float(iso._max_samples))
    return (
        classes,
        n_features,
        _pack_c_params(
            n_features,
            n_classes,
            rf_roots,
            rf_feat,
            rf_thresh,
            rf_left,
            rf_right,
            rf_probs,
            if_roots,
            if_feat,
            if_thresh,
            if_left,
            if_right,
            if_depth,
            [float(v) for v in scaler.center_.tolist()],
            [float(v) for v in scaler.scale_.tolist()],
            c_max,
        ),
    )


def _pack_c_params(
    n_features: int,
    n_classes: int,
    rf_roots: List[int],
    rf_feat: List[int],
    rf_thresh: List[float],
    rf_left: List[int],
    rf_right: List[int],
    rf_probs: List[float],
    if_roots: List[int],
    if_feat: List[int],
    if_thresh: List[float],
    if_left: List[int],
    if_right: List[int],
    if_depth: List[float],
    scaler_center: List[float],
    scaler_scale: List[float],
    c_max: float,
) -> tuple:
    return (
        ctypes.c_int(n_features),
        ctypes.c_int(n_classes),
        ctypes.c_int(len(rf_roots)),
        (ctypes.c_int32 * len(rf_roots))(*rf_roots),
        ctypes.c_int(len(rf_feat)),
        (ctypes.c_int32 * len(rf_feat))(*rf_feat),
        (ctypes.c_double * len(rf_thresh))(*rf_thresh),
        (ctypes.c_int32 * len(rf_left))(*rf_left),
        (ctypes.c_int32 * len(rf_right))(*rf_right),
        (ctypes.c_double * len(rf_probs))(*rf_probs),
        ctypes.c_int(len(if_roots)),
        (ctypes.c_int32 * len(if_roots))(*if_roots),
        ctypes.c_int(len(if_feat)),
        (ctypes.c_int32 * len(if_feat))(*if_feat),
        (ctypes.c_double * len(if_thresh))(*if_thresh),
        (ctypes.c_int32 * len(if_left))(*if_left),
        (ctypes.c_int32 * len(if_right))(*if_right),
        (ctypes.c_double * len(if_depth))(*if_depth),
        (ctypes.c_double * len(scaler_center))(*scaler_center),
        (ctypes.c_double * len(scaler_scale))(*scaler_scale),
        ctypes.c_double(c_max),
    )


def build_native_handles_from_json(models: Dict[str, dict], n_features: int) -> Tuple[Dict[str, NativeCascadeHandle], str]:
    lib, engine_name, _ = _load_native_lib()
    if lib is None:
        return {}, engine_name
    handles: Dict[str, NativeCascadeHandle] = {}
    for name, mdl in models.items():
        classes, c_params = _flatten_json_model(mdl, n_features)
        handles[name] = NativeCascadeHandle(lib, engine_name, classes, n_features, c_params)
    return handles, engine_name


def build_native_handles_from_sklearn(models: Dict[str, object]) -> Tuple[Dict[str, NativeCascadeHandle], str]:
    lib, engine_name, _ = _load_native_lib()
    if lib is None:
        return {}, engine_name
    handles: Dict[str, NativeCascadeHandle] = {}
    for name, cascade_obj in models.items():
        classes, n_features, c_params = _flatten_sklearn_model(cascade_obj)
        handles[name] = NativeCascadeHandle(lib, engine_name, classes, n_features, c_params)
    return handles, engine_name
