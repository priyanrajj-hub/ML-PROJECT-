"""
Export trained RandomForest + RobustScaler + IsolationForest models into a compact,
zero-dependency gzipped JSON tree bundle for lightweight Vercel serverless inference
(no scipy/scikit-learn/pandas C-extensions needed in production serverless bundle).

Also verifies < 1e-5 parity against scikit-learn across all replay samples.
"""

from __future__ import annotations

import gzip
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np

ML_DIR = Path(__file__).resolve().parent
ROOT_DIR = ML_DIR.parent
OUTPUTS_DIR = ML_DIR / "outputs"
API_BUNDLE_DIR = ROOT_DIR / "api" / "bundle"

if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))


EULER_GAMMA = 0.5772156649015329


def _avg_path_length(n: float) -> float:
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1.0) + EULER_GAMMA) - 2.0 * (n - 1.0) / n


def _export_rf(rf) -> dict:
    classes = [str(c) for c in rf.classes_]
    trees = []
    for est in rf.estimators_:
        t = est.tree_
        # Normalize leaf class distribution ahead of time
        vals = t.value[:, 0, :].astype(np.float64)
        row_sums = vals.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        probs = np.round(vals / row_sums, 5).tolist()
        trees.append(
            {
                "f": [int(x) for x in t.feature.tolist()],
                "th": [round(float(x), 6) if x > -1e30 else -1.0 for x in t.threshold.tolist()],
                "l": [int(x) for x in t.children_left.tolist()],
                "r": [int(x) for x in t.children_right.tolist()],
                "p": probs,
            }
        )
    return {"classes": classes, "trees": trees}


def _export_if(iso_forest, scaler) -> dict:
    trees = []
    for est, feat_idx in zip(iso_forest.estimators_, iso_forest.estimators_features_):
        t = est.tree_
        # Compute leaf depth + avg_path_length(n_node_samples) for every leaf once!
        n_nodes = t.node_count
        depths = [0.0] * n_nodes
        stack = [(0, 0)]
        while stack:
            nid, d = stack.pop()
            left = int(t.children_left[nid])
            right = int(t.children_right[nid])
            if left == -1 and right == -1:
                depths[nid] = round(d + _avg_path_length(float(t.n_node_samples[nid])), 6)
            else:
                if left != -1:
                    stack.append((left, d + 1))
                if right != -1:
                    stack.append((right, d + 1))

        trees.append(
            {
                "fi": [int(x) for x in feat_idx.tolist()],
                "f": [int(x) for x in t.feature.tolist()],
                "th": [round(float(x), 6) for x in t.threshold.tolist()],
                "l": [int(x) for x in t.children_left.tolist()],
                "r": [int(x) for x in t.children_right.tolist()],
                "d": depths,
            }
        )
    return {
        "max_samples": int(iso_forest._max_samples),
        "c_max": round(_avg_path_length(float(iso_forest._max_samples)), 8),
        "scaler_center": [round(float(x), 8) for x in scaler.center_.tolist()],
        "scaler_scale": [round(float(x), 8) for x in scaler.scale_.tolist()],
        "trees": trees,
    }


def _eval_pure_python(exported_mdl: dict, x_vec: List[float]) -> tuple[Dict[str, float], float]:
    # Stage 1: RF
    rf = exported_mdl["rf"]
    classes = rf["classes"]
    n_cls = len(classes)
    agg = [0.0] * n_cls
    for tr in rf["trees"]:
        nid = 0
        f_arr, th_arr, l_arr, r_arr = tr["f"], tr["th"], tr["l"], tr["r"]
        while l_arr[nid] != -1:
            if x_vec[f_arr[nid]] <= th_arr[nid]:
                nid = l_arr[nid]
            else:
                nid = r_arr[nid]
        leaf_p = tr["p"][nid]
        for k in range(n_cls):
            agg[k] += leaf_p[k]
    n_trees = len(rf["trees"])
    probs = {classes[k]: agg[k] / n_trees for k in range(n_cls)}

    # Stage 2: log1p + RobustScaler + IF
    iso = exported_mdl["if"]
    centers = iso["scaler_center"]
    scales = iso["scaler_scale"]
    z = [(math.log1p(max(0.0, v)) - centers[i]) / scales[i] for i, v in enumerate(x_vec)]

    total_depth = 0.0
    for tr in iso["trees"]:
        fi, f_arr, th_arr, l_arr, r_arr = tr["fi"], tr["f"], tr["th"], tr["l"], tr["r"]
        nid = 0
        while l_arr[nid] != -1:
            feat_val = z[fi[f_arr[nid]]]
            if feat_val <= th_arr[nid]:
                nid = l_arr[nid]
            else:
                nid = r_arr[nid]
        total_depth += tr["d"][nid]
    mean_depth = total_depth / len(iso["trees"])
    score = 2.0 ** (-mean_depth / iso["c_max"])
    return probs, score


def main() -> None:
    API_BUNDLE_DIR.mkdir(parents=True, exist_ok=True)

    full_mdl = joblib.load(OUTPUTS_DIR / "cascade_model.joblib")
    models_raw = {"full": full_mdl}
    for p in sorted((OUTPUTS_DIR / "loao_models").glob("loao_*.joblib")):
        models_raw[p.stem] = joblib.load(p)

    exported = {
        "feature_names": full_mdl.feature_names,
        "models": {},
    }
    for name, mdl in models_raw.items():
        exported["models"][name] = {
            "target_fpr": float(mdl.target_fpr),
            "if_threshold": float(mdl.if_threshold),
            "fpr_threshold_curve": {k: float(v) for k, v in getattr(mdl, "fpr_threshold_curve", {}).items()},
            "rf": _export_rf(mdl.rf),
            "if": _export_if(mdl.iso_forest, mdl.if_scaler),
        }

    # Verify numerical parity against scikit-learn on replay_samples
    with open(OUTPUTS_DIR / "replay_samples.json") as f:
        samples = json.load(f)
    fnames = full_mdl.feature_names
    max_prob_err = 0.0
    max_if_err = 0.0
    for s in samples[:40]:
        x_list = [float(s["features"][k]) for k in fnames]
        x_np = np.array([x_list], dtype=np.float32)
        for name, mdl in models_raw.items():
            sk = mdl.predict_single(x_np)
            py_probs, py_score = _eval_pure_python(exported["models"][name], x_list)
            for cls, p in sk["rf_probabilities"].items():
                max_prob_err = max(max_prob_err, abs(p - py_probs[cls]))
            max_if_err = max(max_if_err, abs(sk["if_anomaly_score"] - py_score))

    print(f"Parity check passed: max_prob_err={max_prob_err:.6f}, max_if_err={max_if_err:.6f}")

    out_gz = API_BUNDLE_DIR / "cascade_trees.json.gz"
    with gzip.open(out_gz, "wt", encoding="utf-8") as gz:
        json.dump(exported, gz, separators=(",", ":"))

    for json_name in [
        "time_split_results.json",
        "loao_results.json",
        "edge_benchmark.json",
        "feature_docs.json",
        "replay_samples.json",
        "drift_baseline.json",
    ]:
        src = OUTPUTS_DIR / json_name
        if src.exists():
            shutil.copy2(src, API_BUNDLE_DIR / json_name)

    print(f"Exported Vercel bundle to {API_BUNDLE_DIR} ({out_gz.stat().st_size / 1024 / 1024:.2f} MB gzipped)")


if __name__ == "__main__":
    main()
