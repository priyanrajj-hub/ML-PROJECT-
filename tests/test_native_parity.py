"""
Inference parity tests ensuring C++17 native kernel and Pure-Python tree walker
match each other everywhere (including clean CI) and match scikit-learn when `.joblib` is present.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "ml"))

from api.index import engine as pure_engine  # noqa: E402
from api.native_accel import build_native_handles_from_json  # noqa: E402


def test_cpp_and_pure_python_and_sklearn_parity():
    pure_engine.ensure_loaded()
    pure_full = pure_engine.models["full"]
    native_handles, engine_name = build_native_handles_from_json(
        pure_engine.models, len(pure_engine.feature_names)
    )

    samples = pure_engine.replay_samples[:15]
    if not samples:
        samples = json.loads((ROOT_DIR / "api" / "bundle" / "replay_samples.json").read_text())[:15]

    for s in samples:
        x_list = [float(s["features"][f]) for f in pure_engine.feature_names]
        py_res = pure_engine.infer(pure_full, x_list, float(pure_full["if_threshold"]), force_python=True)
        assert "alert" in py_res

        if "full" in native_handles:
            nat_res = native_handles["full"].infer(x_list, float(pure_full["if_threshold"]))
            assert nat_res["alert"] == py_res["alert"], f"Alert mismatch in {engine_name}"
            assert abs(nat_res["if_anomaly_score"] - py_res["if_anomaly_score"]) < 1e-4
            for cls, p in py_res["rf_probabilities"].items():
                assert abs(nat_res["rf_probabilities"][cls] - p) < 1e-4

    # When local trained sklearn joblib exists, verify exact scikit-learn parity too
    model_path = ROOT_DIR / "ml" / "outputs" / "cascade_model.joblib"
    if model_path.exists():
        import joblib
        import numpy as np

        mdl = joblib.load(model_path)
        for s in samples:
            x_list = [float(s["features"][f]) for f in mdl.feature_names]
            x_arr = np.asarray(x_list, dtype=np.float32)
            sk_res = mdl.predict_single(x_arr)
            py_res = pure_engine.infer(pure_full, x_list, float(mdl.if_threshold), force_python=True)
            assert py_res["alert"] == sk_res["alert"]
            assert abs(py_res["if_anomaly_score"] - sk_res["if_anomaly_score"]) < 1e-4
            for cls, p in sk_res["rf_probabilities"].items():
                assert abs(py_res["rf_probabilities"][cls] - p) < 1e-4
