"""
Anti-leakage, split chronological ordering, and evaluation artifact integrity tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "ml"))

from cascade import chronological_split  # noqa: E402
from feature_config import EXCLUDED_IDENTIFIER_COLUMNS, FEATURE_NAMES  # noqa: E402


def test_feature_schema_excludes_identifiers():
    assert len(FEATURE_NAMES) == 18
    lower_features = {f.lower() for f in FEATURE_NAMES}
    for forbidden in ("ip", "src", "dst", "port", "timestamp", "label", "flow id"):
        if forbidden in ("ip", "src", "dst", "port", "timestamp", "label"):
            assert not any(forbidden in lf for lf in lower_features), f"Leakage risk in {lower_features}"
    assert "Timestamp" in EXCLUDED_IDENTIFIER_COLUMNS
    assert "Src IP" in EXCLUDED_IDENTIFIER_COLUMNS
    assert "Dst IP" in EXCLUDED_IDENTIFIER_COLUMNS


def test_chronological_split_preserves_temporal_order():
    ts = pd.date_range("2018-02-14 08:00:00", periods=100, freq="1min")
    df = pd.DataFrame(
        {
            "SourceFile": ["day1.csv"] * 100,
            "Label": ["Benign"] * 60 + ["DoS"] * 40,
            "Timestamp": ts,
            **{f: np.arange(100, dtype=float) for f in FEATURE_NAMES},
        }
    )
    split = chronological_split(df, FEATURE_NAMES)
    assert split.meta["train_rows"] + split.meta["benign_val_rows"] + split.meta["test_rows"] == 100
    assert (split.X_benign_val[:, 0].max()) < (split.X_test[split.y_test == "Benign"][:, 0].min())
    benign_train = split.X_train[split.y_train == "Benign"][:, 0]
    assert benign_train.max() < split.X_benign_val[:, 0].min()


def test_saved_evaluation_artifacts_complete_and_honest():
    out_dir = ROOT_DIR / "ml" / "outputs"
    ts = json.loads((out_dir / "time_split_results.json").read_text())
    loao = json.loads((out_dir / "loao_results.json").read_text())
    drift = json.loads((out_dir / "drift_baseline.json").read_text())

    for key in (
        "accuracy",
        "balanced_accuracy",
        "balanced_accuracy_ci95",
        "mcc",
        "macro_f1",
        "macro_f1_ci95",
        "supervised_baselines",
        "threshold_sensitivity",
        "model_footprint",
    ):
        assert key in ts, f"Missing {key} in time_split_results.json"

    assert len(ts["supervised_baselines"]) >= 2
    assert len(ts["threshold_sensitivity"]) >= 5
    assert ts["if_calibration"]["threshold"] == ts["if_calibration"]["val_score_p99"]

    assert len(loao["experiments"]) == 3
    det_names = {d["detector"] for d in loao["experiments"][0]["detectors"]}
    assert "One-Class SVM (RBF)" in det_names
    assert "Local Outlier Factor" in det_names
    assert "Threshold-Rule Baseline" in det_names

    assert "chronological_test_psi" in drift
    assert len(drift["chronological_test_psi"]["per_feature"]) == 18
