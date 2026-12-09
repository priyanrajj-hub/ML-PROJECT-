"""
Two-Stage Cascade Intrusion Detector (Random Forest + Isolation Forest)
and Threshold-Rule Baseline for Raspberry Pi 4 Edge Gateway.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.preprocessing import RobustScaler


@dataclass
class SplitData:
    X_train: np.ndarray
    y_train: np.ndarray
    X_benign_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    meta: Dict[str, object]


def chronological_split(
    df: pd.DataFrame,
    feature_names: List[str],
    train_frac: float = 0.60,
    benign_val_frac: float = 0.15,
) -> SplitData:
    """
    Chronological time-based split per (SourceFile, Label) campaign:
    - Sort chronologically by Timestamp (Timestamp is never included in X).
    - Benign: earlier 60% -> Train, next 15% -> Benign Validation (for IF threshold),
      latest 25% -> Test.
    - Attack classes: earlier 75% -> Train, latest 25% -> Test.
    - Never resamples before splitting.
    """
    train_parts: List[pd.DataFrame] = []
    val_benign_parts: List[pd.DataFrame] = []
    test_parts: List[pd.DataFrame] = []

    for (_, label), grp in df.groupby(["SourceFile", "Label"], sort=False):
        grp_sorted = grp.sort_values("Timestamp", kind="mergesort")
        n = len(grp_sorted)
        if n < 10:
            train_parts.append(grp_sorted)
            continue

        if label == "Benign":
            i1 = max(1, int(round(n * train_frac)))
            i2 = max(i1 + 1, int(round(n * (train_frac + benign_val_frac))))
            i2 = min(i2, n - 1)
            train_parts.append(grp_sorted.iloc[:i1])
            val_benign_parts.append(grp_sorted.iloc[i1:i2])
            test_parts.append(grp_sorted.iloc[i2:])
        else:
            split_idx = max(1, min(n - 1, int(round(n * (train_frac + benign_val_frac)))))
            train_parts.append(grp_sorted.iloc[:split_idx])
            test_parts.append(grp_sorted.iloc[split_idx:])

    train_df = pd.concat(train_parts, ignore_index=True)
    val_benign_df = pd.concat(val_benign_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)

    meta = {
        "train_rows": int(len(train_df)),
        "benign_val_rows": int(len(val_benign_df)),
        "test_rows": int(len(test_df)),
        "train_distribution": {k: int(v) for k, v in train_df["Label"].value_counts().to_dict().items()},
        "test_distribution": {k: int(v) for k, v in test_df["Label"].value_counts().to_dict().items()},
        "train_time_min": str(train_df["Timestamp"].min()),
        "train_time_max": str(train_df["Timestamp"].max()),
        "test_time_min": str(test_df["Timestamp"].min()),
        "test_time_max": str(test_df["Timestamp"].max()),
    }

    return SplitData(
        X_train=train_df[feature_names].to_numpy(dtype=np.float32),
        y_train=train_df["Label"].to_numpy(),
        X_benign_val=val_benign_df[feature_names].to_numpy(dtype=np.float32),
        X_test=test_df[feature_names].to_numpy(dtype=np.float32),
        y_test=test_df["Label"].to_numpy(),
        meta=meta,
    )


class ThresholdRuleBaseline:
    """
    Simple threshold-rule baseline fitted ONLY on Benign Train traffic.
    Flags a window as an attack if volumetric rate or SYN flag count
    exceeds high benign percentiles.
    """

    def __init__(self, feature_names: List[str], per_rule_percentile: float = 99.65):
        self.feature_names = feature_names
        self.per_rule_percentile = per_rule_percentile
        self.thresholds: Dict[str, float] = {}
        self.rule_features = ["Flow Pkts/s", "Flow Byts/s", "SYN Flag Cnt"]

    def fit(self, X_benign: np.ndarray) -> "ThresholdRuleBaseline":
        for fname in self.rule_features:
            if fname in self.feature_names:
                idx = self.feature_names.index(fname)
                self.thresholds[fname] = float(np.percentile(X_benign[:, idx], self.per_rule_percentile))
        return self

    def predict_attack(self, X: np.ndarray) -> np.ndarray:
        flags = np.zeros(len(X), dtype=bool)
        for fname, thr in self.thresholds.items():
            idx = self.feature_names.index(fname)
            flags |= X[:, idx] > thr
        return flags


class CascadeIDS:
    """
    Two-stage edge IDS:
    1) RandomForestClassifier (class_weight='balanced' on TRAIN only)
    2) IsolationForest fitted on BENIGN TRAIN only; threshold set as percentile
       on held-out BENIGN VALIDATION set for configurable target FPR (default 1%).
    """

    def __init__(
        self,
        feature_names: List[str],
        target_fpr: float = 0.01,
        rf_estimators: int = 120,
        rf_max_depth: int = 20,
        if_estimators: int = 150,
        if_max_samples: int = 4096,
        random_state: int = 42,
    ):
        self.feature_names = feature_names
        self.target_fpr = target_fpr
        self.random_state = random_state

        self.rf = RandomForestClassifier(
            n_estimators=rf_estimators,
            max_depth=rf_max_depth,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        )
        self.if_scaler = RobustScaler(quantile_range=(5.0, 95.0))
        self.iso_forest = IsolationForest(
            n_estimators=if_estimators,
            max_samples=if_max_samples,
            max_features=1.0,
            contamination="auto",
            random_state=random_state,
            n_jobs=-1,
        )
        self.if_threshold: float = 0.5
        self.benign_val_score_stats: Dict[str, float] = {}
        self.fpr_threshold_curve: Dict[str, float] = {}

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_benign_val: np.ndarray,
    ) -> "CascadeIDS":
        # Stage 1: RF on full train split (imbalance handled via class_weight='balanced')
        self.rf.fit(X_train, y_train)

        # Stage 2: Isolation Forest fitted ONLY on Benign Train (log1p + RobustScaler)
        benign_mask = y_train == "Benign"
        X_benign_train = X_train[benign_mask]
        if len(X_benign_train) == 0:
            raise ValueError("No Benign rows present in training split for IsolationForest.")
        X_benign_scaled = self._transform_for_if(X_benign_train, fit=True)
        self.iso_forest.fit(X_benign_scaled)

        # Switch to single-thread execution post-fit to eliminate joblib overhead on edge single-window inference
        self.rf.n_jobs = 1
        self.iso_forest.n_jobs = 1

        # Calibrate anomaly threshold ONLY on held-out Benign Validation set
        val_scores = self.anomaly_scores(X_benign_val)
        percentile = 100.0 * (1.0 - self.target_fpr)
        self.if_threshold = float(np.percentile(val_scores, percentile))
        self.fpr_threshold_curve = {
            f"{fpr:.3f}": float(np.percentile(val_scores, 100.0 * (1.0 - fpr)))
            for fpr in [0.002, 0.005, 0.01, 0.02, 0.03, 0.05]
        }
        self.benign_val_score_stats = {
            "target_fpr": float(self.target_fpr),
            "percentile": float(percentile),
            "threshold": float(self.if_threshold),
            "val_score_min": float(np.min(val_scores)),
            "val_score_median": float(np.median(val_scores)),
            "val_score_p95": float(np.percentile(val_scores, 95)),
            "val_score_p99": float(np.percentile(val_scores, 99)),
            "val_score_max": float(np.max(val_scores)),
        }
        return self

    def _transform_for_if(self, X: np.ndarray, fit: bool = False) -> np.ndarray:
        """Apply log1p + RobustScaler (fitted on Benign Train only) for heavy-tailed flow rates."""
        X_log = np.log1p(np.clip(np.asarray(X, dtype=np.float64), 0.0, None))
        if fit:
            return self.if_scaler.fit_transform(X_log)
        return self.if_scaler.transform(X_log)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """Higher score = more anomalous (-score_samples)."""
        X_scaled = self._transform_for_if(X, fit=False)
        return -self.iso_forest.score_samples(X_scaled)

    def predict_cascade(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Execute full 2-stage cascade:
        - RF predicts first.
        - Rows RF labels 'Benign' are scored by IsolationForest.
        - If score > threshold -> 'Unknown anomaly'.
        - Else -> 'Benign'.
        - Rows RF labels as attack -> 'Known: <class>'.
        """
        rf_preds = self.rf.predict(X)
        rf_probs = self.rf.predict_proba(X)

        n = len(X)
        alerts = np.empty(n, dtype=object)
        stages = np.empty(n, dtype=object)
        if_scores = np.zeros(n, dtype=np.float64)
        is_attack = np.ones(n, dtype=bool)

        benign_mask = rf_preds == "Benign"
        known_mask = ~benign_mask

        # Stage 1 known attacks
        for idx in np.where(known_mask)[0]:
            alerts[idx] = f"Known: {rf_preds[idx]}"
            stages[idx] = "Stage 1: Random Forest"

        # Stage 2 checks ONLY rows RF marked Benign
        if np.any(benign_mask):
            b_idx = np.where(benign_mask)[0]
            b_scores = self.anomaly_scores(X[b_idx])
            if_scores[b_idx] = b_scores
            unknown_flags = b_scores > self.if_threshold
            for local_i, global_i in enumerate(b_idx):
                if unknown_flags[local_i]:
                    alerts[global_i] = "Unknown anomaly"
                    stages[global_i] = "Stage 2: Isolation Forest"
                    is_attack[global_i] = True
                else:
                    alerts[global_i] = "Benign"
                    stages[global_i] = "Stage 2: Cleared Benign"
                    is_attack[global_i] = False

        # For full visibility / ROC on all rows, also compute all IF scores if needed
        return {
            "rf_preds": rf_preds,
            "rf_probs": rf_probs,
            "if_scores": if_scores,
            "alerts": alerts,
            "stages": stages,
            "is_attack": is_attack,
        }

    def predict_single(self, x_row: np.ndarray) -> Dict[str, object]:
        """Run cascade inference on a single window feature vector (shape 1D or (1, F))."""
        x_2d = np.asarray(x_row, dtype=np.float32).reshape(1, -1)
        rf_pred = str(self.rf.predict(x_2d)[0])
        rf_prob_vec = self.rf.predict_proba(x_2d)[0]
        rf_probs = {
            str(cls): round(float(p), 5)
            for cls, p in zip(self.rf.classes_, rf_prob_vec)
        }
        if_score = float(self.anomaly_scores(x_2d)[0])

        if rf_pred != "Benign":
            alert = f"Known: {rf_pred}"
            stage = "Stage 1: Random Forest"
            is_attack = True
            verdict_class = rf_pred
        elif if_score > self.if_threshold:
            alert = "Unknown anomaly"
            stage = "Stage 2: Isolation Forest"
            is_attack = True
            verdict_class = "Unknown anomaly"
        else:
            alert = "Benign"
            stage = "Stage 2: Cleared Benign"
            is_attack = False
            verdict_class = "Benign"

        return {
            "alert": alert,
            "verdict_class": verdict_class,
            "stage": stage,
            "is_attack": is_attack,
            "rf_prediction": rf_pred,
            "rf_probabilities": rf_probs,
            "if_anomaly_score": round(if_score, 6),
            "if_threshold": round(self.if_threshold, 6),
            "threshold_margin": round(if_score - self.if_threshold, 6),
        }
