"""
Train models and run all required ML experiments on CSE-CIC-IDS2018:
  a) Time-split evaluation -> /ml/outputs/time_split_results.json
  b) Leave-One-Attack-Out (LOAO) -> /ml/outputs/loao_results.json
  c) Export trained CascadeIDS artifacts + real replay samples for dashboard.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.preprocessing import label_binarize

from cascade import CascadeIDS, SplitData, ThresholdRuleBaseline, chronological_split
from feature_config import ATTACK_CLASSES, CANONICAL_CLASSES, export_feature_docs
from loader import load_dataset

WINDOWS_PER_HOUR = 720.0  # 3600 seconds / 5-second window


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 80) -> List[Dict[str, float]]:
    if len(x) <= max_points:
        idxs = np.arange(len(x))
    else:
        idxs = np.unique(np.linspace(0, len(x) - 1, max_points, dtype=int))
    return [{"x": round(float(x[i]), 5), "y": round(float(y[i]), 5)} for i in idxs]


def evaluate_time_split(split: SplitData, feature_names: List[str], target_fpr: float) -> tuple[CascadeIDS, dict]:
    model = CascadeIDS(feature_names=feature_names, target_fpr=target_fpr)
    model.fit(split.X_train, split.y_train, split.X_benign_val)

    out = model.predict_cascade(split.X_test)
    rf_preds = out["rf_preds"]
    rf_probs = out["rf_probs"]
    is_attack_cascade = out["is_attack"]

    # Per-class metrics on RF supervised classifier
    present_classes = [c for c in CANONICAL_CLASSES if c in np.unique(split.y_test)]
    report = classification_report(
        split.y_test,
        rf_preds,
        labels=present_classes,
        output_dict=True,
        zero_division=0,
    )

    per_class = {}
    for cls in present_classes:
        per_class[cls] = {
            "precision": round(float(report[cls]["precision"]), 4),
            "recall": round(float(report[cls]["recall"]), 4),
            "f1": round(float(report[cls]["f1-score"]), 4),
            "support": int(report[cls]["support"]),
        }

    macro_f1 = float(f1_score(split.y_test, rf_preds, labels=present_classes, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(split.y_test, rf_preds, labels=present_classes, average="weighted", zero_division=0))
    accuracy = float(accuracy_score(split.y_test, rf_preds))

    cm = confusion_matrix(split.y_test, rf_preds, labels=present_classes).tolist()

    # Cascade binary attack vs benign metrics
    y_test_attack = split.y_test != "Benign"
    benign_mask = ~y_test_attack
    cascade_fpr = float(np.mean(is_attack_cascade[benign_mask])) if np.any(benign_mask) else 0.0
    cascade_attack_recall = float(np.mean(is_attack_cascade[y_test_attack])) if np.any(y_test_attack) else 0.0
    unknown_flagged_on_benign = int(np.sum((out["alerts"] == "Unknown anomaly") & benign_mask))
    unknown_flagged_on_attack = int(np.sum((out["alerts"] == "Unknown anomaly") & y_test_attack))

    # ROC and PR curves per class (One-vs-Rest using RF probabilities)
    rf_classes = list(model.rf.classes_)
    y_bin = label_binarize(split.y_test, classes=rf_classes)
    roc_curves: Dict[str, object] = {}
    pr_curves: Dict[str, object] = {}

    for idx, cls in enumerate(rf_classes):
        y_true_c = y_bin[:, idx]
        if len(np.unique(y_true_c)) < 2:
            continue
        scores_c = rf_probs[:, idx]
        fpr_arr, tpr_arr, _ = roc_curve(y_true_c, scores_c)
        auc_val = roc_auc_score(y_true_c, scores_c)
        prec_arr, rec_arr, _ = precision_recall_curve(y_true_c, scores_c)
        ap_val = average_precision_score(y_true_c, scores_c)

        roc_curves[cls] = {
            "auc": round(float(auc_val), 4),
            "points": _downsample_curve(fpr_arr, tpr_arr),
        }
        pr_curves[cls] = {
            "ap": round(float(ap_val), 4),
            "points": _downsample_curve(rec_arr, prec_arr),
        }

    # Feature importances from RF
    importances = [
        {"feature": f, "importance": round(float(imp), 5)}
        for f, imp in sorted(
            zip(feature_names, model.rf.feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    result = {
        "split_metadata": split.meta,
        "target_fpr": float(target_fpr),
        "if_calibration": model.benign_val_score_stats,
        "classes": present_classes,
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class,
        "confusion_matrix": {"labels": present_classes, "matrix": cm},
        "cascade_summary": {
            "attack_recall": round(cascade_attack_recall, 4),
            "benign_fpr": round(cascade_fpr, 5),
            "false_alarms_per_hour_5s_window": round(cascade_fpr * WINDOWS_PER_HOUR, 2),
            "unknown_flagged_on_benign": unknown_flagged_on_benign,
            "unknown_flagged_on_known_attack": unknown_flagged_on_attack,
        },
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "feature_importances": importances,
    }
    return model, result


def evaluate_loao(
    split: SplitData,
    feature_names: List[str],
    target_fpr: float,
    loao_models_dir: Path | None = None,
) -> dict:
    """
    Leave-One-Attack-Out (LOAO):
    For each attack class A in [DoS, DDoS, BruteForce]:
      - Hold A out completely from RF training.
      - Fit IsolationForest ONLY on Benign Train.
      - Calibrate IF threshold ONLY on Benign Validation (target FPR).
      - Fit ThresholdRuleBaseline ONLY on Benign Train.
      - Test on Benign Test + Held-Out Attack Test.
      - Compare Recall on unseen attack & Benign FPR & False Alarms/Hour (5s windows)
        for: RF alone, IsolationForest alone, Cascade (RF + IF), Threshold-rule baseline.
    """
    benign_test_mask = split.y_test == "Benign"
    X_benign_test = split.X_test[benign_test_mask]

    # Shared IF + Baseline (since both fit on Benign Train only)
    base_if_model = CascadeIDS(feature_names=feature_names, target_fpr=target_fpr)
    benign_train_mask = split.y_train == "Benign"
    X_benign_train = split.X_train[benign_train_mask]

    rule_baseline = ThresholdRuleBaseline(feature_names=feature_names, per_rule_percentile=99.65)
    rule_baseline.fit(X_benign_train)

    loao_experiments: List[dict] = []

    for held_out in ATTACK_CLASSES:
        atk_test_mask = split.y_test == held_out
        if not np.any(atk_test_mask):
            continue

        # Remove held-out attack from training set
        keep_train_mask = split.y_train != held_out
        X_tr_loao = split.X_train[keep_train_mask]
        y_tr_loao = split.y_train[keep_train_mask]

        model = CascadeIDS(feature_names=feature_names, target_fpr=target_fpr)
        model.fit(X_tr_loao, y_tr_loao, split.X_benign_val)

        if loao_models_dir is not None:
            loao_models_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(model, loao_models_dir / f"loao_{held_out}.joblib")

        X_atk_test = split.X_test[atk_test_mask]

        # 1) RF Alone
        rf_benign_pred = model.rf.predict(X_benign_test) != "Benign"
        rf_atk_pred = model.rf.predict(X_atk_test) != "Benign"
        rf_fpr = float(np.mean(rf_benign_pred))
        rf_recall = float(np.mean(rf_atk_pred))

        # 2) Isolation Forest Alone
        if_benign_scores = model.anomaly_scores(X_benign_test)
        if_atk_scores = model.anomaly_scores(X_atk_test)
        if_fpr = float(np.mean(if_benign_scores > model.if_threshold))
        if_recall = float(np.mean(if_atk_scores > model.if_threshold))

        # 3) Two-Stage Cascade (RF + IF)
        cas_benign = model.predict_cascade(X_benign_test)
        cas_atk = model.predict_cascade(X_atk_test)
        cas_fpr = float(np.mean(cas_benign["is_attack"]))
        cas_recall = float(np.mean(cas_atk["is_attack"]))
        cas_unknown_hits = int(np.sum(cas_atk["alerts"] == "Unknown anomaly"))
        cas_known_hits = int(np.sum(cas_atk["is_attack"]) - cas_unknown_hits)

        # 4) Threshold-Rule Baseline
        rule_fpr = float(np.mean(rule_baseline.predict_attack(X_benign_test)))
        rule_recall = float(np.mean(rule_baseline.predict_attack(X_atk_test)))

        def _row(name: str, recall: float, fpr: float, extra: dict | None = None) -> dict:
            d = {
                "detector": name,
                "novel_attack_recall": round(recall, 4),
                "benign_fpr": round(fpr, 5),
                "false_alarms_per_hour": round(fpr * WINDOWS_PER_HOUR, 2),
            }
            if extra:
                d.update(extra)
            return d

        loao_experiments.append(
            {
                "held_out_attack": held_out,
                "held_out_test_samples": int(len(X_atk_test)),
                "benign_test_samples": int(len(X_benign_test)),
                "if_threshold": round(model.if_threshold, 6),
                "detectors": [
                    _row("RF Alone", rf_recall, rf_fpr),
                    _row("Isolation Forest Alone", if_recall, if_fpr),
                    _row(
                        "Cascade (RF + IF)",
                        cas_recall,
                        cas_fpr,
                        {
                            "caught_as_unknown_anomaly": cas_unknown_hits,
                            "caught_as_known_proxy": cas_known_hits,
                        },
                    ),
                    _row("Threshold-Rule Baseline", rule_recall, rule_fpr),
                ],
            }
        )

    return {
        "target_fpr": float(target_fpr),
        "window_seconds": 5,
        "windows_per_hour": int(WINDOWS_PER_HOUR),
        "rule_baseline_thresholds": rule_baseline.thresholds,
        "experiments": loao_experiments,
    }


def build_replay_samples(
    split: SplitData,
    model: CascadeIDS,
    feature_names: List[str],
    per_class: int = 25,
) -> List[dict]:
    """Export real CSE-CIC-IDS2018 test-split rows for live gateway dashboard replay."""
    rng = np.random.default_rng(42)
    samples: List[dict] = []
    for cls in CANONICAL_CLASSES:
        idxs = np.where(split.y_test == cls)[0]
        if len(idxs) == 0:
            continue
        chosen = rng.choice(idxs, size=min(per_class, len(idxs)), replace=False)
        for i in chosen:
            row = split.X_test[i]
            pred = model.predict_single(row)
            samples.append(
                {
                    "ground_truth": str(cls),
                    "features": {f: round(float(v), 4) for f, v in zip(feature_names, row)},
                    "cascade_preview": pred,
                }
            )
    rng.shuffle(samples)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Cascade IDS and run experiments.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--outputs-dir", type=Path, default=Path(__file__).resolve().parent / "outputs")
    parser.add_argument("--target-fpr", type=float, default=0.01)
    parser.add_argument("--max-total-rows", type=int, default=180000)
    args = parser.parse_args()

    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading dataset from {args.data_dir}...")
    bundle = load_dataset(args.data_dir, max_total_rows=args.max_total_rows)
    print("Dataset stats:", json.dumps(bundle.stats, indent=2))

    split = chronological_split(bundle.df, bundle.feature_names)
    print("Split meta:", json.dumps(split.meta, indent=2))

    print("Running Experiment A: Time-split evaluation...")
    model, time_split_res = evaluate_time_split(split, bundle.feature_names, target_fpr=args.target_fpr)
    time_split_res["dataset_stats"] = bundle.stats
    with open(args.outputs_dir / "time_split_results.json", "w") as f:
        json.dump(time_split_res, f, indent=2)

    print("Running Experiment B: Leave-One-Attack-Out (LOAO)...")
    loao_res = evaluate_loao(
        split,
        bundle.feature_names,
        target_fpr=args.target_fpr,
        loao_models_dir=args.outputs_dir / "loao_models",
    )
    with open(args.outputs_dir / "loao_results.json", "w") as f:
        json.dump(loao_res, f, indent=2)

    print("Saving trained model artifacts & replay stream...")
    joblib.dump(model, args.outputs_dir / "cascade_model.joblib")
    with open(args.outputs_dir / "feature_docs.json", "w") as f:
        json.dump(
            {
                "feature_names": bundle.feature_names,
                "features": export_feature_docs(),
                "excluded_columns": ["Flow ID", "Src IP", "Dst IP", "Src Port", "Dst Port", "Protocol", "Timestamp"],
            },
            f,
            indent=2,
        )

    replay = build_replay_samples(split, model, bundle.feature_names, per_class=30)
    with open(args.outputs_dir / "replay_samples.json", "w") as f:
        json.dump(replay, f, indent=2)

    print("Training and experiments complete! Outputs written to", args.outputs_dir)


if __name__ == "__main__":
    main()
