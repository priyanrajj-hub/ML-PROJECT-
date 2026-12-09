"""
Feature Distribution & Population Stability Index (PSI) Drift Analyzer.

Builds a reference decile histogram baseline strictly from the training split and
evaluates covariate shift (PSI + quantile out-of-range checks) against chronological
test data or incoming live Raspberry Pi flow vectors.
"""

from __future__ import annotations

import math
from typing import Dict, List

EPS = 1e-6


def _quantiles(sorted_vals: List[float], probs: List[float]) -> List[float]:
    n = len(sorted_vals)
    if n == 0:
        return [0.0 for _ in probs]
    out: List[float] = []
    for p in probs:
        idx = (n - 1) * p
        lo = int(math.floor(idx))
        hi = int(math.ceil(idx))
        frac = idx - lo
        val = sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac
        out.append(float(val))
    return out


def compute_reference_profile(
    rows: List[List[float]],
    feature_names: List[str],
    n_bins: int = 10,
) -> Dict[str, dict]:
    """Compute decile bin edges and reference proportions from Training split rows."""
    profile: Dict[str, dict] = {}
    n_rows = len(rows)
    if n_rows == 0:
        return profile

    probs = [i / n_bins for i in range(n_bins + 1)]
    for f_idx, fname in enumerate(feature_names):
        vals = sorted(max(0.0, float(r[f_idx])) for r in rows)
        edges = _quantiles(vals, probs)
        # Ensure strictly increasing unique edges when zero-inflated (common for TCP flags)
        dedup_edges = [edges[0]]
        for e in edges[1:]:
            if e > dedup_edges[-1] + 1e-9:
                dedup_edges.append(e)
        if len(dedup_edges) < 2:
            dedup_edges = [vals[0], vals[-1] + 1.0]

        counts = [0] * (len(dedup_edges) - 1)
        for v in vals:
            placed = False
            for b in range(len(counts) - 1):
                if v <= dedup_edges[b + 1]:
                    counts[b] += 1
                    placed = True
                    break
            if not placed:
                counts[-1] += 1

        props = [max(EPS, c / n_rows) for c in counts]
        norm = sum(props)
        props = [round(p / norm, 6) for p in props]

        profile[fname] = {
            "edges": [round(e, 4) for e in dedup_edges],
            "ref_props": props,
            "p05": round(_quantiles(vals, [0.05])[0], 4),
            "median": round(_quantiles(vals, [0.50])[0], 4),
            "p95": round(_quantiles(vals, [0.95])[0], 4),
            "p99": round(_quantiles(vals, [0.99])[0], 4),
        }
    return profile


def compute_psi_report(
    reference_profile: Dict[str, dict],
    target_rows: List[List[float]],
    feature_names: List[str],
) -> Dict[str, object]:
    """
    Calculate Population Stability Index (PSI) per feature:
    - PSI < 0.10: Negligible shift
    - 0.10 <= PSI < 0.25: Moderate shift (monitor)
    - PSI >= 0.25: Significant distribution shift / OOD warning
    """
    n_target = len(target_rows)
    if n_target == 0 or not reference_profile:
        return {"sample_count": 0, "max_psi": 0.0, "mean_psi": 0.0, "ood_features": [], "per_feature": []}

    per_feature: List[dict] = []
    ood_features: List[str] = []

    for f_idx, fname in enumerate(feature_names):
        spec = reference_profile.get(fname)
        if not spec:
            continue
        edges = spec["edges"]
        ref_props = spec["ref_props"]
        n_bins = len(ref_props)
        counts = [0] * n_bins
        vals = []

        for r in target_rows:
            v = max(0.0, float(r[f_idx]))
            vals.append(v)
            placed = False
            for b in range(n_bins - 1):
                if v <= edges[b + 1]:
                    counts[b] += 1
                    placed = True
                    break
            if not placed:
                counts[-1] += 1

        psi = 0.0
        for ref_p, cnt in zip(ref_props, counts):
            cur_p = max(EPS, cnt / n_target)
            psi += (cur_p - ref_p) * math.log(cur_p / ref_p)

        vals.sort()
        cur_med = _quantiles(vals, [0.50])[0]
        cur_p95 = _quantiles(vals, [0.95])[0]
        status = "ood" if psi >= 0.25 else ("monitor" if psi >= 0.10 else "stable")
        if status == "ood":
            ood_features.append(fname)

        per_feature.append(
            {
                "feature": fname,
                "psi": round(psi, 4),
                "status": status,
                "train_median": spec["median"],
                "target_median": round(cur_med, 4),
                "train_p95": spec["p95"],
                "target_p95": round(cur_p95, 4),
            }
        )

    per_feature.sort(key=lambda x: x["psi"], reverse=True)
    psis = [p["psi"] for p in per_feature]
    return {
        "sample_count": n_target,
        "max_psi": round(max(psis) if psis else 0.0, 4),
        "mean_psi": round(sum(psis) / len(psis) if psis else 0.0, 4),
        "ood_features": ood_features,
        "per_feature": per_feature,
    }
