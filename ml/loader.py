"""
Dataset loader and cleaner for CSE-CIC-IDS2018 CSV files placed in /ml/data/.

Responsibilities:
- Auto-detect behavioural feature columns, Timestamp column, and Label column.
- Strip repeated mid-file headers (common in CSE-CIC-IDS2018).
- Clean inf/-inf/NaN rows and drop duplicates.
- Map raw attack labels to canonical classes: Benign, DoS, DDoS, BruteForce.
- Keep Timestamp ONLY for chronological splitting, never as a feature.
- Drop identifier columns (IPs, Ports, Flow ID, Protocol, Timestamp) from X.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from feature_config import (
    BEHAVIOURAL_FEATURES,
    CANONICAL_CLASSES,
    FEATURE_NAMES,
    LABEL_ALIASES,
    TIMESTAMP_ALIASES,
    build_column_lookup,
    resolve_column,
)


@dataclass
class DatasetBundle:
    df: pd.DataFrame
    feature_names: List[str]
    stats: Dict[str, object]


def map_label(raw_label: str) -> Optional[str]:
    """Map raw CSE-CIC-IDS2018 label string to canonical class or None if out of scope."""
    if not isinstance(raw_label, str):
        return None
    val = raw_label.strip().lower()
    if not val or val == "label":
        return None
    if val == "benign":
        return "Benign"
    if "ddos" in val:
        return "DDoS"
    if "dos" in val:
        return "DoS"
    if "brute" in val:
        return "BruteForce"
    return None


def _read_single_csv(path: Path, max_rows_per_file: Optional[int] = None) -> pd.DataFrame:
    """Read a single CSV file and normalize its columns to canonical names."""
    header_df = pd.read_csv(path, nrows=0)
    header_df.columns = [c.strip() for c in header_df.columns]
    col_lookup = build_column_lookup(list(header_df.columns))

    rename_map: Dict[str, str] = {}
    use_cols: List[str] = []

    ts_col = resolve_column(col_lookup, TIMESTAMP_ALIASES)
    if ts_col is None:
        raise ValueError(f"Could not detect Timestamp column in {path.name}")
    rename_map[ts_col] = "Timestamp"
    use_cols.append(ts_col)

    lbl_col = resolve_column(col_lookup, LABEL_ALIASES)
    if lbl_col is None:
        raise ValueError(f"Could not detect Label column in {path.name}")
    rename_map[lbl_col] = "Label"
    use_cols.append(lbl_col)

    for feat in BEHAVIOURAL_FEATURES:
        matched = resolve_column(col_lookup, feat.aliases)
        if matched is None:
            raise ValueError(f"Missing behavioural feature '{feat.name}' in {path.name}")
        rename_map[matched] = feat.name
        if matched not in use_cols:
            use_cols.append(matched)

    df = pd.read_csv(
        path,
        usecols=lambda c: c.strip() in use_cols,
        nrows=max_rows_per_file,
        low_memory=False,
    )
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns=rename_map)

    # Strip repeated mid-file headers and map canonical labels
    df["RawLabel"] = df["Label"].astype(str).str.strip()
    df = df[df["RawLabel"].str.lower() != "label"].copy()
    df["Label"] = df["RawLabel"].map(map_label)
    df = df[df["Label"].isin(CANONICAL_CLASSES)].copy()

    # Parse Timestamp strictly for chronological splitting
    df["Timestamp"] = pd.to_datetime(
        df["Timestamp"].astype(str).str.strip(),
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    if df["Timestamp"].isna().mean() > 0.5:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"]).copy()

    # CSE-CIC-IDS2018 logs 12-hour clock without AM/PM (08:00-12:59 AM, 01:00-07:59 PM)
    pm_mask = df["Timestamp"].dt.hour < 8
    df.loc[pm_mask, "Timestamp"] = df.loc[pm_mask, "Timestamp"] + pd.Timedelta(hours=12)

    # Convert behavioural features to numeric and sanitize inf/NaN
    for col in FEATURE_NAMES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df = df.dropna(subset=FEATURE_NAMES).copy()

    # Clamp impossible negative durations/rates produced by CICFlowMeter clock skew
    for col in FEATURE_NAMES:
        df = df[df[col] >= 0]

    df["SourceFile"] = path.name
    return df


def load_dataset(
    data_dir: Path,
    max_rows_per_file: Optional[int] = None,
    max_total_rows: Optional[int] = None,
    random_state: int = 42,
) -> DatasetBundle:
    """
    Load all CSV files in data_dir, clean, deduplicate, and return a DatasetBundle.

    Note: Timestamp and SourceFile are retained ONLY for chronological splitting.
    """
    csv_files = sorted(data_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {data_dir}. Place CSE-CIC-IDS2018 CSV files there."
        )

    frames: List[pd.DataFrame] = []
    per_file_counts: Dict[str, Dict[str, int]] = {}
    for csv_path in csv_files:
        part = _read_single_csv(csv_path, max_rows_per_file=max_rows_per_file)
        if part.empty:
            continue
        per_file_counts[csv_path.name] = part["Label"].value_counts().to_dict()
        frames.append(part)

    if not frames:
        raise RuntimeError("All loaded CSV files produced zero valid rows after cleaning.")

    df = pd.concat(frames, ignore_index=True)
    rows_before_dedup = len(df)
    df = df.drop_duplicates(subset=FEATURE_NAMES + ["Label"]).reset_index(drop=True)
    rows_after_dedup = len(df)

    # Optional cap preserving per-file class & temporal distribution for fast local runs
    if max_total_rows is not None and len(df) > max_total_rows:
        # Stratified by (SourceFile, Label) while maintaining chronological order within each group
        rng = np.random.default_rng(random_state)
        keep_indices: List[int] = []
        total = len(df)
        for (_, _), grp in df.groupby(["SourceFile", "Label"], sort=False):
            target_n = max(1, int(round(len(grp) / total * max_total_rows)))
            if len(grp) <= target_n:
                keep_indices.extend(grp.index.tolist())
            else:
                chosen = np.sort(rng.choice(grp.index.to_numpy(), size=target_n, replace=False))
                keep_indices.extend(chosen.tolist())
        df = df.loc[sorted(keep_indices)].reset_index(drop=True)

    stats = {
        "files_loaded": [p.name for p in csv_files],
        "rows_before_dedup": int(rows_before_dedup),
        "rows_after_dedup": int(rows_after_dedup),
        "rows_used": int(len(df)),
        "class_distribution": {k: int(v) for k, v in df["Label"].value_counts().to_dict().items()},
        "per_file_raw_distribution": per_file_counts,
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
    }
    return DatasetBundle(df=df, feature_names=FEATURE_NAMES, stats=stats)
