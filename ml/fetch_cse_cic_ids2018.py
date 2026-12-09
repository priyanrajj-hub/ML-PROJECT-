"""
Fetch representative, time-spanning subsets of real CSE-CIC-IDS2018 CSVs
from the official public AWS S3 mirror (identical schema to Kaggle
solarmainframe/ids-intrusion-csv) into /ml/data/.

Run with --full to download complete ~340 MB daily CSVs instead of fast slices.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import httpx

BASE_S3 = (
    "https://cse-cic-ids2018.s3.amazonaws.com/"
    "Processed%20Traffic%20Data%20for%20ML%20Algorithms"
)

SOURCES = {
    "Wednesday-14-02-2018": {
        "filename": "Wednesday-14-02-2018_TrafficForML_CICFlowMeter.csv",
        "out_name": "Wednesday-14-02-2018_BruteForce_subset.csv",
        "slices": [(0.0, 12_000_000), (0.245, 8_000_000), (0.55, 8_000_000), (0.80, 8_000_000)],
    },
    "Thursday-15-02-2018": {
        "filename": "Thursday-15-02-2018_TrafficForML_CICFlowMeter.csv",
        "out_name": "Thursday-15-02-2018_DoS_subset.csv",
        "slices": [(0.0, 22_000_000), (0.50, 8_000_000), (0.80, 8_000_000)],
    },
    "Wednesday-21-02-2018": {
        "filename": "Wednesday-21-02-2018_TrafficForML_CICFlowMeter.csv",
        "out_name": "Wednesday-21-02-2018_DDoS_subset.csv",
        "slices": [(0.0, 10_000_000), (0.50, 10_000_000), (0.85, 10_000_000)],
    },
}


def fetch_range(client: httpx.Client, url: str, start: int, end: int) -> bytes:
    resp = client.get(url, headers={"Range": f"bytes={start}-{end}"})
    resp.raise_for_status()
    return resp.content


def clean_slice_lines(raw: bytes, is_first_chunk: bool) -> List[bytes]:
    lines = raw.splitlines()
    if not lines:
        return []
    if not is_first_chunk:
        lines = lines[1:]  # drop partial first line
    lines = lines[:-1]  # drop partial last line
    return [ln for ln in lines if ln.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Download CSE-CIC-IDS2018 CSV subsets.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    parser.add_argument("--full", action="store_true", help="Download full CSVs instead of slices.")
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)

    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        for day, cfg in SOURCES.items():
            url = f"{BASE_S3}/{cfg['filename']}"
            head = client.head(url)
            head.raise_for_status()
            total_bytes = int(head.headers["content-length"])
            out_path = args.data_dir / cfg["out_name"]

            if args.full:
                full_path = args.data_dir / cfg["filename"]
                print(f"Downloading full {cfg['filename']} ({total_bytes / 1e6:.1f} MB)...")
                with client.stream("GET", url) as r, open(full_path, "wb") as fh:
                    for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                        fh.write(chunk)
                continue

            print(f"Fetching stratified slices for {day} -> {out_path.name}...")
            all_lines: List[bytes] = []
            header_line: bytes | None = None
            slices: List[Tuple[float, int]] = cfg["slices"]
            for idx, (frac, length) in enumerate(slices):
                start = int(total_bytes * frac)
                end = min(total_bytes - 1, start + length)
                raw = fetch_range(client, url, start, end)
                lines = clean_slice_lines(raw, is_first_chunk=(idx == 0 and start == 0))
                if idx == 0 and start == 0 and lines:
                    header_line = lines[0]
                    all_lines.extend(lines[1:])
                else:
                    all_lines.extend(lines)
                print(f"  slice @{frac:.2f}: +{len(lines)} lines")

            if header_line is None:
                raise RuntimeError(f"Missing CSV header for {day}")

            with open(out_path, "wb") as fh:
                fh.write(header_line + b"\n")
                for ln in all_lines:
                    fh.write(ln + b"\n")
            print(f"  Saved {len(all_lines)} rows to {out_path}")


if __name__ == "__main__":
    main()
