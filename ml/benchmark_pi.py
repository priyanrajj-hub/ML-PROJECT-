"""
Edge Benchmark Script (benchmark_pi.py) for Raspberry Pi 4 Gateway.

Measures per-window cascade inference latency (p50, p95, p99, mean, max),
CPU utilization (%), process RSS memory (MB), and CPU temperature
(using `vcgencmd measure_temp` on Raspberry Pi, falling back cleanly to
Linux thermal sysfs or clearly flagged host telemetry on non-Pi machines).
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import psutil


def read_cpu_temperature() -> Dict[str, object]:
    """Read CPU temperature via vcgencmd (Raspberry Pi) or Linux thermal zone."""
    vcgen = shutil.which("vcgencmd")
    if vcgen:
        try:
            out = subprocess.check_output([vcgen, "measure_temp"], text=True, timeout=2).strip()
            # Format: temp=48.2'C
            val = float(out.split("=")[1].split("'")[0])
            return {"celsius": round(val, 2), "source": "vcgencmd"}
        except Exception:
            pass

    for tz in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        try:
            raw = int(tz.read_text().strip())
            return {"celsius": round(raw / 1000.0, 2), "source": str(tz)}
        except Exception:
            continue

    return {"celsius": None, "source": "unavailable (non-Pi host without thermal sysfs)"}


def run_benchmark(
    model_path: Path,
    samples_path: Path,
    output_path: Path,
    duration_sec: float = 15.0,
    window_rate_hz: float = 20.0,
) -> dict:
    model = joblib.load(model_path)
    with open(samples_path) as f:
        samples = json.load(f)

    feature_names = model.feature_names
    X_pool = np.array(
        [[s["features"][fn] for fn in feature_names] for s in samples],
        dtype=np.float32,
    )

    proc = psutil.Process()
    proc.cpu_percent(interval=None)

    latencies_ms: List[float] = []
    cpu_samples: List[float] = []
    mem_samples_mb: List[float] = []
    temp_samples_c: List[float] = []
    timeline: List[dict] = []

    start_ts = time.perf_counter()
    next_telemetry_ts = start_ts
    idx = 0
    sleep_interval = 1.0 / window_rate_hz if window_rate_hz > 0 else 0.0

    # Warm-up
    for _ in range(10):
        model.predict_single(X_pool[0])

    while True:
        now = time.perf_counter()
        elapsed = now - start_ts
        if elapsed >= duration_sec:
            break

        x_vec = X_pool[idx % len(X_pool)]
        idx += 1

        t0 = time.perf_counter_ns()
        model.predict_single(x_vec)
        t1 = time.perf_counter_ns()
        lat_ms = (t1 - t0) / 1e6
        latencies_ms.append(lat_ms)

        if now >= next_telemetry_ts:
            cpu_pct = proc.cpu_percent(interval=None)
            sys_cpu = psutil.cpu_percent(interval=None)
            rss_mb = proc.memory_info().rss / (1024 * 1024)
            temp_info = read_cpu_temperature()

            cpu_samples.append(sys_cpu)
            mem_samples_mb.append(rss_mb)
            if temp_info["celsius"] is not None:
                temp_samples_c.append(float(temp_info["celsius"]))

            timeline.append(
                {
                    "elapsed_sec": round(elapsed, 1),
                    "latency_ms": round(lat_ms, 3),
                    "process_cpu_pct": round(cpu_pct, 2),
                    "system_cpu_pct": round(sys_cpu, 2),
                    "rss_memory_mb": round(rss_mb, 2),
                    "temp_c": temp_info["celsius"],
                }
            )
            next_telemetry_ts = now + max(0.5, duration_sec / 30.0)

        if sleep_interval > 0:
            time.sleep(min(sleep_interval, 0.02))

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    temp_latest = read_cpu_temperature()

    result = {
        "host_info": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": psutil.cpu_count(logical=True),
            "is_raspberry_pi": "arm" in platform.machine().lower() or "aarch64" in platform.machine().lower(),
            "temperature_source": temp_latest["source"],
        },
        "benchmark_config": {
            "duration_sec": float(duration_sec),
            "recommended_pi_soak_sec": 3600,
            "windows_processed": int(len(lat_arr)),
            "window_size_seconds": 5,
        },
        "latency_ms": {
            "p50": round(float(np.percentile(lat_arr, 50)), 3),
            "p95": round(float(np.percentile(lat_arr, 95)), 3),
            "p99": round(float(np.percentile(lat_arr, 99)), 3),
            "mean": round(float(np.mean(lat_arr)), 3),
            "max": round(float(np.max(lat_arr)), 3),
        },
        "resources": {
            "avg_system_cpu_pct": round(float(np.mean(cpu_samples)) if cpu_samples else 0.0, 2),
            "peak_rss_memory_mb": round(float(np.max(mem_samples_mb)) if mem_samples_mb else 0.0, 2),
            "avg_rss_memory_mb": round(float(np.mean(mem_samples_mb)) if mem_samples_mb else 0.0, 2),
            "temp_min_c": round(float(np.min(temp_samples_c)), 2) if temp_samples_c else None,
            "temp_max_c": round(float(np.max(temp_samples_c)), 2) if temp_samples_c else None,
        },
        "raspberry_pi_4_reference_budget": {
            "target_window_budget_ms": 5000.0,
            "ram_total_mb": 4096,
            "thermal_throttle_c": 80.0,
            "note": "Measured on host; run `python ml/benchmark_pi.py --duration 3600` directly on Raspberry Pi 4 for 60-min vcgencmd thermal soak.",
        },
        "timeline": timeline,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(result, f, indent=2)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Cascade IDS edge performance.")
    parser.add_argument("--duration", type=float, default=12.0, help="Benchmark duration in seconds (3600 for 60-min Pi soak).")
    parser.add_argument("--rate-hz", type=float, default=50.0, help="Simulated window throughput rate.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "cascade_model.joblib",
    )
    parser.add_argument(
        "--samples",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "replay_samples.json",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "edge_benchmark.json",
    )
    args = parser.parse_args()
    res = run_benchmark(args.model, args.samples, args.out, duration_sec=args.duration, window_rate_hz=args.rate_hz)
    print(json.dumps({k: v for k, v in res.items() if k != "timeline"}, indent=2))


if __name__ == "__main__":
    main()
