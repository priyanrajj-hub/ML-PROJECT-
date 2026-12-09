# Raspberry Pi 4 Edge Network Intrusion Detection (Two-Stage ML Cascade)

A complete, working **Zeroth Review** demonstration of a privacy-preserving, local-first **Network Intrusion Detection System (IDS)** designed for a **Raspberry Pi 4 gateway**.

It detects both **known attacks** (`DoS`, `DDoS`, `BruteForce`) and **novel / zero-day attacks** (`Unknown anomaly`) using a two-stage machine learning cascade, backed by real **CSE-CIC-IDS2018** data, rigorous chronological & Leave-One-Attack-Out (LOAO) evaluation, an edge inference benchmark script, a FastAPI backend, and a live SOC dashboard.

---

## Architecture Pipeline

1. **Capture (5s Window / Flow Behavioural Summary)** — Monitors gateway traffic without payload inspection.
2. **Behavioural Feature Extraction (18 Features)** — Extracts packet/byte counts, rates, packet size stats, flow duration, inter-arrival times, and TCP flag counts. Zero payload, zero IP addresses, zero identifier ports, and zero timestamps are passed to the models.
3. **Stage 1 — Supervised Classifier (`RandomForestClassifier`)** — Trained with `class_weight="balanced"` on the chronological training split to classify `Benign`, `DoS`, `DDoS`, and `BruteForce`.
4. **Stage 2 — Unsupervised Anomaly Scorer (`IsolationForest`)** — Fitted **exclusively on Benign Train** traffic (with `log1p` + `RobustScaler` fitted on Benign Train only). Any window labelled `Benign` by Stage 1 is scored; if its anomaly score exceeds the threshold `τ` calibrated at a configurable percentile (default `99th percentile` = `1%` target FPR) on a **held-out Benign Validation** set, it is flagged as `"Unknown anomaly"`.
5. **Alert + Edge Dashboard** — Emits `"Known: <class>"`, `"Unknown anomaly"`, or `"Benign"` to the live FastAPI + React dashboard.

---

## Documented 18 Behavioural Features

| # | Feature Name | Category | Unit |
|---|---|---|---|
| 1 | `Flow Duration` | Duration & Rates | µs |
| 2 | `Tot Fwd Pkts` | Volume & Counts | pkts |
| 3 | `Tot Bwd Pkts` | Volume & Counts | pkts |
| 4 | `TotLen Fwd Pkts` | Volume & Counts | bytes |
| 5 | `TotLen Bwd Pkts` | Volume & Counts | bytes |
| 6 | `Fwd Pkt Len Mean` | Packet Sizes | bytes |
| 7 | `Bwd Pkt Len Mean` | Packet Sizes | bytes |
| 8 | `Pkt Len Mean` | Packet Sizes | bytes |
| 9 | `Pkt Len Std` | Packet Sizes | bytes |
| 10 | `Flow Byts/s` | Duration & Rates | B/s |
| 11 | `Flow Pkts/s` | Duration & Rates | pkts/s |
| 12 | `Flow IAT Mean` | Inter-Arrival Time | µs |
| 13 | `Flow IAT Std` | Inter-Arrival Time | µs |
| 14 | `Flow IAT Max` | Inter-Arrival Time | µs |
| 15 | `FIN Flag Cnt` | TCP Flags | count |
| 16 | `SYN Flag Cnt` | TCP Flags | count |
| 17 | `RST Flag Cnt` | TCP Flags | count |
| 18 | `ACK Flag Cnt` | TCP Flags | count |

**Explicitly Dropped / Excluded from Model Features (`X`)**:
`Flow ID`, `Src IP`, `Dst IP`, `Src Port`, `Dst Port`, `Protocol`, and `Timestamp` (`Timestamp` is retained solely for chronological train/val/test splitting).

---

## Sensible Assumptions (Zeroth Review Scope)

1. **CSE-CIC-IDS2018 Subset & Auto-Loading**: `ml/fetch_cse_cic_ids2018.py` fetches time-spanning slices from the official CSE-CIC-IDS2018 S3 mirror (`Wednesday-14-02-2018` BruteForce, `Thursday-15-02-2018` DoS, `Wednesday-21-02-2018` DDoS — identical schema to Kaggle `solarmainframe/ids-intrusion-csv`). Dropping full Kaggle CSV files into `ml/data/` works out-of-the-box via `ml/loader.py`.
2. **12-Hour Timestamp Normalization**: CSE-CIC-IDS2018 CSVs record `Timestamp` in 12-hour format without an AM/PM indicator (`08:00–12:59` morning, `01:00–07:59` afternoon). `ml/loader.py` shifts hours `< 8` by `+12 hours` so chronological sorting reflects true capture time.
3. **Per-Campaign Chronological Split**: Because different attack families were captured on separate days (Feb 14, Feb 15, Feb 21), a single global timestamp cutoff would place entire attack classes only in Train or only in Test. Instead, `chronological_split()` sorts each `(SourceFile, Label)` chronologically and splits earlier `60%` Benign → Train, next `15%` Benign → Benign Validation (for IF threshold calibration), latest `25%` Benign → Test, and earlier `75%` / latest `25%` for each attack campaign. No resampling is performed before splitting.
4. **5-Second Window Mapping**: Public CSE-CIC-IDS2018 ML CSVs omit `Src IP` and provide pre-extracted flow records. Each record's 18 behavioural features serve as the gateway window vector, and **False Alarms / Hour** is reported assuming 5-second non-overlapping windows (`720 windows/hour × Benign FPR`).
5. **Heavy-Tail Scaling for Stage 2**: Network byte/packet rates span 8+ orders of magnitude. Applying `log1p` + `RobustScaler` fitted strictly on Benign Train prevents extreme benign outliers from masking structural anomalies in Isolation Forest.
6. **Edge Benchmark Hardware**: `ml/benchmark_pi.py` supports `vcgencmd measure_temp` on Raspberry Pi OS and falls back cleanly to Linux thermal sysfs (or flags unavailability on non-Pi VMs). To run the full 60-minute Raspberry Pi 4 thermal soak, execute `ml/.venv/bin/python ml/benchmark_pi.py --duration 3600` directly on the Pi.

---

## Project Structure

```text
ML-PROJECT-/
├── ml/
│   ├── data/                      # CSE-CIC-IDS2018 CSVs
│   ├── outputs/                   # Trained models (.joblib) + JSON evaluation reports
│   ├── feature_config.py          # 18 behavioural feature definitions & column aliases
│   ├── loader.py                  # Auto-detecting CSV loader, cleaner, label mapper
│   ├── cascade.py                 # Chronological split, CascadeIDS, ThresholdRuleBaseline
│   ├── experiments.py             # Time-split eval, LOAO eval, model & replay export
│   ├── benchmark_pi.py            # Per-window latency (p50/p95/p99), CPU, RAM, temp
│   └── fetch_cse_cic_ids2018.py   # Stratified downloader for CSE-CIC-IDS2018 CSVs
├── backend/
│   └── main.py                    # FastAPI inference, LOAO zero-day replay & static SPA server
└── frontend/
    └── src/                       # React + TypeScript + Tailwind + Recharts SOC Dashboard
```

---

## Quickstart

### 1. Run ML Training, LOAO Experiments & Benchmark
```bash
ml/.venv/bin/python ml/experiments.py
ml/.venv/bin/python ml/benchmark_pi.py --duration 15
```

### 2. Build Frontend & Launch Full-Stack Demo (Single Server)
```bash
cd frontend && npm install && npm run build && cd ..
ml/.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser!
