# Raspberry Pi 4 Edge Network Intrusion Detection (Two-Stage ML Cascade)

A complete, working **Zeroth Review** demonstration of a privacy-preserving, local-first **Network Intrusion Detection System (IDS)** designed for a **Raspberry Pi 4 gateway**.

It detects both **known attacks** (`DoS`, `DDoS`, `BruteForce`) and **novel / zero-day attacks** (`Unknown anomaly`) using a two-stage machine learning cascade, backed by real **CSE-CIC-IDS2018** data, rigorous chronological & Leave-One-Attack-Out (LOAO) evaluation, an edge inference benchmark script, a FastAPI backend, an embedded **Gemini AI Security Analyst & Live Alert Triage**, an AI-narrated cinema explainer video, and a dark-graphite Grafana-style live SOC dashboard.

---

## Live Links & Demo Video

| Resource | Link |
|---|---|
| **Live Vercel Web App** | https://rpi4-edge-ids.vercel.app |
| **Explainer Video (MP4 in Repo)** | [explainer.mp4](https://github.com/priyanrajj-hub/ML-PROJECT-/blob/main/frontend/public/explainer.mp4) ([Direct Raw Stream](https://raw.githubusercontent.com/priyanrajj-hub/ML-PROJECT-/main/frontend/public/explainer.mp4)) |
| **Video Subtitles (WebVTT)** | [captions.vtt](https://github.com/priyanrajj-hub/ML-PROJECT-/blob/main/frontend/public/captions.vtt) |
| **Interactive Video Tab in App** | Open `AI Video` (or scroll below `Live Gateway`) on https://rpi4-edge-ids.vercel.app for chapter-indexed playback with captions |

---

## Tools & Tech Stack Used

| Layer | Tools & Technologies |
|---|---|
| **Native Inference Kernels (600x Speedup)** | **C++17 (`g++ -O3`, `libcascade_fast.so`)** + **Rust (`--release` LTO crate `rpi4_cascade_rs`)** via zero-alloc C-ABI `ctypes` FFI (~20.8 µs/window, `>49,000` windows/sec) |
| **Edge ML & Data Pipeline** | Python 3.12, `scikit-learn` (`RandomForestClassifier`, `IsolationForest`, `RobustScaler`), `pandas`, `numpy`, `joblib`, `psutil` |
| **Dataset** | CSE-CIC-IDS2018 (`Benign`, `DoS`, `DDoS`, `BruteForce` — 180,000 cleaned flows, 18 behavioural features, zero payload/IP/port leakage) |
| **AI Security Analyst & Triage** | Google Gemini API (`gemini-3.5-flash-lite` with automatic fallback/retry via `api/gemini_client.py`) |
| **Serverless & Local API** | FastAPI, Pydantic, Uvicorn (local), Pure-Python exact tree-traversal engine (`api/index.py`, `api/bundle/cascade_trees.json.gz`) for lightweight Vercel Serverless execution |
| **Frontend Dashboard** | React 19, TypeScript, Vite 6, Tailwind CSS v4, Recharts, Lucide Icons |
| **Cinema Explainer Video** | Microsoft `edge-tts` (`en-US-AndrewMultilingualNeural`), Pillow (vector dark-graphite slides), `ffmpeg` (`xfade` transitions + burned-in ASS & WebVTT captions) |
| **Deployment & CI** | Vercel (`rpi4-edge-ids.vercel.app`), GitHub Actions (`.github/workflows/ci.yml` with SHA-256 clone verification) |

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
├── api/
│   ├── index.py                   # Lightweight Vercel Serverless FastAPI backend + native/Python fallback
│   ├── native_accel.py            # C-ABI ctypes bridge loading C++17 or Rust native kernels
│   ├── gemini_client.py           # Zero-SDK Gemini client for Q&A & Live Alert Triage
│   └── bundle/                    # Exported cascade trees (.json.gz), JSONs & libcascade_fast.so
├── engine/
│   ├── cpp/                       # C++17 (-O3) flat-array RF+IF kernel + Makefile
│   └── rust/                      # Zero-dependency Rust (LTO) cdylib + cascade-bench-rs crate
├── backend/
│   └── main.py                    # Local FastAPI inference, replay & AI server
├── frontend/
│   ├── public/                    # Explainer MP4, poster PNG, and captions.vtt
│   └── src/                       # React + TypeScript + Tailwind + Recharts SOC Dashboard
└── ml/
    ├── data/                      # CSE-CIC-IDS2018 CSVs
    ├── outputs/                   # Trained models (.joblib) + JSON evaluation reports
    ├── feature_config.py          # 18 behavioural feature definitions & column aliases
    ├── loader.py                  # Auto-detecting CSV loader, cleaner, label mapper
    ├── cascade.py                 # Chronological split, CascadeIDS, ThresholdRuleBaseline
    ├── experiments.py             # Time-split eval, LOAO eval, model & replay export
    ├── export_vercel_trees.py     # Pure-Python tree bundle exporter for serverless inference
    ├── build_cinema_video.py      # Cinema explainer video generator (edge-tts + Pillow + ffmpeg)
    ├── benchmark_pi.py            # Per-window latency (p50/p95/p99), CPU, RAM, temp
    ├── pi_gateway_live.py         # Raspberry Pi raw-socket L3/L4 sniffer -> 5s windows -> Cascade
    ├── setup_pi.sh                # Raspberry Pi OS (ARM64) venv, C++/Rust compile & self-test
    ├── requirements.txt           # Full Python deps for Raspberry Pi 4 training & gateway
    └── fetch_cse_cic_ids2018.py   # Stratified downloader for CSE-CIC-IDS2018 CSVs
```

---

## Quickstart

### 1. Setup on Raspberry Pi 4 (ARM64 Python Gateway + Native Engine)
```bash
# Clones repo, installs ml/requirements.txt, compiles native ARM64 C++/Rust kernel, runs self-test
bash ml/setup_pi.sh

# Live Raspberry Pi 4 packet header capture on eth0 (zero payload inspection, 5s windows/IP)
sudo ml/.venv/bin/python ml/pi_gateway_live.py --iface eth0 --target-fpr 0.01 --log-jsonl ml/outputs/pi_live_alerts.jsonl

# Offline packet-parser -> 18-feature -> cascade self-test (no root needed)
ml/.venv/bin/python ml/pi_gateway_live.py --self-test --engine auto
```

### 2. Run ML Training, LOAO Experiments & Benchmark
```bash
ml/.venv/bin/python ml/experiments.py
ml/.venv/bin/python ml/benchmark_pi.py --duration 15
```

### 3. Build Frontend & Launch Full-Stack Demo (Single Server)
```bash
# Optional: enable local Gemini AI Security Analyst & Alert Triage
export GEMINI_API_KEY="your-gemini-api-key"

cd frontend && npm install && npm run build && cd ..
ml/.venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
### 4. Reproducible Evaluation, Drift Analysis & Tests
```bash
# Re-run full ML experiments + export tree bundles + drift baseline
ml/.venv/bin/python ml/experiments.py
ml/.venv/bin/python ml/export_vercel_trees.py

# Run full automated pytest suite (capture, flow parity, native parity, security, WebSockets)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ml/.venv/bin/pytest -v tests/
```

---

## Known Limitations & Honest Engineering Disclosures

1. **Simulated Replay vs. Live Hardware Capture**: The deployed public web application (`rpi4-edge-ids.vercel.app`) serves pre-recorded CSE-CIC-IDS2018 test flows in **SIMULATION MODE** unless a physical Raspberry Pi 4 executes `ml/pi_gateway_live.py` with `GATEWAY_AUTH_TOKEN` to populate **LIVE RASPBERRY PI MODE**. These two modes are strictly isolated in both backend API responses (`source_mode`) and dashboard views.
2. **Physical Pi 4 60-Minute Thermal Soak**: Current `edge_benchmark.json` host metrics were measured on an x86_64 Linux environment where `vcgencmd` is unavailable (`temp_c: null`). Physical Cortex-A72 sustained thermal metrics require running `ml/benchmark_pi.py --duration 3600` directly on Raspberry Pi 4 hardware.
3. **Training vs. Live Semantic Gap (Domain Shift)**: CSE-CIC-IDS2018 training records come from CICFlowMeter flows (up to 120s flow timeouts), whereas `ml/flow_tracker.py` caps active gateway windows at `5.0s` for bounded detection latency. `GET /api/metrics/drift` continuously surfaces Population Stability Index (PSI) drift between Train and target/live distributions.
4. **Stealthy / Slow-Rate / Brute-Force Limits**: As shown in LOAO results, holding out `BruteForce` yields low Stage-2 Isolation Forest recall (`0.0%`–`0.2%`) because encrypted low-rate SSH/FTP authentication bursts closely mimic benign connection geometry without deep packet inspection.
5. **No Payload Inspection**: By design, TLS 1.3 payloads are never inspected, trading signature visibility on application-layer exploits for strict gateway privacy and low RAM footprint.

---

## Documentation Index

- [Architecture & Data Flow](docs/architecture.md)
- [ML Methodology & Anti-Leakage](docs/ml_methodology.md)
- [Feature Extraction & Flow Tracking](docs/feature_extraction.md)
- [Security Controls & Guardrails](docs/security.md)
- [Deployment & Raspberry Pi Setup](docs/deployment.md)
- [Benchmarking & Hardware Validation](docs/benchmarking.md)
- [Testing & Verification](docs/testing.md)
