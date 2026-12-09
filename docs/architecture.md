# System Architecture & Data Flow

This document details how traffic flows from a physical Raspberry Pi 4 gateway to the FastAPI security backend and the React SOC dashboard, strictly isolating **Simulation Mode** from **Live Raspberry Pi Mode**.

## End-to-End Architecture

```text
+-------------------------------------------------------------------------+
|                       RASPBERRY PI 4 EDGE GATEWAY                       |
|  eth0 -> AF_PACKET Raw Socket (zero payload reads; header-only)         |
|       -> ml/flow_tracker.py (IPv4, IPv6, 802.1Q/QinQ VLAN, Fragments)   |
|       -> Bidirectional 5-Tuple Flow Table (max_flows=4096, Welford O(1))|
|       -> Stage 1: RandomForestClassifier (120 trees, balanced weights)  |
|       -> Stage 2: IsolationForest (150 trees, Benign-only, log1p+Robust)|
|       -> C++17 (-O3) / Rust LTO C-ABI FFI (~0.03-0.06 ms/flow)          |
|       -> Circular Retry Buffer (500 events) + HTTPS + X-Gateway-Token   |
+------------------------------------+------------------------------------+
                                     |
          POST /api/gateway/ingest   |   POST /api/gateway/heartbeat
          (Authenticated HMAC Token) v
+-------------------------------------------------------------------------+
|                         FASTAPI SECURITY BACKEND                        |
|  api/security.py      : Explicit CORS, rate limits, 128 KB cap,         |
|                         prompt-injection filter, secret redaction       |
|  api/gateway_hub.py   : Live event store, gateway health state,         |
|                         live PSI drift calculation                      |
|  backend/main.py      : Local ASGI server + WebSocket /ws/live          |
|  api/index.py         : Vercel Serverless entry + pure-Python fallback  |
+------------------------------------+------------------------------------+
                                     |
          WebSocket /ws/live         |   GET /api/gateway/status (poll)
                                     v
+-------------------------------------------------------------------------+
|                           REACT SOC DASHBOARD                           |
|  [LIVE RASPBERRY PI MODE]          [SIMULATION MODE]                    |
|  - Real hardware/capture telemetry - Held-out CSE-CIC-IDS2018 replay    |
|  - Live PSI feature drift          - Target FPR sensitivity slider      |
|  - Offline displays explicit N/A   - Clearly badged NOT LIVE TRAFFIC    |
+-------------------------------------------------------------------------+
```

## Implemented vs. Hardware-Validated Boundary

| Component | Status | Notes |
|---|---|---|
| Raw Ethernet + VLAN + IPv6/IPv4 parser (`ml/flow_tracker.py`) | Implemented & Tested | Verified with synthetic malformed/fuzzed frames in `tests/test_flow_tracker.py` |
| Authenticated ingest + WebSocket hub (`api/gateway_hub.py`) | Implemented & Tested | Verified in `tests/test_backend_security.py` and `pi_gateway_live.py --self-test` |
| Two-stage C++17 / Rust / Python inference | Implemented & Tested | Exact `< 1e-4` probability & score parity vs scikit-learn |
| Physical 60-minute Raspberry Pi 4 thermal soak | Pending Hardware | Host VM benchmark cannot read BCM2711 `vcgencmd`; run `ml/benchmark_pi.py` on Pi 4 |
