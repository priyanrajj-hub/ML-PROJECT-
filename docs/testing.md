# Automated Testing & Verification Strategy

## Test Suite (`tests/`)

| File | Coverage Scope |
|---|---|
| `tests/test_flow_tracker.py` | IPv4/TCP/UDP, IPv6/UDP, single & QinQ 802.1Q VLAN parsing, IPv4 fragment detection, 120-packet malformed fuzzing, `ipaddress` CIDR checks, bidirectional 5-tuple 18-feature parity, `max_flows` capacity eviction |
| `tests/test_ml_integrity.py` | Zero IP/port/timestamp identifier leakage in `FEATURE_NAMES`, chronological train->val->test monotonic ordering, `time_split_results.json` (`mcc`, `balanced_accuracy`, CIs, baselines, sensitivity, footprint), `loao_results.json` (6 detectors), `drift_baseline.json` (18-feature PSI) |
| `tests/test_native_parity.py` | C++17 (`-O3`) and Pure-Python exact flat-tree parity vs `scikit-learn` (`< 1e-4` probability & IF anomaly score delta) |
| `tests/test_backend_security.py` | CORS allowlist rejection/acceptance, `X-Gateway-Token` HMAC enforcement (`401`/`200`), simulation-vs-live separation, prompt-injection `400` block, 128 KB HTTP `413` enforcement, WebSocket `/ws/live` snapshot delivery across both `api/index.py` and `backend/main.py` |

## Commands

```bash
# 1. Run full pytest suite (PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 prevents ROS system plugin interference)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ml/.venv/bin/pytest -v tests/

# 2. Run Pi gateway packet-parser -> native engine self-test
python3 ml/pi_gateway_live.py --self-test --engine native

# 3. Compile & verify C++17 & Rust engines + React frontend production build
make -C engine/cpp
cd engine/rust && cargo test --release && cd ../..
cd frontend && npm ci && npm run build && cd ..
```
