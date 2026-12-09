# Performance & Hardware Benchmarking Methodology

## Benchmark Separation Rules

- **Host VM / Serverless Measurements (`edge_benchmark.json`, `/api/benchmark/run`)**: Measure per-window model inference latency (`p50`, `p95`, `p99`), memory RSS, and process CPU% on the host executing the API. On serverless containers or VMs without hardware thermal sysfs, CPU temperature is explicitly reported as `null` (`N/A`) rather than fabricated.
- **Physical Raspberry Pi 4 Hardware Benchmark (`ml/benchmark_pi.py`)**: Required for fanless ARM64 Cortex-A72 thermal validation via `vcgencmd measure_temp`.

## Pipeline Stage Latency Breakdown

End-to-end window detection cost consists of:
1. **Packet Capture + Header Decode** (`AF_PACKET` + `parse_ethernet_frame`): zero payload copy.
2. **Flow Tracking + Welford Feature Update** (`BidirectionalFlowTracker`): O(1) per packet (`max_flows=4096`).
3. **Model Inference (`CascadeIDS`)**:
   - **C++17 (`-O3`) Flat-Tree Engine**: `~0.03–0.06 ms` per flow (`>15,000` windows/sec, measured in `pi_gateway_live.py --self-test` and `/api/benchmark/run`).
   - **Rust (`--release` LTO) Kernel**: `engine/rust` (`cargo test --release`).
   - **Pure-Python Fallback**: `~0.27 ms` per flow.

## Physical Raspberry Pi 4 60-Minute Thermal Soak Procedure

Execute the following directly on a Raspberry Pi 4 Model B (ARM64) before claiming thermal stability:

```bash
# Run a full 3600-second sustained inference & telemetry soak
ml/.venv/bin/python ml/benchmark_pi.py --duration 3600

# Verify vcgencmd temperature remained < 80°C and p99 latency << 5000 ms budget
cat ml/outputs/edge_benchmark.json
```
