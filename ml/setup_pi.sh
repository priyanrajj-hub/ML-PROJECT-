#!/usr/bin/env bash
# Setup script for Raspberry Pi 4 (Raspberry Pi OS 64-bit / Ubuntu ARM64)
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[1/4] Creating Python virtual environment in ml/.venv..."
python3 -m venv ml/.venv
ml/.venv/bin/pip install --upgrade pip
ml/.venv/bin/pip install -r ml/requirements.txt

echo "[2/4] Compiling native ARM64 C++17 (-O3) cascade engine (if g++ is installed)..."
if command -v g++ >/dev/null 2>&1; then
  make -C engine/cpp
  cp engine/cpp/libcascade_fast.so api/bundle/libcascade_fast.so
  echo "  -> Built engine/cpp/libcascade_fast.so for $(uname -m)"
else
  echo "  -> g++ not found; install with: sudo apt-get install -y g++"
fi

echo "[3/4] Optional Rust (--release) build (if cargo is installed)..."
if command -v cargo >/dev/null 2>&1; then
  (cd engine/rust && cargo build --release)
else
  echo "  -> cargo not found (optional; C++17 or Python fallback will be used)"
fi

echo "[4/4] Running offline Raspberry Pi gateway pipeline self-test..."
ml/.venv/bin/python ml/pi_gateway_live.py --self-test

echo "Setup complete!"
echo "  - Run live gateway packet monitor: sudo ml/.venv/bin/python ml/pi_gateway_live.py --iface eth0"
echo "  - Run 60-minute thermal soak:      ml/.venv/bin/python ml/benchmark_pi.py --duration 3600"
echo "  - Launch dashboard backend:        ml/.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000"
