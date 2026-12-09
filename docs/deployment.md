# Deployment & Hardware Gateway Integration Guide

## 1. Environment Variables (`.env` — never committed)

```bash
GEMINI_API_KEY="your-google-gemini-key"
GEMINI_MODEL="gemini-3.5-flash-lite"
GATEWAY_AUTH_TOKEN="strong-random-gateway-token"
ALLOWED_ORIGINS="https://rpi4-edge-ids.vercel.app,http://127.0.0.1:8000"
```

## 2. Local / LAN FastAPI Server + SOC Dashboard

```bash
cd frontend && npm ci && npm run build && cd ..
make -C engine/cpp && cp engine/cpp/libcascade_fast.so api/bundle/libcascade_fast.so
set -a && . ./.env && set +a
ml/.venv/bin/uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

## 3. Raspberry Pi 4 Hardware Setup (ARM64 OS)

```bash
bash ml/setup_pi.sh

# Self-test packet parser + native C++17 inference + authenticated HTTP ingest:
export GATEWAY_AUTH_TOKEN="strong-random-gateway-token"
ml/.venv/bin/python ml/pi_gateway_live.py --self-test --backend-url http://<SERVER_IP>:8000

# Live promiscuous capture on bridge/LAN interface (requires CAP_NET_RAW / sudo):
sudo -E ml/.venv/bin/python ml/pi_gateway_live.py \
  --iface eth0 \
  --lan-cidrs "192.168.0.0/16,10.0.0.0/8,172.16.0.0/12,fd00::/8" \
  --backend-url https://rpi4-edge-ids.vercel.app \
  --log-jsonl ml/outputs/pi_live_alerts.jsonl
```

## 4. Vercel Serverless Deployment

Vercel serves `frontend/dist` and `api/index.py` (with `api/bundle/cascade_trees.json.gz`, `api/bundle/*.json`, and Pure-Python tree walker). Note that Vercel Serverless Functions are stateless HTTP endpoints, so `GET /api/gateway/status` provides polling telemetry on Vercel while `backend/main.py` additionally supports persistent WebSocket `/ws/live` connections.
