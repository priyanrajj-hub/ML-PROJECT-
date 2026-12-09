# Security Architecture & Hardening

All security controls are shared between `backend/main.py` (local/LAN gateway ASGI server) and `api/index.py` (Vercel Serverless API) via `api/security.py` and `api/gemini_client.py`.

## Controls Implemented

1. **Explicit CORS Allowlist (`get_allowed_origins()`)**
   - Rejects wildcard `allow_origins=["*"]` with credentials. Only configured origins (`ALLOWED_ORIGINS` env var or verified `rpi4-edge-ids.vercel.app` + local loopback dev origins) receive CORS headers.
2. **Gateway Ingestion Authentication (`verify_gateway_token()`)**
   - `POST /api/gateway/ingest` and `POST /api/gateway/heartbeat` require `X-Gateway-Token` verified with constant-time `hmac.compare_digest` against server-side `GATEWAY_AUTH_TOKEN`. Unauthenticated requests fail closed with HTTP `401` (or `503` if unset).
3. **Rate Limiting (`SlidingWindowRateLimiter`)**
   - Per-IP sliding-window quotas protect `/api/ai/ask` (`25/min`), `/api/ai/alert` (`25/min`), `/api/benchmark/run` (`20/min`), `/api/predict` (`180/min`), and gateway ingestion routes. Excess load returns HTTP `429`.
4. **Payload Size & HTTP Security Headers Middleware**
   - Requests exceeding `131,072` bytes (`128 KB`) are rejected with HTTP `413`.
   - Responses attach `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
5. **Error Sanitization & Secret Redaction**
   - `redact_secrets()` and `sanitize_error_message()` strip tokens (`AQ.*`, `AIza*`, `GEMINI_API_KEY`, `GATEWAY_AUTH_TOKEN`) before HTTP responses or JSON security logs (`log_security_event()`). Unhandled exceptions never expose raw tracebacks.
6. **Gemini AI Prompt-Injection & Non-Fabrication Controls**
   - `sanitize_ai_question()` filters control characters and blocks system-prompt/secret extraction patterns with HTTP `400`.
   - `api/gemini_client.py` instructs Gemini never to invent packet observations or unseen metrics and validates alert severity/fields.
