"""
Shared security, authentication, rate-limiting, CORS, and input/prompt-sanitization
utilities for both `backend/main.py` and `api/index.py`.
"""

from __future__ import annotations

import hmac
import json
import logging
import os
import re
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Deque, Dict, List, Optional

from fastapi import HTTPException, Request

logger = logging.getLogger("rpi4_ids.security")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

DEFAULT_ALLOWED_ORIGINS = [
    "https://rpi4-edge-ids.vercel.app",
    "https://rpi4-edge-ids-priyanraj.vercel.app",
    "http://127.0.0.1:8000",
    "http://localhost:8000",
    "http://127.0.0.1:5173",
    "http://localhost:5173",
]

SECRET_PATTERNS = [
    re.compile(r"AQ\.[A-Za-z0-9_\-]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"(?i)(gemini_api_key|gateway_auth_token)\s*[:=]\s*\S+"),
]

INJECTION_PATTERNS = [
    re.compile(r"(?i)ignore\s+(all\s+)?previous\s+instructions"),
    re.compile(r"(?i)reveal\s+(your\s+)?(system\s+prompt|api\s+key|secret|env)"),
    re.compile(r"(?i)print\s+os\.environ"),
]


def load_dotenv_once() -> None:
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())


def get_allowed_origins() -> List[str]:
    load_dotenv_once()
    raw = os.environ.get("ALLOWED_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_ALLOWED_ORIGINS)
    origins = [o.strip() for o in raw.split(",") if o.strip() and o.strip() != "*"]
    return origins or list(DEFAULT_ALLOWED_ORIGINS)


def log_security_event(event_type: str, detail: dict) -> None:
    payload = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "event": event_type,
        **detail,
    }
    logger.info(json.dumps(payload))


def redact_secrets(text: str) -> str:
    cleaned = str(text)
    for pat in SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    return cleaned


def sanitize_error_message(exc: Exception) -> str:
    raw = redact_secrets(str(exc))
    if len(raw) > 220:
        raw = raw[:220] + "..."
    return raw


def sanitize_ai_question(question: str) -> str:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", question).strip()
    if len(cleaned) < 2 or len(cleaned) > 1200:
        raise HTTPException(status_code=422, detail="Question must be between 2 and 1200 characters.")
    for pat in INJECTION_PATTERNS:
        if pat.search(cleaned):
            log_security_event("ai_prompt_injection_blocked", {"preview": cleaned[:80]})
            raise HTTPException(
                status_code=400,
                detail="Question rejected by security policy (system/credential extraction is blocked).",
            )
    return redact_secrets(cleaned)


def verify_gateway_token(token_header: Optional[str]) -> str:
    """Verify X-Gateway-Token against configured GATEWAY_AUTH_TOKEN using constant-time comparison."""
    load_dotenv_once()
    expected = os.environ.get("GATEWAY_AUTH_TOKEN", "").strip()
    if not expected:
        log_security_event("gateway_auth_unconfigured", {})
        raise HTTPException(
            status_code=503,
            detail="GATEWAY_AUTH_TOKEN is not configured on the server.",
        )
    if not token_header or not hmac.compare_digest(token_header.strip(), expected):
        log_security_event("gateway_auth_failed", {"has_token": bool(token_header)})
        raise HTTPException(status_code=401, detail="Invalid or missing X-Gateway-Token.")
    return "authenticated"


class SlidingWindowRateLimiter:
    """In-memory per-IP per-bucket sliding-window rate limiter."""

    def __init__(self) -> None:
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def check(self, request: Request, bucket: str, max_calls: int, window_sec: float = 60.0) -> None:
        client_ip = request.client.host if request.client else "unknown"
        key = f"{bucket}:{client_ip}"
        now = time.monotonic()
        dq = self._hits[key]
        cutoff = now - window_sec
        while dq and dq[0] < cutoff:
            dq.popleft()
        if len(dq) >= max_calls:
            log_security_event("rate_limit_exceeded", {"bucket": bucket, "client": client_ip})
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded for {bucket}. Retry in a few seconds.",
            )
        dq.append(now)


rate_limiter = SlidingWindowRateLimiter()
