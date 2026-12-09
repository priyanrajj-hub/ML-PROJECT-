"""
Live Raspberry Pi 4 Gateway Event Store, WebSocket Broadcaster, and Live PSI Drift Tracker.

Strictly separates real Raspberry Pi ingested events (`source_mode="live_gateway"`)
from pre-recorded dataset replay (`source_mode="simulation_replay"`).
Never fabricates telemetry when no Raspberry Pi gateway is connected.
"""

from __future__ import annotations

import asyncio
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional

from fastapi import WebSocket
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ml.drift import compute_psi_report  # noqa: E402


class GatewayIngestEvent(BaseModel):
    event_id: str = Field(..., min_length=3, max_length=120)
    gateway_id: str = Field(..., min_length=2, max_length=80)
    source_mode: str = Field(default="live_gateway")
    feature_schema_version: str = Field(default="1.0.0", max_length=24)
    timestamp: str = Field(..., min_length=4, max_length=64)
    src_ip: str = Field(..., min_length=2, max_length=64)
    dst_ip: str = Field(..., min_length=2, max_length=64)
    src_port: int = Field(default=0, ge=0, le=65535)
    dst_port: int = Field(default=0, ge=0, le=65535)
    protocol: str = Field(default="TCP", max_length=16)
    packet_count: int = Field(default=1, ge=1, le=10_000_000)
    fwd_packets: int = Field(default=1, ge=0)
    bwd_packets: int = Field(default=0, ge=0)
    severity: str = Field(default="LOW", max_length=16)
    capture_extract_ms: float = Field(default=0.0, ge=0.0)
    e2e_latency_ms: float = Field(default=0.0, ge=0.0)
    features: Dict[str, float]
    inference: Dict[str, Any]


class GatewayHeartbeat(BaseModel):
    gateway_id: str = Field(..., min_length=2, max_length=80)
    uptime_sec: float = Field(..., ge=0.0)
    capture_active: bool = True
    inference_engine: str = Field(default="Unknown", max_length=80)
    feature_schema_version: str = Field(default="1.0.0", max_length=24)
    cpu_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    rss_memory_mb: Optional[float] = Field(default=None, ge=0.0)
    temp_c: Optional[float] = None
    temp_source: str = Field(default="unavailable", max_length=120)
    capture_stats: Dict[str, int] = Field(default_factory=dict)
    buffered_events: int = Field(default=0, ge=0)


class LiveGatewayHub:
    """Thread-safe/async-compatible in-memory gateway telemetry hub."""

    def __init__(self, max_events: int = 120) -> None:
        self.events: Deque[dict] = deque(maxlen=max_events)
        self.gateways: Dict[str, dict] = {}
        self.sockets: List[WebSocket] = []
        self.total_ingested: int = 0
        self.total_attacks: int = 0

    def record_heartbeat(self, hb: GatewayHeartbeat) -> dict:
        rec = hb.model_dump()
        rec["last_seen_epoch"] = time.time()
        rec["last_seen_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.gateways[hb.gateway_id] = rec
        return rec

    def record_event(self, ev: GatewayIngestEvent) -> dict:
        payload = ev.model_dump()
        payload["source_mode"] = "live_gateway"
        payload["ingested_at_epoch"] = time.time()
        self.events.appendleft(payload)
        self.total_ingested += 1
        if payload.get("inference", {}).get("is_attack"):
            self.total_attacks += 1
        return payload

    def snapshot(self, feature_names: List[str], drift_baseline: Optional[dict] = None) -> dict:
        now = time.time()
        gw_list = []
        any_connected = False
        for gw in self.gateways.values():
            age_sec = now - float(gw.get("last_seen_epoch", 0.0))
            connected = age_sec <= 20.0
            if connected:
                any_connected = True
            gw_copy = dict(gw)
            gw_copy["connected"] = connected
            gw_copy["heartbeat_age_sec"] = round(age_sec, 1)
            gw_list.append(gw_copy)

        live_drift = None
        if drift_baseline and drift_baseline.get("reference_profile") and len(self.events) >= 5 and feature_names:
            rows = [[float(ev["features"].get(f, 0.0)) for f in feature_names] for ev in self.events]
            live_drift = compute_psi_report(drift_baseline["reference_profile"], rows, feature_names)

        return {
            "gateway_connected": any_connected,
            "gateways": gw_list,
            "total_live_events": self.total_ingested,
            "total_live_attacks": self.total_attacks,
            "recent_events": list(self.events),
            "live_psi_drift": live_drift,
        }

    async def broadcast(self, msg: dict) -> None:
        if not self.sockets:
            return
        dead: List[WebSocket] = []
        for ws in list(self.sockets):
            try:
                await ws.send_json(msg)
            except Exception:
                dead.append(ws)
        for ws in dead:
            if ws in self.sockets:
                self.sockets.remove(ws)

    def broadcast_sync(self, msg: dict) -> None:
        """Schedule async WebSocket broadcast from FastAPI sync threadpool endpoints if loop exists."""
        if not self.sockets:
            return
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.run_coroutine_threadsafe(self.broadcast(msg), loop)
        except Exception:
            pass


gateway_hub = LiveGatewayHub()
