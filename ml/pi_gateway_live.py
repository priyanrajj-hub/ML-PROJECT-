"""
Raspberry Pi 4 Live Edge Network Intrusion Detection Gateway (Python).

Complete 5-step edge pipeline directly on Raspberry Pi OS / Linux:
1. Capture L2/L3/L4 headers ONLY via raw AF_PACKET socket (zero payload inspection;
   supports IPv4, IPv6, 802.1Q/802.1ad VLAN tags, TCP, UDP, ICMP, IP fragments).
2. Track canonical bidirectional 5-tuple flows in O(1) memory per flow using
   `BidirectionalFlowTracker` (aligned with CSE-CIC-IDS2018 CICFlowMeter semantics).
3. Extract the 18 validated behavioural features (`FEATURE_SCHEMA_VERSION = "1.0.0"`),
   stripping IPs, ports, and timestamps before model scoring.
4. Score locally with Stage 1 (Random Forest) + Stage 2 (Isolation Forest) via:
   - Native C++17 (-O3) / Rust (--release LTO) kernel (`api/native_accel.py`), OR
   - Pure-Python JSON tree traversal (no numpy/scipy/sklearn required), OR
   - scikit-learn joblib cascade (`--engine sklearn`).
5. Emit local alerts AND send authenticated events + hardware heartbeat telemetry
   to FastAPI (`/api/gateway/ingest` & `/api/gateway/heartbeat`) with circular
   disconnection buffering.

Usage:
  Live capture (requires CAP_NET_RAW / sudo on Raspberry Pi 4):
    sudo GATEWAY_AUTH_TOKEN="secret" ml/.venv/bin/python ml/pi_gateway_live.py \\
      --iface eth0 --backend-url http://127.0.0.1:8000

  Offline self-test (no root needed):
    ml/.venv/bin/python ml/pi_gateway_live.py --self-test
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import shutil
import signal
import socket
import struct
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional

ML_DIR = Path(__file__).resolve().parent
ROOT_DIR = ML_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from feature_config import FEATURE_NAMES  # noqa: E402
from flow_tracker import (  # noqa: E402
    FEATURE_SCHEMA_VERSION,
    BidirectionalFlow,
    BidirectionalFlowTracker,
    CaptureStats,
    parse_ethernet_frame,
)

PROTO_MAP = {6: "TCP", 17: "UDP", 1: "ICMP", 58: "ICMPv6"}


def read_cpu_temperature() -> Dict[str, object]:
    """Read CPU temperature via vcgencmd (Raspberry Pi) or Linux thermal zone (zero external deps)."""
    vcgen = shutil.which("vcgencmd")
    if vcgen:
        try:
            out = subprocess_check_output([vcgen, "measure_temp"])
            val = float(out.split("=")[1].split("'")[0])
            return {"celsius": round(val, 2), "source": "vcgencmd"}
        except Exception:
            pass

    for tz in sorted(Path("/sys/class/thermal").glob("thermal_zone*/temp")):
        try:
            raw = int(tz.read_text().strip())
            return {"celsius": round(raw / 1000.0, 2), "source": str(tz)}
        except Exception:
            continue

    return {"celsius": None, "source": "unavailable (non-Pi host without thermal sysfs)"}


def subprocess_check_output(cmd: List[str]) -> str:
    import subprocess

    return subprocess.check_output(cmd, text=True, timeout=2).strip()


def read_host_resources() -> Dict[str, Optional[float]]:
    """Read process RSS memory (MB) & host load/CPU estimate using stdlib /proc fallback."""
    rss_mb: Optional[float] = None
    cpu_pct: Optional[float] = None
    try:
        import resource

        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    except Exception:
        pass

    try:
        import psutil

        cpu_pct = round(float(psutil.cpu_percent(interval=None)), 2)
        rss_mb = round(float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0), 2)
    except Exception:
        try:
            load1 = os.getloadavg()[0]
            ncpu = os.cpu_count() or 1
            cpu_pct = round(min(100.0, (load1 / ncpu) * 100.0), 2)
        except Exception:
            pass
    return {"rss_mb": rss_mb, "cpu_pct": cpu_pct}


class GatewayInferenceRunner:
    """Loads C++17 / Rust native kernel, Pure-Python JSON trees, or sklearn joblib."""

    def __init__(self, target_fpr: float = 0.01, engine_pref: str = "auto") -> None:
        self.target_fpr = target_fpr
        self.engine_name = "Pure-Python"
        self.native_handle = None
        self.json_model = None
        self.sk_model = None
        self.threshold = 0.618971

        bundle_gz = ROOT_DIR / "api" / "bundle" / "cascade_trees.json.gz"
        joblib_path = ML_DIR / "outputs" / "cascade_model.joblib"

        if engine_pref == "sklearn" and joblib_path.exists():
            import joblib

            self.sk_model = joblib.load(joblib_path)
            self.threshold = self._pick_threshold(self.sk_model.fpr_threshold_curve, self.sk_model.if_threshold)
            self.engine_name = "scikit-learn"
            return

        if bundle_gz.exists():
            with gzip.open(bundle_gz, "rt", encoding="utf-8") as gz:
                payload = json.load(gz)
            self.json_model = payload["models"]["full"]
            self.threshold = self._pick_threshold(
                self.json_model.get("fpr_threshold_curve", {}),
                float(self.json_model["if_threshold"]),
            )
            if engine_pref in ("auto", "native"):
                from api.native_accel import build_native_handles_from_json

                handles, eng_name = build_native_handles_from_json({"full": self.json_model}, len(FEATURE_NAMES))
                if "full" in handles:
                    self.native_handle = handles["full"]
                    self.engine_name = eng_name
                    return
            self.engine_name = "Pure-Python JSON"
            return

        if joblib_path.exists():
            import joblib

            self.sk_model = joblib.load(joblib_path)
            self.threshold = self._pick_threshold(self.sk_model.fpr_threshold_curve, self.sk_model.if_threshold)
            self.engine_name = "scikit-learn"
            return

        raise FileNotFoundError("Neither api/bundle/cascade_trees.json.gz nor ml/outputs/cascade_model.joblib exists.")

    def _pick_threshold(self, curve: dict, default_thr: float) -> float:
        key = f"{self.target_fpr:.3f}"
        return float(curve[key]) if key in curve else float(default_thr)

    def predict_window(self, feat_dict: Dict[str, float]) -> dict:
        x_vec = [float(feat_dict[f]) for f in FEATURE_NAMES]

        if self.native_handle is not None:
            return self.native_handle.infer(x_vec, self.threshold)

        if self.json_model is not None:
            return self._infer_pure_python(x_vec)

        import numpy as np

        t0 = time.perf_counter_ns()
        arr = np.asarray(x_vec, dtype=np.float32).reshape(1, -1)
        rf_pred = str(self.sk_model.rf.predict(arr)[0])
        rf_prob_vec = self.sk_model.rf.predict_proba(arr)[0]
        rf_probs = {str(cls): round(float(p), 5) for cls, p in zip(self.sk_model.rf.classes_, rf_prob_vec)}
        if_score = float(self.sk_model.anomaly_scores(arr)[0])
        lat_ms = (time.perf_counter_ns() - t0) / 1e6
        return self._format_verdict(rf_pred, rf_probs, if_score, lat_ms)

    def _infer_pure_python(self, x_vec: List[float]) -> dict:
        t0 = time.perf_counter_ns()
        rf = self.json_model["rf"]
        classes = rf["classes"]
        n_cls = len(classes)
        agg = [0.0] * n_cls
        for tr in rf["trees"]:
            nid = 0
            f_arr, th_arr, l_arr, r_arr = tr["f"], tr["th"], tr["l"], tr["r"]
            while l_arr[nid] != -1:
                nid = l_arr[nid] if x_vec[f_arr[nid]] <= th_arr[nid] else r_arr[nid]
            leaf_p = tr["p"][nid]
            for k in range(n_cls):
                agg[k] += leaf_p[k]
        probs = {classes[k]: round(agg[k] / len(rf["trees"]), 5) for k in range(n_cls)}
        rf_pred = max(classes, key=lambda c: probs[c])

        iso = self.json_model["if"]
        centers, scales = iso["scaler_center"], iso["scaler_scale"]
        z = [(math.log1p(max(0.0, v)) - centers[i]) / scales[i] for i, v in enumerate(x_vec)]
        total_depth = 0.0
        for tr in iso["trees"]:
            fi, f_arr, th_arr, l_arr, r_arr = tr["fi"], tr["f"], tr["th"], tr["l"], tr["r"]
            nid = 0
            while l_arr[nid] != -1:
                nid = l_arr[nid] if z[fi[f_arr[nid]]] <= th_arr[nid] else r_arr[nid]
            total_depth += tr["d"][nid]
        if_score = float(2.0 ** (-(total_depth / len(iso["trees"])) / iso["c_max"]))
        lat_ms = (time.perf_counter_ns() - t0) / 1e6
        return self._format_verdict(rf_pred, probs, if_score, lat_ms)

    def _format_verdict(
        self,
        rf_pred: str,
        rf_probs: Dict[str, float],
        if_score: float,
        lat_ms: float,
    ) -> dict:
        if rf_pred != "Benign":
            alert, verdict_class, stage, is_attack = f"Known: {rf_pred}", rf_pred, "Stage 1: Random Forest", True
        elif if_score > self.threshold:
            alert, verdict_class, stage, is_attack = "Unknown anomaly", "Unknown anomaly", "Stage 2: Isolation Forest", True
        else:
            alert, verdict_class, stage, is_attack = "Benign", "Benign", "Stage 2: Cleared Benign", False
        return {
            "alert": alert,
            "verdict_class": verdict_class,
            "stage": stage,
            "is_attack": is_attack,
            "rf_prediction": rf_pred,
            "rf_probabilities": rf_probs,
            "if_anomaly_score": round(if_score, 6),
            "if_threshold": round(self.threshold, 6),
            "threshold_margin": round(if_score - self.threshold, 6),
            "latency_ms": round(lat_ms, 4),
            "inference_engine": self.engine_name,
        }


def compute_severity(inference: dict) -> str:
    if not inference.get("is_attack"):
        return "LOW"
    margin = float(inference.get("threshold_margin", 0.0))
    if inference.get("verdict_class") in ("DoS", "DDoS"):
        return "CRITICAL" if margin > 0.05 else "HIGH"
    if inference.get("verdict_class") == "Unknown anomaly":
        return "HIGH" if margin > 0.02 else "MEDIUM"
    return "HIGH"


class BackendTransport:
    """Authenticated HTTP client with bounded offline retry buffer for Pi -> FastAPI ingest."""

    def __init__(self, backend_url: Optional[str], gateway_id: str, auth_token: str, max_buffer: int = 500) -> None:
        self.backend_url = backend_url.rstrip("/") if backend_url else None
        self.gateway_id = gateway_id
        self.auth_token = auth_token
        self.buffer: Deque[dict] = deque(maxlen=max_buffer)
        self.sent_events = 0
        self.failed_posts = 0

    def _post_json(self, path: str, payload: dict) -> bool:
        if not self.backend_url:
            return False
        url = f"{self.backend_url}{path}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "X-Gateway-Token": self.auth_token,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return 200 <= resp.status < 300
        except Exception:
            self.failed_posts += 1
            return False

    def send_event(self, event: dict) -> bool:
        if not self.backend_url:
            return False
        self.buffer.append(event)
        delivered = 0
        while self.buffer:
            head = self.buffer[0]
            if self._post_json("/api/gateway/ingest", head):
                self.buffer.popleft()
                self.sent_events += 1
                delivered += 1
            else:
                break
        return delivered > 0

    def send_heartbeat(self, uptime_sec: float, stats: CaptureStats, engine_name: str, capture_active: bool) -> bool:
        if not self.backend_url:
            return False
        temp = read_cpu_temperature()
        res = read_host_resources()
        payload = {
            "gateway_id": self.gateway_id,
            "uptime_sec": round(uptime_sec, 1),
            "capture_active": capture_active,
            "inference_engine": engine_name,
            "feature_schema_version": FEATURE_SCHEMA_VERSION,
            "cpu_pct": res["cpu_pct"],
            "rss_memory_mb": res["rss_mb"],
            "temp_c": temp["celsius"],
            "temp_source": temp["source"],
            "capture_stats": stats.to_dict(),
            "buffered_events": len(self.buffer),
        }
        return self._post_json("/api/gateway/heartbeat", payload)


def _score_flow(
    flow: BidirectionalFlow,
    runner: GatewayInferenceRunner,
    gateway_id: str,
    capture_extract_ms: float,
    seq_id: int,
) -> dict:
    feats = flow.to_feature_dict()
    inf = runner.predict_window(feats)
    e2e_ms = round(capture_extract_ms + float(inf["latency_ms"]), 4)
    return {
        "event_id": f"GW-{gateway_id}-{seq_id:06d}",
        "gateway_id": gateway_id,
        "source_mode": "live_gateway",
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "src_ip": flow.initiator_ip,
        "dst_ip": flow.responder_ip,
        "src_port": flow.initiator_port,
        "dst_port": flow.responder_port,
        "protocol": PROTO_MAP.get(flow.proto, f"PROTO-{flow.proto}"),
        "packet_count": flow.total_packets(),
        "fwd_packets": flow.fwd_pkts,
        "bwd_packets": flow.bwd_pkts,
        "severity": compute_severity(inf),
        "capture_extract_ms": round(capture_extract_ms, 4),
        "e2e_latency_ms": e2e_ms,
        "features": feats,
        "inference": inf,
    }


def _build_synthetic_ipv4_tcp_frame(
    src_ip: str,
    dst_ip: str,
    src_port: int,
    dst_port: int,
    ip_len: int,
    tcp_flags: int,
    vlan_id: Optional[int] = None,
) -> bytes:
    """Build valid Ethernet (+ optional 802.1Q VLAN) + IPv4 + 20-byte TCP header frame."""
    eth_hdr = b"\xaa\xbb\xcc\xdd\xee\xff\x11\x22\x33\x44\x55\x66"
    if vlan_id is not None:
        eth_hdr += struct.pack("!HHH", 0x8100, vlan_id & 0x0FFF, 0x0800)
    else:
        eth_hdr += struct.pack("!H", 0x0800)

    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        max(40, ip_len),
        1234,
        0,
        64,
        6,
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    tcp_hdr = struct.pack("!HHIIBBHHH", src_port, dst_port, 1, 0, 0x50, tcp_flags, 65535, 0, 0)
    return eth_hdr + ip_hdr + tcp_hdr


def _build_synthetic_ipv6_udp_frame(src_ip: str, dst_ip: str, src_port: int, dst_port: int, payload_len: int) -> bytes:
    eth_hdr = b"\xaa\xbb\xcc\xdd\xee\xff\x11\x22\x33\x44\x55\x66\x86\xdd"
    ip6_hdr = struct.pack(
        "!IHBB16s16s",
        0x60000000,
        max(8, payload_len),
        17,  # UDP
        64,
        socket.inet_pton(socket.AF_INET6, src_ip),
        socket.inet_pton(socket.AF_INET6, dst_ip),
    )
    udp_hdr = struct.pack("!HHHH", src_port, dst_port, max(8, payload_len), 0)
    return eth_hdr + ip6_hdr + udp_hdr


def run_self_test(
    runner: GatewayInferenceRunner,
    gateway_id: str = "rpi4-ids-gw-01",
    log_jsonl: Optional[Path] = None,
    transport: Optional[BackendTransport] = None,
) -> List[dict]:
    """Verify IPv4, 802.1Q VLAN, IPv6, malformed packet resilience, flow tracking, and cascade ML."""
    tracker = BidirectionalFlowTracker(window_sec=5.0, idle_timeout_sec=15.0, max_flows=512)
    t0_parse = time.perf_counter_ns()
    base_ts = 1000.0

    # Feed malformed frames first — must never crash!
    for bad in (b"", b"\x00" * 10, b"\xff" * 20, _build_synthetic_ipv4_tcp_frame("10.0.0.1", "10.0.0.2", 1, 2, 40, 2)[:25]):
        assert parse_ethernet_frame(bad, base_ts, tracker.stats) is None

    # Flow 1: Normal VLAN-tagged IPv4 HTTPS flow (bidirectional)
    for k in range(10):
        ts = base_ts + k * 0.45
        is_fwd = k % 2 == 0
        raw = _build_synthetic_ipv4_tcp_frame(
            "192.168.10.24" if is_fwd else "93.184.216.34",
            "93.184.216.34" if is_fwd else "192.168.10.24",
            51422 if is_fwd else 443,
            443 if is_fwd else 51422,
            ip_len=148 if is_fwd else 920,
            tcp_flags=0x02 if k == 0 else (0x11 if k == 9 else 0x10),
            vlan_id=10,
        )
        pkt = parse_ethernet_frame(raw, ts, tracker.stats)
        assert pkt is not None
        tracker.ingest_packet(pkt)

    # Flow 2: IPv6 UDP DNS traffic
    for k in range(4):
        ts = base_ts + k * 0.2
        is_fwd = k % 2 == 0
        raw6 = _build_synthetic_ipv6_udp_frame(
            "fd00::10" if is_fwd else "2001:4860:4860::8888",
            "2001:4860:4860::8888" if is_fwd else "fd00::10",
            49152 if is_fwd else 53,
            53 if is_fwd else 49152,
            72 if is_fwd else 140,
        )
        pkt6 = parse_ethernet_frame(raw6, ts, tracker.stats)
        assert pkt6 is not None
        tracker.ingest_packet(pkt6)

    # Flow 3: High-rate SYN flood from 172.16.0.88
    for k in range(180):
        ts = base_ts + k * 0.002
        raw = _build_synthetic_ipv4_tcp_frame("172.16.0.88", "192.168.10.1", 40000 + k, 80, 60, 0x02)
        pkt = parse_ethernet_frame(raw, ts, tracker.stats)
        assert pkt is not None
        tracker.ingest_packet(pkt)

    closed_flows = tracker.flush_expired(base_ts + 6.0, flush_all_active=True)
    extract_ms = (time.perf_counter_ns() - t0_parse) / 1e6 / max(1, len(closed_flows))

    events = []
    for seq, flow in enumerate(closed_flows, start=1):
        ev = _score_flow(flow, runner, gateway_id, extract_ms, seq)
        events.append(ev)
        if transport is not None:
            transport.send_event(ev)
        if seq <= 5 or seq == len(closed_flows):
            print(
                f"[SELF-TEST] {ev['protocol']:6s} {ev['src_ip']}->{ev['dst_ip']} pkts={ev['packet_count']:3d} "
                f"verdict={ev['inference']['alert']:18s} sev={ev['severity']:8s} "
                f"IF={ev['inference']['if_anomaly_score']:.4f} lat={ev['inference']['latency_ms']:.4f} ms "
                f"({ev['inference']['inference_engine']})"
            )

    print(f"[SELF-TEST SUMMARY] scored={len(events)} flows | stats={json.dumps(tracker.stats.to_dict())}")
    if transport is not None:
        transport.send_heartbeat(1.0, tracker.stats, runner.engine_name, capture_active=True)

    if log_jsonl is not None:
        log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(log_jsonl, "a", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")
    return events


def run_live_capture(
    iface: str,
    runner: GatewayInferenceRunner,
    gateway_id: str = "rpi4-ids-gw-01",
    window_sec: float = 5.0,
    idle_timeout_sec: float = 15.0,
    max_flows: int = 4096,
    lan_cidrs: str = "192.168.0.0/16,10.0.0.0/8,172.16.0.0/12,fd00::/8",
    log_jsonl: Optional[Path] = None,
    transport: Optional[BackendTransport] = None,
) -> None:
    """Capture live packets on Raspberry Pi bridge/LAN interface using raw AF_PACKET socket."""
    raw_sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(0x0003))
    raw_sock.bind((iface, 0))
    raw_sock.settimeout(1.0)

    tracker = BidirectionalFlowTracker(
        window_sec=window_sec,
        idle_timeout_sec=idle_timeout_sec,
        max_flows=max_flows,
        lan_cidrs=lan_cidrs,
    )
    stop_flag = False

    def _handle_signal(_sig, _frame):
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    start_mono = time.monotonic()
    last_flush = start_mono
    last_hb = 0.0
    seq_id = 0

    print(
        f"[{gateway_id}] Live capture on {iface} | window={window_sec}s | max_flows={max_flows} | "
        f"engine={runner.engine_name} | target_fpr={runner.target_fpr:.3f}"
    )

    try:
        while not stop_flag:
            pkt_t0 = time.perf_counter_ns()
            ready_flows: List[BidirectionalFlow] = []
            try:
                frame, _ = raw_sock.recvfrom(256)  # L2/L3/L4 headers only — zero payload read
                pkt = parse_ethernet_frame(frame, time.time(), tracker.stats)
                if pkt is not None:
                    ready_flows.extend(tracker.ingest_packet(pkt))
            except socket.timeout:
                pass
            except OSError as exc:
                print(f"[{gateway_id}] Socket capture warning: {exc}", file=sys.stderr)
                time.sleep(0.1)

            now_mono = time.monotonic()
            if now_mono - last_flush >= 1.0:
                ready_flows.extend(tracker.flush_expired(time.time()))
                last_flush = now_mono

            extract_ms = (time.perf_counter_ns() - pkt_t0) / 1e6
            for flow in ready_flows:
                seq_id += 1
                ev = _score_flow(flow, runner, gateway_id, extract_ms, seq_id)
                tag = "ALERT" if ev["inference"]["is_attack"] else "OK   "
                print(
                    f"[{time.strftime('%H:%M:%S')}] {tag} {ev['protocol']:6s} "
                    f"{ev['src_ip']}:{ev['src_port']} -> {ev['dst_ip']}:{ev['dst_port']} "
                    f"verdict={ev['inference']['alert']:18s} sev={ev['severity']:8s} "
                    f"IF={ev['inference']['if_anomaly_score']:.4f} e2e={ev['e2e_latency_ms']:.3f}ms"
                )
                if transport is not None:
                    transport.send_event(ev)
                if log_jsonl is not None:
                    log_jsonl.parent.mkdir(parents=True, exist_ok=True)
                    with open(log_jsonl, "a", encoding="utf-8") as f:
                        f.write(json.dumps(ev) + "\n")

            if transport is not None and (now_mono - last_hb >= 5.0):
                # Read Linux socket drops when available (PACKET_STATISTICS = 6 on SOL_PACKET = 263)
                try:
                    raw_stat = raw_sock.getsockopt(263, 6, 8)
                    _, tp_drops = struct.unpack("II", raw_stat)
                    tracker.stats.socket_drops = int(tp_drops)
                except OSError:
                    pass
                transport.send_heartbeat(now_mono - start_mono, tracker.stats, runner.engine_name, capture_active=True)
                last_hb = now_mono
    finally:
        for flow in tracker.flush_expired(time.time(), flush_all_active=True):
            seq_id += 1
            ev = _score_flow(flow, runner, gateway_id, 0.0, seq_id)
            if transport is not None:
                transport.send_event(ev)
        if transport is not None:
            transport.send_heartbeat(time.monotonic() - start_mono, tracker.stats, runner.engine_name, capture_active=False)
        raw_sock.close()
        print(f"[{gateway_id}] Shutdown complete cleanly.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Raspberry Pi 4 Live Edge IDS Gateway")
    parser.add_argument("--iface", default="eth0", help="Network interface to monitor (eth0, br0, wlan0)")
    parser.add_argument("--gateway-id", default="rpi4-ids-gw-01", help="Unique Raspberry Pi gateway identifier")
    parser.add_argument("--window-sec", type=float, default=5.0, help="Active flow window size in seconds")
    parser.add_argument("--idle-timeout-sec", type=float, default=15.0, help="Idle flow expiry timeout in seconds")
    parser.add_argument("--max-flows", type=int, default=4096, help="Maximum concurrent tracked flows in memory")
    parser.add_argument(
        "--lan-cidrs",
        default="192.168.0.0/16,10.0.0.0/8,172.16.0.0/12,fd00::/8",
        help="Comma-separated CIDR blocks considered local LAN",
    )
    parser.add_argument("--target-fpr", type=float, default=0.01, help="Stage 2 Benign FPR target")
    parser.add_argument("--engine", default="auto", choices=["auto", "native", "python", "sklearn"])
    parser.add_argument("--backend-url", default=os.environ.get("IDS_BACKEND_URL"), help="FastAPI URL for live ingest")
    parser.add_argument(
        "--gateway-token",
        default=os.environ.get("GATEWAY_AUTH_TOKEN", ""),
        help="Shared gateway token sent in X-Gateway-Token header",
    )
    parser.add_argument("--log-jsonl", type=Path, default=None, help="Optional JSONL alert output file")
    parser.add_argument("--self-test", action="store_true", help="Run IPv4/VLAN/IPv6/malformed self-test without root")
    args = parser.parse_args()

    runner = GatewayInferenceRunner(target_fpr=args.target_fpr, engine_pref=args.engine)
    transport = BackendTransport(args.backend_url, args.gateway_id, args.gateway_token) if args.backend_url else None

    if args.self_test:
        run_self_test(runner, gateway_id=args.gateway_id, log_jsonl=args.log_jsonl, transport=transport)
    else:
        run_live_capture(
            iface=args.iface,
            runner=runner,
            gateway_id=args.gateway_id,
            window_sec=args.window_sec,
            idle_timeout_sec=args.idle_timeout_sec,
            max_flows=args.max_flows,
            lan_cidrs=args.lan_cidrs,
            log_jsonl=args.log_jsonl,
            transport=transport,
        )


if __name__ == "__main__":
    main()
