"""
Raspberry Pi 4 Live Edge Network Intrusion Detection Gateway (Python).

Implements the complete 5-step edge pipeline directly on Raspberry Pi OS / Linux:
1. Capture Layer-3/4 headers ONLY on a network interface via raw AF_PACKET socket
   (zero payload bytes stored or inspected; works on encrypted TLS traffic).
2. Aggregate 5-second non-overlapping behavioural windows per source IP.
3. Extract the exact 18 documented behavioural features (stripping IPs, ports,
   and timestamps before inference).
4. Score with Stage 1 (RandomForest) + Stage 2 (IsolationForest) using:
   - Native C++17 (-O3) / Rust (--release LTO) kernel via api/native_accel.py, OR
   - Pure-Python JSON tree traversal (no sklearn required), OR
   - scikit-learn joblib cascade (--engine sklearn).
5. Emit structured console/JSONL alerts ("Known: <class>", "Unknown anomaly", "Benign")
   and Raspberry Pi thermal telemetry (`vcgencmd measure_temp`).

Usage:
  Live capture (requires CAP_NET_RAW / sudo on Raspberry Pi 4):
    sudo ml/.venv/bin/python ml/pi_gateway_live.py --iface eth0 --target-fpr 0.01

  Offline self-test (no root needed — feeds synthetic Ethernet/IPv4/TCP frames):
    ml/.venv/bin/python ml/pi_gateway_live.py --self-test
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import shutil
import socket
import statistics
import struct
import subprocess
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ML_DIR = Path(__file__).resolve().parent
ROOT_DIR = ML_DIR.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from feature_config import FEATURE_NAMES  # noqa: E402


def read_cpu_temperature() -> Dict[str, object]:
    """Read CPU temperature via vcgencmd (Raspberry Pi) or Linux thermal zone (zero external deps)."""
    vcgen = shutil.which("vcgencmd")
    if vcgen:
        try:
            out = subprocess.check_output([vcgen, "measure_temp"], text=True, timeout=2).strip()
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


@dataclass
class PacketHeader:
    """Minimal L3/L4 header summary extracted without reading payload bytes."""

    ts_sec: float
    src_ip: str
    dst_ip: str
    ip_len: int
    proto: int
    tcp_flags: int = 0  # FIN=0x01, SYN=0x02, RST=0x04, ACK=0x10


@dataclass
class WindowAccumulator:
    """Per-source-IP 5-second behavioural accumulator."""

    src_ip: str
    start_ts: float
    timestamps: List[float] = field(default_factory=list)
    fwd_sizes: List[int] = field(default_factory=list)
    bwd_sizes: List[int] = field(default_factory=list)
    all_sizes: List[int] = field(default_factory=list)
    fin_cnt: int = 0
    syn_cnt: int = 0
    rst_cnt: int = 0
    ack_cnt: int = 0

    def add_packet(self, pkt: PacketHeader, direction_fwd: bool) -> None:
        self.timestamps.append(pkt.ts_sec)
        self.all_sizes.append(pkt.ip_len)
        if direction_fwd:
            self.fwd_sizes.append(pkt.ip_len)
        else:
            self.bwd_sizes.append(pkt.ip_len)

        if pkt.proto == 6:  # TCP
            if pkt.tcp_flags & 0x01:
                self.fin_cnt += 1
            if pkt.tcp_flags & 0x02:
                self.syn_cnt += 1
            if pkt.tcp_flags & 0x04:
                self.rst_cnt += 1
            if pkt.tcp_flags & 0x10:
                self.ack_cnt += 1

    def to_feature_dict(self) -> Dict[str, float]:
        """Convert accumulated window into the 18 behavioural features (no IP/timestamp)."""
        n_all = len(self.all_sizes)
        if n_all == 0:
            return {name: 0.0 for name in FEATURE_NAMES}

        duration_sec = max(1e-6, self.timestamps[-1] - self.timestamps[0])
        duration_us = duration_sec * 1e6

        tot_fwd_pkts = float(len(self.fwd_sizes))
        tot_bwd_pkts = float(len(self.bwd_sizes))
        tot_fwd_bytes = float(sum(self.fwd_sizes))
        tot_bwd_bytes = float(sum(self.bwd_sizes))
        tot_bytes = tot_fwd_bytes + tot_bwd_bytes

        fwd_mean = (tot_fwd_bytes / tot_fwd_pkts) if tot_fwd_pkts > 0 else 0.0
        bwd_mean = (tot_bwd_bytes / tot_bwd_pkts) if tot_bwd_pkts > 0 else 0.0
        pkt_mean = float(sum(self.all_sizes)) / n_all
        pkt_std = float(statistics.pstdev(self.all_sizes)) if n_all > 1 else 0.0

        if len(self.timestamps) > 1:
            sorted_ts = sorted(self.timestamps)
            iats_us = [(sorted_ts[i + 1] - sorted_ts[i]) * 1e6 for i in range(len(sorted_ts) - 1)]
            iat_mean = float(sum(iats_us)) / len(iats_us)
            iat_std = float(statistics.pstdev(iats_us)) if len(iats_us) > 1 else 0.0
            iat_max = float(max(iats_us))
        else:
            iat_mean = 0.0
            iat_std = 0.0
            iat_max = 0.0

        return {
            "Flow Duration": round(duration_us, 3),
            "Tot Fwd Pkts": tot_fwd_pkts,
            "Tot Bwd Pkts": tot_bwd_pkts,
            "TotLen Fwd Pkts": tot_fwd_bytes,
            "TotLen Bwd Pkts": tot_bwd_bytes,
            "Fwd Pkt Len Mean": round(fwd_mean, 4),
            "Bwd Pkt Len Mean": round(bwd_mean, 4),
            "Pkt Len Mean": round(pkt_mean, 4),
            "Pkt Len Std": round(pkt_std, 4),
            "Flow Byts/s": round(tot_bytes / duration_sec, 4),
            "Flow Pkts/s": round(n_all / duration_sec, 4),
            "Flow IAT Mean": round(iat_mean, 4),
            "Flow IAT Std": round(iat_std, 4),
            "Flow IAT Max": round(iat_max, 4),
            "FIN Flag Cnt": float(self.fin_cnt),
            "SYN Flag Cnt": float(self.syn_cnt),
            "RST Flag Cnt": float(self.rst_cnt),
            "ACK Flag Cnt": float(self.ack_cnt),
        }


def parse_ethernet_frame(raw_frame: bytes, ts_sec: float) -> Optional[PacketHeader]:
    """
    Parse Ethernet + IPv4 + TCP header flags without touching any payload bytes.
    Returns None for non-IPv4 traffic (e.g. ARP/IPv6).
    """
    if len(raw_frame) < 34:
        return None
    eth_proto = struct.unpack("!H", raw_frame[12:14])[0]
    if eth_proto != 0x0800:  # IPv4 only
        return None

    ip_hdr = raw_frame[14:34]
    ver_ihl, _, total_len, _, _, _, proto, _, src_raw, dst_raw = struct.unpack("!BBHHHBBH4s4s", ip_hdr)
    if (ver_ihl >> 4) != 4:
        return None
    ihl_bytes = (ver_ihl & 0x0F) * 4
    l4_start = 14 + ihl_bytes

    tcp_flags = 0
    if proto == 6 and len(raw_frame) >= l4_start + 14:
        # Byte offset 13 inside TCP header holds FIN/SYN/RST/PSH/ACK/URG flags
        tcp_flags = raw_frame[l4_start + 13]

    return PacketHeader(
        ts_sec=ts_sec,
        src_ip=socket.inet_ntoa(src_raw),
        dst_ip=socket.inet_ntoa(dst_raw),
        ip_len=int(total_len),
        proto=int(proto),
        tcp_flags=int(tcp_flags),
    )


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
        if_score = float(self.sk_model.anomaly_scores(arr)[0])
        lat_ms = (time.perf_counter_ns() - t0) / 1e6
        return self._format_verdict(rf_pred, if_score, lat_ms)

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
        probs = {classes[k]: agg[k] / len(rf["trees"]) for k in range(n_cls)}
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
        return self._format_verdict(rf_pred, if_score, lat_ms)

    def _format_verdict(self, rf_pred: str, if_score: float, lat_ms: float) -> dict:
        if rf_pred != "Benign":
            alert, stage, is_attack = f"Known: {rf_pred}", "Stage 1: Random Forest", True
        elif if_score > self.threshold:
            alert, stage, is_attack = "Unknown anomaly", "Stage 2: Isolation Forest", True
        else:
            alert, stage, is_attack = "Benign", "Stage 2: Cleared Benign", False
        return {
            "alert": alert,
            "stage": stage,
            "is_attack": is_attack,
            "rf_prediction": rf_pred,
            "if_anomaly_score": round(if_score, 6),
            "if_threshold": round(self.threshold, 6),
            "latency_ms": round(lat_ms, 4),
            "inference_engine": self.engine_name,
        }


def _build_synthetic_ipv4_tcp_frame(src_ip: str, dst_ip: str, ip_len: int, tcp_flags: int) -> bytes:
    """Build a valid Ethernet + IPv4 + 20-byte TCP header frame (zero payload) for self-test."""
    eth_hdr = b"\xaa\xbb\xcc\xdd\xee\xff\x11\x22\x33\x44\x55\x66\x08\x00"
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        max(40, ip_len),
        1234,
        0,
        64,
        6,  # TCP
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    tcp_hdr = struct.pack("!HHIIBBHHH", 51234, 80, 1, 0, 0x50, tcp_flags, 65535, 0, 0)
    return eth_hdr + ip_hdr + tcp_hdr


def run_self_test(runner: GatewayInferenceRunner, log_jsonl: Optional[Path] = None) -> List[dict]:
    """Verify packet header parsing -> 5s windowing -> 18 features -> Cascade ML verdict."""
    base_ts = 1000.0
    streams: Dict[str, WindowAccumulator] = {}

    # Window A: Normal browsing from 192.168.10.24 (bidirectional ACKs, realistic packet sizes)
    for k in range(12):
        ts = base_ts + k * 0.41
        is_fwd = k % 2 == 0
        raw = _build_synthetic_ipv4_tcp_frame(
            "192.168.10.24" if is_fwd else "93.184.216.34",
            "93.184.216.34" if is_fwd else "192.168.10.24",
            ip_len=148 if is_fwd else 920,
            tcp_flags=0x02 if k == 0 else 0x10,
        )
        pkt = parse_ethernet_frame(raw, ts)
        assert pkt is not None
        key_ip = "192.168.10.24"
        acc = streams.setdefault(key_ip, WindowAccumulator(src_ip=key_ip, start_ts=base_ts))
        acc.add_packet(pkt, direction_fwd=is_fwd)

    # Window B: High-rate SYN flood from 172.16.0.88 (high Pkts/s, 100% SYN flags, micro-IAT)
    for k in range(180):
        ts = base_ts + k * 0.002
        raw = _build_synthetic_ipv4_tcp_frame("172.16.0.88", "192.168.10.1", ip_len=60, tcp_flags=0x02)
        pkt = parse_ethernet_frame(raw, ts)
        assert pkt is not None
        acc = streams.setdefault(pkt.src_ip, WindowAccumulator(src_ip=pkt.src_ip, start_ts=base_ts))
        acc.add_packet(pkt, direction_fwd=True)

    temp = read_cpu_temperature()
    events = []
    for src_ip, acc in streams.items():
        feats = acc.to_feature_dict()
        assert len(feats) == 18
        res = runner.predict_window(feats)
        ev = {
            "src_ip": src_ip,
            "packets_captured": len(acc.all_sizes),
            "features": feats,
            "inference": res,
            "pi_temp_c": temp["celsius"],
        }
        events.append(ev)
        print(
            f"[SELF-TEST] src={src_ip:15s} pkts={len(acc.all_sizes):3d} "
            f"verdict={res['alert']:18s} stage={res['stage']:26s} "
            f"IF={res['if_anomaly_score']:.4f} lat={res['latency_ms']:.4f} ms "
            f"({res['inference_engine']})"
        )

    if log_jsonl is not None:
        log_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with open(log_jsonl, "a", encoding="utf-8") as f:
            for ev in events:
                f.write(json.dumps(ev) + "\n")
    return events


def run_live_capture(
    iface: str,
    runner: GatewayInferenceRunner,
    window_sec: float = 5.0,
    lan_prefix: str = "192.168.",
    log_jsonl: Optional[Path] = None,
) -> None:
    """Capture live packets on Raspberry Pi bridge/LAN interface using raw AF_PACKET socket."""
    raw_sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(0x0003))
    raw_sock.bind((iface, 0))
    raw_sock.settimeout(1.0)

    print(
        f"[rpi4-ids-gw] Listening on {iface} | window={window_sec}s | "
        f"engine={runner.engine_name} | target_fpr={runner.target_fpr:.3f}"
    )

    windows: Dict[str, WindowAccumulator] = {}
    window_start = time.monotonic()

    while True:
        try:
            frame, _ = raw_sock.recvfrom(256)  # Read header prefix only — never full payload!
            now = time.monotonic()
            pkt = parse_ethernet_frame(frame, time.time())
            if pkt is not None:
                is_fwd = pkt.src_ip.startswith(lan_prefix)
                host_ip = pkt.src_ip if is_fwd else pkt.dst_ip
                acc = windows.get(host_ip)
                if acc is None:
                    acc = WindowAccumulator(src_ip=host_ip, start_ts=pkt.ts_sec)
                    windows[host_ip] = acc
                acc.add_packet(pkt, direction_fwd=is_fwd)
        except socket.timeout:
            now = time.monotonic()

        if now - window_start >= window_sec:
            temp = read_cpu_temperature()
            for src_ip, acc in list(windows.items()):
                feats = acc.to_feature_dict()
                res = runner.predict_window(feats)
                tag = "ALERT" if res["is_attack"] else "OK   "
                print(
                    f"[{time.strftime('%H:%M:%S')}] {tag} src={src_ip:15s} pkts={len(acc.all_sizes):4d} "
                    f"verdict={res['alert']:18s} IF={res['if_anomaly_score']:.4f} "
                    f"lat={res['latency_ms']:.4f}ms temp={temp['celsius']}"
                )
                if log_jsonl is not None:
                    log_jsonl.parent.mkdir(parents=True, exist_ok=True)
                    with open(log_jsonl, "a", encoding="utf-8") as f:
                        f.write(
                            json.dumps(
                                {
                                    "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                    "src_ip": src_ip,
                                    "inference": res,
                                    "temp_c": temp["celsius"],
                                }
                            )
                            + "\n"
                        )
            windows.clear()
            window_start = now


def main() -> None:
    parser = argparse.ArgumentParser(description="Raspberry Pi 4 Live Edge IDS Gateway")
    parser.add_argument("--iface", default="eth0", help="Network interface to monitor (e.g. eth0, br0, wlan0)")
    parser.add_argument("--window-sec", type=float, default=5.0, help="Non-overlapping window size (seconds)")
    parser.add_argument("--target-fpr", type=float, default=0.01, help="Stage 2 Benign FPR target (0.005|0.01|0.02|0.05)")
    parser.add_argument("--engine", default="auto", choices=["auto", "native", "python", "sklearn"], help="Inference engine")
    parser.add_argument("--lan-prefix", default="192.168.", help="Local LAN subnet prefix for fwd/bwd accounting")
    parser.add_argument("--log-jsonl", type=Path, default=None, help="Optional path to append JSONL alerts")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic Ethernet/IPv4/TCP self-test without root")
    args = parser.parse_args()

    runner = GatewayInferenceRunner(target_fpr=args.target_fpr, engine_pref=args.engine)
    if args.self_test:
        run_self_test(runner, log_jsonl=args.log_jsonl)
    else:
        run_live_capture(
            iface=args.iface,
            runner=runner,
            window_sec=args.window_sec,
            lan_prefix=args.lan_prefix,
            log_jsonl=args.log_jsonl,
        )


if __name__ == "__main__":
    main()
