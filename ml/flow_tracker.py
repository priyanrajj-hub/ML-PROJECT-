"""
Production-grade L2/L3/L4 Packet Parser & Bounded Bidirectional Flow Tracker
for Raspberry Pi 4 Edge IDS (`ml/pi_gateway_live.py`).

Design goals:
- Zero payload inspection (only reads link/IP/transport headers).
- Supports IPv4, IPv6, 802.1Q/802.1ad VLAN tags, TCP, UDP, ICMP/ICMPv6, and IPv4 fragments.
- CIDR-based LAN direction detection via stdlib `ipaddress`.
- Canonical bidirectional 5-tuple flow tracking aligned with CSE-CIC-IDS2018 (CICFlowMeter) semantics.
- O(1) incremental Welford variance for packet length & inter-arrival time (zero unbounded lists)
  inside a capacity-bounded flow table with active-window & idle-timeout eviction.
"""

from __future__ import annotations

import ipaddress
import math
import socket
import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ML_DIR = Path(__file__).resolve().parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from feature_config import FEATURE_NAMES  # noqa: E402

FEATURE_SCHEMA_VERSION = "1.0.0"

FlowKey = Tuple[str, int, str, int, int]  # Canonical ordered (ip_a, port_a, ip_b, port_b, proto)


@dataclass
class CaptureStats:
    """Thread-safe/single-loop packet parser & flow table health counters."""

    packets_seen: int = 0
    ipv4_packets: int = 0
    ipv6_packets: int = 0
    vlan_packets: int = 0
    fragmented_packets: int = 0
    malformed_packets: int = 0
    ignored_non_ip: int = 0
    flows_created: int = 0
    flows_expired: int = 0
    flows_evicted: int = 0
    socket_drops: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {
            "packets_seen": self.packets_seen,
            "ipv4_packets": self.ipv4_packets,
            "ipv6_packets": self.ipv6_packets,
            "vlan_packets": self.vlan_packets,
            "fragmented_packets": self.fragmented_packets,
            "malformed_packets": self.malformed_packets,
            "ignored_non_ip": self.ignored_non_ip,
            "flows_created": self.flows_created,
            "flows_expired": self.flows_expired,
            "flows_evicted": self.flows_evicted,
            "socket_drops": self.socket_drops,
        }


@dataclass
class ParsedPacket:
    """Validated L3/L4 header fields (payload-free)."""

    ts_sec: float
    src_ip: str
    dst_ip: str
    src_port: int
    dst_port: int
    proto: int  # 6=TCP, 17=UDP, 1=ICMP, 58=ICMPv6
    ip_len: int
    tcp_flags: int = 0
    is_ipv6: bool = False
    is_fragment: bool = False


class WelfordStats:
    """Streaming O(1)-memory mean/std/max accumulator."""

    __slots__ = ("count", "mean", "m2", "total", "max_val")

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: float = 0.0
        self.m2: float = 0.0
        self.total: float = 0.0
        self.max_val: float = 0.0

    def update(self, x: float) -> None:
        self.count += 1
        self.total += x
        if x > self.max_val or self.count == 1:
            self.max_val = x
        delta = x - self.mean
        self.mean += delta / self.count
        delta2 = x - self.mean
        self.m2 += delta * delta2

    def pop_std(self) -> float:
        if self.count <= 1:
            return 0.0
        return math.sqrt(max(0.0, self.m2 / self.count))


@dataclass
class BidirectionalFlow:
    """Incremental bidirectional flow record aligned with CICFlowMeter feature definitions."""

    flow_key: FlowKey
    initiator_ip: str
    responder_ip: str
    initiator_port: int
    responder_port: int
    proto: int
    start_ts: float
    last_ts: float
    fwd_pkts: int = 0
    bwd_pkts: int = 0
    fwd_bytes: float = 0.0
    bwd_bytes: float = 0.0
    pkt_stats: WelfordStats = field(default_factory=WelfordStats)
    iat_stats: WelfordStats = field(default_factory=WelfordStats)
    fin_cnt: int = 0
    syn_cnt: int = 0
    rst_cnt: int = 0
    ack_cnt: int = 0
    closed_by_tcp: bool = False

    def add_packet(self, pkt: ParsedPacket) -> None:
        ts = max(pkt.ts_sec, self.last_ts)
        if self.fwd_pkts + self.bwd_pkts > 0:
            iat_us = (ts - self.last_ts) * 1e6
            self.iat_stats.update(max(0.0, iat_us))
        self.last_ts = ts

        is_fwd = pkt.src_ip == self.initiator_ip and pkt.src_port == self.initiator_port
        pkt_bytes = float(max(0, pkt.ip_len))
        if is_fwd:
            self.fwd_pkts += 1
            self.fwd_bytes += pkt_bytes
        else:
            self.bwd_pkts += 1
            self.bwd_bytes += pkt_bytes

        self.pkt_stats.update(pkt_bytes)

        if pkt.proto == 6:
            if pkt.tcp_flags & 0x01:
                self.fin_cnt += 1
            if pkt.tcp_flags & 0x02:
                self.syn_cnt += 1
            if pkt.tcp_flags & 0x04:
                self.rst_cnt += 1
            if pkt.tcp_flags & 0x10:
                self.ack_cnt += 1
            if (pkt.tcp_flags & 0x05) != 0 and (self.fwd_pkts + self.bwd_pkts) >= 2:
                self.closed_by_tcp = True

    def total_packets(self) -> int:
        return self.fwd_pkts + self.bwd_pkts

    def to_feature_dict(self) -> Dict[str, float]:
        duration_sec = max(1e-6, self.last_ts - self.start_ts)
        duration_us = duration_sec * 1e6
        tot_pkts = float(self.fwd_pkts + self.bwd_pkts)
        tot_bytes = float(self.fwd_bytes + self.bwd_bytes)

        fwd_mean = (self.fwd_bytes / self.fwd_pkts) if self.fwd_pkts > 0 else 0.0
        bwd_mean = (self.bwd_bytes / self.bwd_pkts) if self.bwd_pkts > 0 else 0.0

        features = {
            "Flow Duration": round(duration_us, 3),
            "Tot Fwd Pkts": float(self.fwd_pkts),
            "Tot Bwd Pkts": float(self.bwd_pkts),
            "TotLen Fwd Pkts": float(self.fwd_bytes),
            "TotLen Bwd Pkts": float(self.bwd_bytes),
            "Fwd Pkt Len Mean": round(fwd_mean, 4),
            "Bwd Pkt Len Mean": round(bwd_mean, 4),
            "Pkt Len Mean": round(self.pkt_stats.mean, 4),
            "Pkt Len Std": round(self.pkt_stats.pop_std(), 4),
            "Flow Byts/s": round(tot_bytes / duration_sec, 4),
            "Flow Pkts/s": round(tot_pkts / duration_sec, 4),
            "Flow IAT Mean": round(self.iat_stats.mean, 4),
            "Flow IAT Std": round(self.iat_stats.pop_std(), 4),
            "Flow IAT Max": round(self.iat_stats.max_val, 4),
            "FIN Flag Cnt": float(self.fin_cnt),
            "SYN Flag Cnt": float(self.syn_cnt),
            "RST Flag Cnt": float(self.rst_cnt),
            "ACK Flag Cnt": float(self.ack_cnt),
        }
        return validate_feature_vector(features)


def validate_feature_vector(features: Dict[str, float]) -> Dict[str, float]:
    """Ensure all 18 canonical features exist, are finite, and are >= 0.0."""
    clean: Dict[str, float] = {}
    for fname in FEATURE_NAMES:
        val = float(features.get(fname, 0.0))
        if not math.isfinite(val) or val < 0.0:
            val = 0.0
        clean[fname] = val
    return clean


def parse_ethernet_frame(
    raw_frame: bytes,
    ts_sec: float,
    stats: Optional[CaptureStats] = None,
) -> Optional[ParsedPacket]:
    """
    Parse Ethernet + optional stacked 802.1Q/802.1ad VLAN tags + IPv4/IPv6 + TCP/UDP/ICMP.
    Returns None cleanly on unsupported link protocols or malformed packets (never raises).
    """
    if stats is not None:
        stats.packets_seen += 1

    try:
        if not raw_frame or len(raw_frame) < 14:
            if stats is not None:
                stats.malformed_packets += 1
            return None

        offset = 12
        eth_type = struct.unpack("!H", raw_frame[offset : offset + 2])[0]
        offset += 2

        # Support single/double 802.1Q (0x8100) and QinQ (0x88A8) VLAN tags (max 2 tags)
        vlan_depth = 0
        while eth_type in (0x8100, 0x88A8) and vlan_depth < 2:
            if len(raw_frame) < offset + 4:
                if stats is not None:
                    stats.malformed_packets += 1
                return None
            if vlan_depth == 0 and stats is not None:
                stats.vlan_packets += 1
            eth_type = struct.unpack("!H", raw_frame[offset + 2 : offset + 4])[0]
            offset += 4
            vlan_depth += 1

        if eth_type == 0x0800:  # IPv4
            if len(raw_frame) < offset + 20:
                if stats is not None:
                    stats.malformed_packets += 1
                return None
            ip_hdr = raw_frame[offset : offset + 20]
            ver_ihl, _, total_len, _, flags_frag, _, proto, _, src_raw, dst_raw = struct.unpack(
                "!BBHHHBBH4s4s", ip_hdr
            )
            if (ver_ihl >> 4) != 4:
                if stats is not None:
                    stats.malformed_packets += 1
                return None
            ihl_bytes = (ver_ihl & 0x0F) * 4
            if ihl_bytes < 20 or len(raw_frame) < offset + ihl_bytes or total_len < ihl_bytes:
                if stats is not None:
                    stats.malformed_packets += 1
                return None

            frag_offset = flags_frag & 0x1FFF
            more_fragments = bool(flags_frag & 0x2000)
            is_fragment = frag_offset > 0 or more_fragments
            if is_fragment and stats is not None:
                stats.fragmented_packets += 1

            if stats is not None:
                stats.ipv4_packets += 1

            src_ip = socket.inet_ntop(socket.AF_INET, src_raw)
            dst_ip = socket.inet_ntop(socket.AF_INET, dst_raw)
            l4_offset = offset + ihl_bytes
            is_ipv6 = False

        elif eth_type == 0x86DD:  # IPv6
            if len(raw_frame) < offset + 40:
                if stats is not None:
                    stats.malformed_packets += 1
                return None
            ip6_hdr = raw_frame[offset : offset + 40]
            ver_tc_fl, payload_len, next_hdr, _, src_raw, dst_raw = struct.unpack(
                "!IHBB16s16s", ip6_hdr
            )
            if (ver_tc_fl >> 28) != 6:
                if stats is not None:
                    stats.malformed_packets += 1
                return None

            if stats is not None:
                stats.ipv6_packets += 1

            src_ip = socket.inet_ntop(socket.AF_INET6, src_raw)
            dst_ip = socket.inet_ntop(socket.AF_INET6, dst_raw)
            total_len = 40 + int(payload_len)
            l4_offset = offset + 40
            proto = int(next_hdr)
            is_ipv6 = True
            is_fragment = False

            # Skip Fragment extension header (44) safely if present
            if proto == 44 and len(raw_frame) >= l4_offset + 8:
                proto = raw_frame[l4_offset]
                l4_offset += 8
                is_fragment = True
                if stats is not None:
                    stats.fragmented_packets += 1
        else:
            if stats is not None:
                stats.ignored_non_ip += 1
            return None

        src_port = 0
        dst_port = 0
        tcp_flags = 0

        # Non-initial IP fragments do not repeat TCP/UDP headers
        if not (is_fragment and eth_type == 0x0800 and frag_offset > 0):
            if proto == 6:  # TCP
                if len(raw_frame) >= l4_offset + 14:
                    src_port, dst_port = struct.unpack("!HH", raw_frame[l4_offset : l4_offset + 4])
                    tcp_flags = int(raw_frame[l4_offset + 13])
                elif len(raw_frame) >= l4_offset + 4:
                    src_port, dst_port = struct.unpack("!HH", raw_frame[l4_offset : l4_offset + 4])
            elif proto == 17:  # UDP
                if len(raw_frame) >= l4_offset + 8:
                    src_port, dst_port = struct.unpack("!HH", raw_frame[l4_offset : l4_offset + 4])

        return ParsedPacket(
            ts_sec=float(ts_sec),
            src_ip=src_ip,
            dst_ip=dst_ip,
            src_port=int(src_port),
            dst_port=int(dst_port),
            proto=int(proto),
            ip_len=int(total_len),
            tcp_flags=tcp_flags,
            is_ipv6=is_ipv6,
            is_fragment=is_fragment,
        )
    except (struct.error, OSError, ValueError):
        if stats is not None:
            stats.malformed_packets += 1
        return None


def is_local_ip(ip_str: str, networks: List[ipaddress._BaseNetwork]) -> bool:
    """Check CIDR membership safely using stdlib `ipaddress`."""
    try:
        addr = ipaddress.ip_address(ip_str)
        return any(addr in net for net in networks)
    except ValueError:
        return False


def parse_cidr_list(cidrs_csv: str) -> List[ipaddress._BaseNetwork]:
    nets: List[ipaddress._BaseNetwork] = []
    for item in cidrs_csv.split(","):
        cleaned = item.strip()
        if cleaned:
            nets.append(ipaddress.ip_network(cleaned, strict=False))
    return nets


class BidirectionalFlowTracker:
    """
    Capacity-bounded bidirectional 5-tuple flow table with active-window and idle expiry.
    """

    def __init__(
        self,
        window_sec: float = 5.0,
        idle_timeout_sec: float = 15.0,
        max_flows: int = 4096,
        lan_cidrs: str = "192.168.0.0/16,10.0.0.0/8,172.16.0.0/12,fd00::/8",
    ) -> None:
        self.window_sec = float(window_sec)
        self.idle_timeout_sec = float(idle_timeout_sec)
        self.max_flows = int(max_flows)
        self.lan_networks = parse_cidr_list(lan_cidrs)
        self.flows: Dict[FlowKey, BidirectionalFlow] = {}
        self.stats = CaptureStats()
        self._evicted_pending: List[BidirectionalFlow] = []

    @staticmethod
    def canonical_key(pkt: ParsedPacket) -> FlowKey:
        a = (pkt.src_ip, pkt.src_port)
        b = (pkt.dst_ip, pkt.dst_port)
        if a <= b:
            return (pkt.src_ip, pkt.src_port, pkt.dst_ip, pkt.dst_port, pkt.proto)
        return (pkt.dst_ip, pkt.dst_port, pkt.src_ip, pkt.src_port, pkt.proto)

    def ingest_packet(self, pkt: ParsedPacket) -> List[BidirectionalFlow]:
        """Insert a packet and return any flows closed immediately (e.g. TCP FIN/RST)."""
        key = self.canonical_key(pkt)
        flow = self.flows.get(key)

        if flow is None:
            if len(self.flows) >= self.max_flows:
                # Evict oldest flow deterministically to keep bounded RSS memory on Raspberry Pi
                oldest_key = min(self.flows, key=lambda k: self.flows[k].last_ts)
                evicted = self.flows.pop(oldest_key)
                self.stats.flows_evicted += 1
                self._closed_buffer_emit(evicted)

            flow = BidirectionalFlow(
                flow_key=key,
                initiator_ip=pkt.src_ip,
                responder_ip=pkt.dst_ip,
                initiator_port=pkt.src_port,
                responder_port=pkt.dst_port,
                proto=pkt.proto,
                start_ts=pkt.ts_sec,
                last_ts=pkt.ts_sec,
            )
            self.flows[key] = flow
            self.stats.flows_created += 1

        flow.add_packet(pkt)

        # Flush flow immediately if it has spanned the active window or ended via FIN/RST
        if flow.closed_by_tcp or (pkt.ts_sec - flow.start_ts) >= self.window_sec:
            self.flows.pop(key, None)
            self.stats.flows_expired += 1
            return [flow]
        return []

    def _closed_buffer_emit(self, flow: BidirectionalFlow) -> None:
        self._evicted_pending.append(flow)

    def flush_expired(self, now_ts: float, flush_all_active: bool = False) -> List[BidirectionalFlow]:
        """Collect all flows exceeding window_sec, idle_timeout_sec, or eviction."""
        ready: List[BidirectionalFlow] = []
        if self._evicted_pending:
            ready.extend(self._evicted_pending)
            self._evicted_pending.clear()

        for key in list(self.flows.keys()):
            flow = self.flows[key]
            age = now_ts - flow.start_ts
            idle = now_ts - flow.last_ts
            if flush_all_active or age >= self.window_sec or idle >= self.idle_timeout_sec:
                self.flows.pop(key)
                self.stats.flows_expired += 1
                ready.append(flow)
        return ready
