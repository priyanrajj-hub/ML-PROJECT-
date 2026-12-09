"""
Unit & fuzz tests for L2/L3/L4 packet parsing, CIDR matching, and bounded
bidirectional flow tracking in `ml/flow_tracker.py`.
"""

from __future__ import annotations

import os
import random
import socket
import struct
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "ml"))

from feature_config import FEATURE_NAMES  # noqa: E402
from flow_tracker import (  # noqa: E402
    BidirectionalFlowTracker,
    CaptureStats,
    FEATURE_SCHEMA_VERSION,
    is_local_ip,
    parse_cidr_list,
    parse_ethernet_frame,
)


def _ipv4_tcp_frame(
    src_ip: str,
    dst_ip: str,
    sport: int,
    dport: int,
    flags: int = 0x02,
    payload_len: int = 20,
    vlan_tags: list[int] | None = None,
    frag_offset: int = 0,
) -> bytes:
    eth_hdr = b"\xaa\xbb\xcc\xdd\xee\xff\x11\x22\x33\x44\x55\x66"
    if vlan_tags:
        for tpid in vlan_tags:
            eth_hdr += struct.pack("!HH", tpid, 100)
    eth_hdr += struct.pack("!H", 0x0800)

    total_len = 20 + 20 + payload_len
    ip_hdr = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        total_len,
        42,
        frag_offset,
        64,
        6,
        0,
        socket.inet_aton(src_ip),
        socket.inet_aton(dst_ip),
    )
    tcp_hdr = struct.pack(
        "!HHIIHHHH",
        sport,
        dport,
        1000,
        0,
        (5 << 12) | flags,
        65535,
        0,
        0,
    )
    return eth_hdr + ip_hdr + tcp_hdr + (b"A" * payload_len)


def _ipv6_udp_frame(src_ip: str, dst_ip: str, sport: int, dport: int, payload_len: int = 16) -> bytes:
    eth = b"\xaa\xbb\xcc\xdd\xee\xff\x11\x22\x33\x44\x55\x66\x86\xdd"
    plen = 8 + payload_len
    ip6 = struct.pack("!IHBB", 0x60000000, plen, 17, 64) + socket.inet_pton(
        socket.AF_INET6, src_ip
    ) + socket.inet_pton(socket.AF_INET6, dst_ip)
    udp = struct.pack("!HHHH", sport, dport, plen, 0)
    return eth + ip6 + udp + (b"B" * payload_len)


def test_parse_ipv4_vlan_qinq_and_fragment():
    stats = CaptureStats()
    raw = _ipv4_tcp_frame("192.168.10.5", "8.8.8.8", 50000, 443, flags=0x12, vlan_tags=[0x88A8, 0x8100])
    pkt = parse_ethernet_frame(raw, 1000.0, stats)
    assert pkt is not None
    assert pkt.src_ip == "192.168.10.5"
    assert pkt.dst_ip == "8.8.8.8"
    assert pkt.src_port == 50000
    assert pkt.dst_port == 443
    assert pkt.proto == 6
    assert pkt.tcp_flags == 0x12
    assert stats.vlan_packets == 1
    assert stats.ipv4_packets == 1

    frag_raw = _ipv4_tcp_frame("10.0.0.2", "1.1.1.1", 1234, 80, frag_offset=0x2000)
    frag_pkt = parse_ethernet_frame(frag_raw, 1001.0, stats)
    assert frag_pkt is not None
    assert frag_pkt.is_fragment is True
    assert stats.fragmented_packets == 1


def test_parse_ipv6_udp():
    stats = CaptureStats()
    raw = _ipv6_udp_frame("fd00::10", "2001:4860:4860::8888", 5353, 53)
    pkt = parse_ethernet_frame(raw, 1000.0, stats)
    assert pkt is not None
    assert pkt.is_ipv6 is True
    assert pkt.proto == 17
    assert pkt.src_ip == "fd00::10"
    assert pkt.dst_ip == "2001:4860:4860::8888"
    assert stats.ipv6_packets == 1


def test_malformed_packet_fuzzing_never_crashes():
    stats = CaptureStats()
    rng = random.Random(42)
    assert parse_ethernet_frame(b"", 1.0, stats) is None
    assert parse_ethernet_frame(b"\x00" * 13, 1.0, stats) is None
    # Non-IP ARP frame ignored safely
    arp = b"\xff" * 12 + b"\x08\x06" + b"\x00" * 28
    assert parse_ethernet_frame(arp, 1.0, stats) is None
    assert stats.ignored_non_ip == 1

    for i in range(120):
        garbage = bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 128)))
        parse_ethernet_frame(garbage, 2.0 + i * 0.01, stats)
    assert stats.packets_seen == 123


def test_cidr_ipaddress_detection():
    nets = parse_cidr_list("192.168.0.0/16,10.0.0.0/8,fd00::/8")
    assert is_local_ip("192.168.10.24", nets) is True
    assert is_local_ip("10.255.0.1", nets) is True
    assert is_local_ip("fd00::10", nets) is True
    assert is_local_ip("8.8.8.8", nets) is False
    assert is_local_ip("not-an-ip", nets) is False


def test_bidirectional_flow_tracker_and_bounded_eviction():
    tracker = BidirectionalFlowTracker(window_sec=5.0, idle_timeout_sec=10.0, max_flows=3)
    stats = tracker.stats

    # Forward + reverse TCP packets merge into a single bidirectional flow
    p1 = parse_ethernet_frame(_ipv4_tcp_frame("192.168.10.5", "93.184.216.34", 51000, 443, flags=0x02, payload_len=10), 10.0, stats)
    p2 = parse_ethernet_frame(_ipv4_tcp_frame("93.184.216.34", "192.168.10.5", 443, 51000, flags=0x12, payload_len=40), 10.2, stats)
    p3 = parse_ethernet_frame(_ipv4_tcp_frame("192.168.10.5", "93.184.216.34", 51000, 443, flags=0x11, payload_len=0), 10.5, stats)
    assert p1 and p2 and p3

    assert tracker.ingest_packet(p1) == []
    assert tracker.ingest_packet(p2) == []
    closed = tracker.ingest_packet(p3)  # FIN triggers closure
    assert len(closed) == 1
    feats = closed[0].to_feature_dict()
    assert list(feats.keys()) == list(FEATURE_NAMES)
    assert feats["Tot Fwd Pkts"] == 2.0
    assert feats["Tot Bwd Pkts"] == 1.0
    assert feats["SYN Flag Cnt"] == 2.0
    assert feats["FIN Flag Cnt"] == 1.0
    assert feats["Flow Duration"] > 0.0
    assert FEATURE_SCHEMA_VERSION == "1.0.0"

    # Bounded capacity eviction check (max_flows=3 -> adding 4th evicts oldest)
    for port in range(4):
        pkt = parse_ethernet_frame(_ipv4_tcp_frame("10.0.0.1", "8.8.4.4", 40000 + port, 80, flags=0x02), 20.0 + port, stats)
        assert pkt is not None
        tracker.ingest_packet(pkt)
    flushed = tracker.flush_expired(now_ts=25.0, flush_all_active=True)
    assert len(flushed) == 4
    assert tracker.stats.flows_evicted >= 1
