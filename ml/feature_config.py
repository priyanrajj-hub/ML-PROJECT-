"""
Feature configuration and column auto-detection mappings for CSE-CIC-IDS2018.

Selects 18 behavioural flow/window features (no payload, no IP addresses,
no identifier ports, and no Timestamp in model features).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    category: str
    description: str
    unit: str
    aliases: tuple[str, ...]


BEHAVIOURAL_FEATURES: List[FeatureSpec] = [
    FeatureSpec(
        name="Flow Duration",
        category="Duration & Rates",
        description="Total duration of the flow/window",
        unit="us",
        aliases=("Flow Duration", "flow_duration"),
    ),
    FeatureSpec(
        name="Tot Fwd Pkts",
        category="Volume & Counts",
        description="Total forward packets sent from source",
        unit="pkts",
        aliases=("Tot Fwd Pkts", "Total Fwd Packets", "tot_fwd_pkts"),
    ),
    FeatureSpec(
        name="Tot Bwd Pkts",
        category="Volume & Counts",
        description="Total backward packets received by source",
        unit="pkts",
        aliases=("Tot Bwd Pkts", "Total Backward Packets", "tot_bwd_pkts"),
    ),
    FeatureSpec(
        name="TotLen Fwd Pkts",
        category="Volume & Counts",
        description="Total payload/packet bytes in forward direction",
        unit="bytes",
        aliases=("TotLen Fwd Pkts", "Total Length of Fwd Packets", "totlen_fwd_pkts"),
    ),
    FeatureSpec(
        name="TotLen Bwd Pkts",
        category="Volume & Counts",
        description="Total payload/packet bytes in backward direction",
        unit="bytes",
        aliases=("TotLen Bwd Pkts", "Total Length of Bwd Packets", "totlen_bwd_pkts"),
    ),
    FeatureSpec(
        name="Fwd Pkt Len Mean",
        category="Packet Sizes",
        description="Mean size of forward packets",
        unit="bytes",
        aliases=("Fwd Pkt Len Mean", "Fwd Packet Length Mean", "fwd_pkt_len_mean"),
    ),
    FeatureSpec(
        name="Bwd Pkt Len Mean",
        category="Packet Sizes",
        description="Mean size of backward packets",
        unit="bytes",
        aliases=("Bwd Pkt Len Mean", "Bwd Packet Length Mean", "bwd_pkt_len_mean"),
    ),
    FeatureSpec(
        name="Pkt Len Mean",
        category="Packet Sizes",
        description="Overall mean packet size across flow",
        unit="bytes",
        aliases=("Pkt Len Mean", "Packet Length Mean", "pkt_len_mean"),
    ),
    FeatureSpec(
        name="Pkt Len Std",
        category="Packet Sizes",
        description="Standard deviation of packet size",
        unit="bytes",
        aliases=("Pkt Len Std", "Packet Length Std", "pkt_len_std"),
    ),
    FeatureSpec(
        name="Flow Byts/s",
        category="Duration & Rates",
        description="Flow throughput in bytes per second",
        unit="B/s",
        aliases=("Flow Byts/s", "Flow Bytes/s", "flow_byts_s"),
    ),
    FeatureSpec(
        name="Flow Pkts/s",
        category="Duration & Rates",
        description="Flow packet rate per second",
        unit="pkts/s",
        aliases=("Flow Pkts/s", "Flow Packets/s", "flow_pkts_s"),
    ),
    FeatureSpec(
        name="Flow IAT Mean",
        category="Inter-Arrival Time",
        description="Mean inter-arrival time between packets",
        unit="us",
        aliases=("Flow IAT Mean", "flow_iat_mean"),
    ),
    FeatureSpec(
        name="Flow IAT Std",
        category="Inter-Arrival Time",
        description="Standard deviation of inter-arrival time",
        unit="us",
        aliases=("Flow IAT Std", "flow_iat_std"),
    ),
    FeatureSpec(
        name="Flow IAT Max",
        category="Inter-Arrival Time",
        description="Maximum inter-arrival time between packets",
        unit="us",
        aliases=("Flow IAT Max", "flow_iat_max"),
    ),
    FeatureSpec(
        name="FIN Flag Cnt",
        category="TCP Flags",
        description="Count of packets with FIN flag set",
        unit="count",
        aliases=("FIN Flag Cnt", "FIN Flag Count", "fin_flag_cnt"),
    ),
    FeatureSpec(
        name="SYN Flag Cnt",
        category="TCP Flags",
        description="Count of packets with SYN flag set",
        unit="count",
        aliases=("SYN Flag Cnt", "SYN Flag Count", "syn_flag_cnt"),
    ),
    FeatureSpec(
        name="RST Flag Cnt",
        category="TCP Flags",
        description="Count of packets with RST flag set",
        unit="count",
        aliases=("RST Flag Cnt", "RST Flag Count", "rst_flag_cnt"),
    ),
    FeatureSpec(
        name="ACK Flag Cnt",
        category="TCP Flags",
        description="Count of packets with ACK flag set",
        unit="count",
        aliases=("ACK Flag Cnt", "ACK Flag Count", "ack_flag_cnt"),
    ),
]

FEATURE_NAMES: List[str] = [f.name for f in BEHAVIOURAL_FEATURES]

EXCLUDED_IDENTIFIER_COLUMNS: List[str] = [
    "Flow ID",
    "Src IP",
    "Dst IP",
    "Src Port",
    "Dst Port",
    "Protocol",
    "Timestamp",
]

TIMESTAMP_ALIASES: tuple[str, ...] = ("Timestamp", "timestamp", "Flow Timestamp")
LABEL_ALIASES: tuple[str, ...] = ("Label", "label", "Attack", "Class")

CANONICAL_CLASSES: List[str] = ["Benign", "DoS", "DDoS", "BruteForce"]
ATTACK_CLASSES: List[str] = ["DoS", "DDoS", "BruteForce"]


def build_column_lookup(columns: List[str]) -> Dict[str, str]:
    """Map normalized lower-stripped column names to actual DataFrame column names."""
    return {col.strip().lower(): col for col in columns}


def resolve_column(col_lookup: Dict[str, str], aliases: tuple[str, ...]) -> str | None:
    """Find the matching actual column name for a tuple of candidate aliases."""
    for alias in aliases:
        key = alias.strip().lower()
        if key in col_lookup:
            return col_lookup[key]
    return None


def export_feature_docs() -> List[dict]:
    """Return serializable documentation for all 18 behavioural features."""
    return [
        {
            "index": idx + 1,
            "name": feat.name,
            "category": feat.category,
            "description": feat.description,
            "unit": feat.unit,
        }
        for idx, feat in enumerate(BEHAVIOURAL_FEATURES)
    ]
