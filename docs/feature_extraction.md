# Feature Extraction Specification (`FEATURE_SCHEMA_VERSION = 1.0.0`)

## Canonical 18 Behavioural Features (`ml/feature_config.py`)

Every offline CIC-IDS2018 training vector and online Raspberry Pi 4 gateway flow vector conforms identically to the following 18 non-negative floating-point features:

| Index | Feature Name | Category | Live Computation (`ml/flow_tracker.py`) |
|---|---|---|---|
| 1 | `Flow Duration` | Duration & Rates | `(last_ts - start_ts) * 1e6` ($\mu\text{s}$, clipped $\ge 1\ \mu\text{s}$) |
| 2 | `Tot Fwd Pkts` | Volume | Packets from flow initiator (first-seen tuple) |
| 3 | `Tot Bwd Pkts` | Volume | Packets from flow responder |
| 4 | `TotLen Fwd Pkts` | Volume | Total IP packet bytes in forward direction |
| 5 | `TotLen Bwd Pkts` | Volume | Total IP packet bytes in backward direction |
| 6 | `Fwd Pkt Len Mean` | Geometry | `TotLen Fwd Pkts / max(1, Tot Fwd Pkts)` |
| 7 | `Bwd Pkt Len Mean` | Geometry | `TotLen Bwd Pkts / Tot Bwd Pkts` (`0` if `Tot Bwd Pkts == 0`) |
| 8 | `Pkt Len Mean` | Geometry | Welford online mean across all flow packets |
| 9 | `Pkt Len Std` | Geometry | Welford population std across all flow packets |
| 10 | `Flow Byts/s` | Duration & Rates | `(TotLen Fwd + TotLen Bwd) / duration_sec` |
| 11 | `Flow Pkts/s` | Duration & Rates | `(Tot Fwd + Tot Bwd) / duration_sec` |
| 12 | `Flow IAT Mean` | Inter-Arrival | Welford online mean of inter-packet $\Delta t$ ($\mu\text{s}$) |
| 13 | `Flow IAT Std` | Inter-Arrival | Welford population std of $\Delta t$ ($\mu\text{s}$) |
| 14 | `Flow IAT Max` | Inter-Arrival | Maximum inter-packet $\Delta t$ ($\mu\text{s}$) |
| 15 | `FIN Flag Cnt` | TCP State | Cumulative TCP packets with `FIN` (`0x01`) set |
| 16 | `SYN Flag Cnt` | TCP State | Cumulative TCP packets with `SYN` (`0x02`) set |
| 17 | `RST Flag Cnt` | TCP State | Cumulative TCP packets with `RST` (`0x04`) set |
| 18 | `ACK Flag Cnt` | TCP State | Cumulative TCP packets with `ACK` (`0x10`) set |

## Packet Parser & Flow Tracking Guarantees

- **Protocols Supported**: Ethernet II, single & QinQ 802.1Q/802.1ad VLAN tags (`0x8100`, `0x88A8`), IPv4 (including fragment detection & IHL validation), IPv6 (with hop/ICMPv6/TCP/UDP header bounds checking).
- **Bidirectional Alignment**: Canonical 5-tuple `(ip_a, port_a, ip_b, port_b, proto)` groups bidirectional request/response packets into a single flow record (separating TCP and UDP), closing immediately on TCP `FIN`/`RST` or after `window_sec = 5.0` / `idle_timeout_sec = 15.0`.
- **CIDR LAN Detection**: Uses stdlib `ipaddress.ip_network` over configurable IPv4/IPv6 CIDR prefixes instead of naive string matching.
- **Known Semantic Difference**: Training flows from CSE-CIC-IDS2018 use CICFlowMeter timeouts up to 120s, whereas the edge gateway caps active windows at `5.0s` for bounded latency. The backend actively reports PSI feature shift via `/api/metrics/drift` to expose resulting OOD distributions.
