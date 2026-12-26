"""Feature policy for NetFlow v3 (NetFlow v3).

Dropped: identifiers (IPs, DNS_QUERY_ID), raw ports (replaced by port classes),
timestamps (kept only as metadata for time blocks), ICMP_IPV4_TYPE (duplicate of
ICMP_TYPE), labels. TTL is dropped by default (defensive choice); it is still
stored in the data pack so that an ablation can switch it back on.
"""

from __future__ import annotations

import numpy as np

NETWORKS = {
    # key: (parquet file name, display name)
    "unsw": ("nf_unsw_nb15_v3", "NF-UNSW-NB15-v3"),
    "ton": ("nf_ton_iot_v3", "NF-ToN-IoT-v3"),
    "bot": ("nf_bot_iot_v3", "NF-BoT-IoT-v3"),
    "cic18": ("nf_cicids2018_v3", "NF-CSE-CIC-IDS2018-v3"),
}

RAW_KEEP = [
    "PROTOCOL", "L7_PROTO",
    "IN_BYTES", "IN_PKTS", "OUT_BYTES", "OUT_PKTS",
    "TCP_FLAGS", "CLIENT_TCP_FLAGS", "SERVER_TCP_FLAGS",
    "FLOW_DURATION_MILLISECONDS", "DURATION_IN", "DURATION_OUT",
    "LONGEST_FLOW_PKT", "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES", "DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES", "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES", "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT", "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES", "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES", "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
    "TCP_WIN_MAX_IN", "TCP_WIN_MAX_OUT",
    "ICMP_TYPE",
    "DNS_QUERY_TYPE", "DNS_TTL_ANSWER",
    "FTP_COMMAND_RET_CODE",
    "SRC_TO_DST_IAT_MIN", "SRC_TO_DST_IAT_MAX", "SRC_TO_DST_IAT_AVG", "SRC_TO_DST_IAT_STDDEV",
    "DST_TO_SRC_IAT_MIN", "DST_TO_SRC_IAT_MAX", "DST_TO_SRC_IAT_AVG", "DST_TO_SRC_IAT_STDDEV",
]
DERIVED = ["SRC_PORT_CLASS", "DST_PORT_CLASS"]
TTL = ["MIN_TTL", "MAX_TTL"]

# Columns stored in the data pack (features + optional TTL).
PACK_FEATURES = RAW_KEEP + DERIVED + TTL

RAW_DROP = [
    "IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT", "L4_DST_PORT",
    "DNS_QUERY_ID", "ICMP_IPV4_TYPE", "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS",
    "Label", "Attack",
]


def feature_names(include_ttl: bool = False) -> list[str]:
    return RAW_KEEP + DERIVED + (TTL if include_ttl else [])


def port_class(port: np.ndarray) -> np.ndarray:
    """0 = well-known (<1024), 1 = registered (<49152), 2 = ephemeral. NaN -> 0."""
    p = np.nan_to_num(np.asarray(port, dtype=np.float64), nan=0.0)
    out = np.zeros(p.shape, dtype=np.float32)
    out[p >= 1024] = 1
    out[p >= 49152] = 2
    return out
