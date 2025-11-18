"""Advanced feature engineering for the IDS pipeline.

This module implements:
- Flow-level statistical features
- Behavioral window-based features
- Payload-based features
- Simple graph-style connectivity features

The goal is to provide a rich feature set that can be used by downstream
preprocessing and models. All extractors are defensive: if expected columns
are missing they will fall back to sensible defaults instead of failing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


class FlowFeatureExtractor:
    """Extract statistical features from per-flow records.

    This extractor expects a DataFrame where each row corresponds to a flow.
    It will use whatever subset of the following columns is available:

    - duration
    - fwd_packets, bwd_packets, total_packets
    - fwd_bytes, bwd_bytes, total_bytes
    - packet_sizes or list-valued columns like fwd_packet_sizes / bwd_packet_sizes
    - iat_values or fwd_iat / bwd_iat / flow_iat
    - TCP flag counters if present
    """

    def __init__(self) -> None:
        pass

    @staticmethod
    def _safe_numeric(series: pd.Series, default: float = 0.0) -> pd.Series:
        return pd.to_numeric(series, errors="coerce").fillna(default).astype("float32")

    @staticmethod
    def _list_stats(series: pd.Series, prefix: str) -> pd.DataFrame:
        """Compute min/max/mean/std for a Series of list-like objects."""

        def stats_safe(x: Any) -> np.ndarray:
            if x is None:
                return np.array([0.0, 0.0, 0.0, 0.0], dtype="float32")
            if isinstance(x, (bytes, str)):
                # Treat raw payload/bytes as a sequence of bytes
                if isinstance(x, str):
                    x = x.encode("utf-8", errors="ignore")
                arr = np.frombuffer(x, dtype=np.uint8)
            else:
                try:
                    arr = np.asarray(list(x), dtype="float32")
                except Exception:
                    return np.array([0.0, 0.0, 0.0, 0.0], dtype="float32")

            if arr.size == 0:
                return np.array([0.0, 0.0, 0.0, 0.0], dtype="float32")
            return np.array(
                [
                    float(arr.min()),
                    float(arr.max()),
                    float(arr.mean()),
                    float(arr.std() if arr.size > 1 else 0.0),
                ],
                dtype="float32",
            )

        stats_array = np.vstack(series.apply(stats_safe).values)
        return pd.DataFrame(
            stats_array,
            index=series.index,
            columns=[
                f"{prefix}_min",
                f"{prefix}_max",
                f"{prefix}_mean",
                f"{prefix}_std",
            ],
        )

    def _extract_tcp_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract simple TCP flag statistics if available.

        Supports either individual flag count columns (e.g. `syn_count`) or a
        generic `tcp_flags` column with strings/ints.
        """

        features = pd.DataFrame(index=df.index)

        flag_cols = [
            "fin_count",
            "syn_count",
            "rst_count",
            "psh_count",
            "ack_count",
            "urg_count",
            "ece_count",
            "cwr_count",
        ]
        for col in flag_cols:
            if col in df.columns:
                features[col] = self._safe_numeric(df[col])

        # If we have a combined tcp_flags column (e.g. bitmask or string),
        # we can derive approximate counts; for now we just expose it as-is.
        if "tcp_flags" in df.columns and "syn_count" not in features.columns:
            # Simple heuristic: SYN flag present -> syn_like = 1
            flags = df["tcp_flags"].astype(str).fillna("")
            features["syn_like"] = flags.str.contains("S").astype("float32")

        return features

    def _extract_ip_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract simple IP-level features if available."""

        features = pd.DataFrame(index=df.index)
        for col in ["ttl", "ttl_min", "ttl_max", "ip_header_len", "ip_len"]:
            if col in df.columns:
                features[col] = self._safe_numeric(df[col])
        return features

    def extract(self, flows_df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=flows_df.index)

        # Basic duration
        if "duration" in flows_df.columns:
            features["duration"] = self._safe_numeric(flows_df["duration"])
        else:
            features["duration"] = 1.0  # avoid division-by-zero later

        # Packet and byte counts
        if "fwd_packets" in flows_df.columns:
            features["total_fwd_packets"] = self._safe_numeric(flows_df["fwd_packets"])
        if "bwd_packets" in flows_df.columns:
            features["total_bwd_packets"] = self._safe_numeric(flows_df["bwd_packets"])

        if "total_packets" in flows_df.columns:
            features["total_packets"] = self._safe_numeric(flows_df["total_packets"])
        else:
            fwd = features.get("total_fwd_packets", pd.Series(0.0, index=flows_df.index))
            bwd = features.get("total_bwd_packets", pd.Series(0.0, index=flows_df.index))
            features["total_packets"] = (fwd + bwd).astype("float32")

        if "fwd_bytes" in flows_df.columns:
            features["total_fwd_bytes"] = self._safe_numeric(flows_df["fwd_bytes"])
        if "bwd_bytes" in flows_df.columns:
            features["total_bwd_bytes"] = self._safe_numeric(flows_df["bwd_bytes"])

        if "total_bytes" in flows_df.columns:
            features["total_bytes"] = self._safe_numeric(flows_df["total_bytes"])
        else:
            fwd_b = features.get("total_fwd_bytes", pd.Series(0.0, index=flows_df.index))
            bwd_b = features.get("total_bwd_bytes", pd.Series(0.0, index=flows_df.index))
            features["total_bytes"] = (fwd_b + bwd_b).astype("float32")

        # Packet size statistics
        if "packet_sizes" in flows_df.columns:
            pkt_stats = self._list_stats(flows_df["packet_sizes"], "pkt_size")
            features = pd.concat([features, pkt_stats], axis=1)

        # IAT statistics (support several naming schemes)
        if "iat_values" in flows_df.columns:
            iat_stats = self._list_stats(flows_df["iat_values"], "iat")
            features = pd.concat([features, iat_stats], axis=1)
        else:
            for col, prefix in [
                ("fwd_iat", "fwd_iat"),
                ("bwd_iat", "bwd_iat"),
                ("flow_iat", "flow_iat"),
            ]:
                if col in flows_df.columns:
                    stats_df = self._list_stats(flows_df[col], prefix)
                    features = pd.concat([features, stats_df], axis=1)

        # Rates (packets/sec, bytes/sec)
        duration = features["duration"].replace(0.0, 1e-6)
        features["pkt_rate"] = (features["total_packets"] / duration).astype("float32")
        features["byte_rate"] = (features["total_bytes"] / duration).astype("float32")

        # TCP / IP specific features
        tcp_feats = self._extract_tcp_features(flows_df)
        ip_feats = self._extract_ip_features(flows_df)
        features = pd.concat([features, tcp_feats, ip_feats], axis=1)

        return features


class BehavioralFeatureExtractor:
    """Extract behavioural features over rolling time windows.

    Requires at minimum `timestamp` and `src_ip` columns. Other columns are
    used when available (dst_ip, dst_port, conn_state).
    """

    def __init__(self, window_size: str = "5min") -> None:
        self.window_size = window_size

    def extract(self, flows_df: pd.DataFrame) -> pd.DataFrame:
        if "timestamp" not in flows_df.columns or "src_ip" not in flows_df.columns:
            # Not enough information for behavioural features
            return pd.DataFrame(index=flows_df.index)

        df = flows_df.copy()
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
        df = df.sort_values("timestamp")
        df = df.set_index("timestamp")

        group = df.groupby("src_ip", group_keys=False)

        # Connections to same destination IP
        if "dst_ip" in df.columns:
            conn_to_same_dst = group["dst_ip"].rolling(self.window_size).apply(
                lambda x: x.nunique(), raw=False
            )
        else:
            conn_to_same_dst = pd.Series(0.0, index=df.index)

        # Unique destination ports contacted
        if "dst_port" in df.columns:
            unique_dst_ports = group["dst_port"].rolling(self.window_size).apply(
                lambda x: x.nunique(), raw=False
            )
        else:
            unique_dst_ports = pd.Series(0.0, index=df.index)

        # Connection rate per src_ip
        conn_rate = group["src_ip"].rolling(self.window_size).count()

        # Failed connections if conn_state is available
        if "conn_state" in df.columns:
            failed_mask = df["conn_state"].astype(str).str.contains("fail", case=False)
            failed_df = df[failed_mask]
            failed_group = failed_df.groupby("src_ip", group_keys=False)
            failed_conn = failed_group["src_ip"].rolling(self.window_size).count()
            failed_conn = failed_conn.reindex(df.index).fillna(0.0)
        else:
            failed_conn = pd.Series(0.0, index=df.index)

        # Destination entropy per src_ip
        if "dst_ip" in df.columns:
            def entropy(values: pd.Series) -> float:
                counts = values.value_counts()
                if counts.empty:
                    return 0.0
                p = counts.values.astype("float64")
                p = p / p.sum()
                return float(-(p * np.log2(p + 1e-12)).sum())

            dst_entropy = group["dst_ip"].rolling(self.window_size).apply(
                entropy, raw=False
            )
        else:
            dst_entropy = pd.Series(0.0, index=df.index)

        features = pd.DataFrame(
            {
                "conn_to_same_dst": conn_to_same_dst,
                "unique_dst_ports": unique_dst_ports,
                "conn_rate": conn_rate,
                "failed_conn": failed_conn,
                "dst_entropy": dst_entropy,
            }
        )

        # Align back to original index order
        features = features.reset_index().set_index(df.index.name)
        features = features.sort_index()
        features = features.reindex(flows_df.set_index("timestamp").index)
        features.index = flows_df.index
        return features


class PayloadFeatureExtractor:
    """Extract features from packet payloads.

    Expects a `payload` column containing either bytes, strings, or a list of
    bytes/strings per flow.
    """

    def __init__(self, max_bytes: int = 256, use_ngrams: bool = False) -> None:
        self.max_bytes = max_bytes
        self.use_ngrams = use_ngrams

    def _concat_payload(self, payload_list: Any) -> bytes:
        if payload_list is None:
            return b""
        if isinstance(payload_list, (bytes, bytearray)):
            return bytes(payload_list[: self.max_bytes])
        if isinstance(payload_list, str):
            return payload_list.encode("utf-8", errors="ignore")[: self.max_bytes]
        # Assume iterable of bytes/strings
        chunks: List[bytes] = []
        try:
            for p in payload_list:
                if isinstance(p, bytes):
                    chunks.append(p)
                elif isinstance(p, str):
                    chunks.append(p.encode("utf-8", errors="ignore"))
        except TypeError:
            return b""
        data = b"".join(chunks)
        return data[: self.max_bytes]

    def _entropy(self, data: bytes) -> float:
        if not data:
            return 0.0
        counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
        p = counts.astype("float64")
        p = p / (p.sum() + 1e-12)
        mask = p > 0
        return float(-(p[mask] * np.log2(p[mask])).sum())

    def _printable_ratio(self, data: bytes) -> float:
        if not data:
            return 0.0
        arr = np.frombuffer(data, dtype=np.uint8)
        printable = ((arr >= 32) & (arr <= 126)).sum()
        return float(printable / len(arr))

    def extract(self, flows_df: pd.DataFrame) -> pd.DataFrame:
        if "payload" not in flows_df.columns:
            return pd.DataFrame(index=flows_df.index)

        features = pd.DataFrame(index=flows_df.index)

        def features_for_row(payload: Any) -> Dict[str, float]:
            data = self._concat_payload(payload)
            if not data:
                return {
                    "payload_length": 0.0,
                    "payload_entropy": 0.0,
                    "printable_ratio": 0.0,
                }
            return {
                "payload_length": float(len(data)),
                "payload_entropy": self._entropy(data),
                "printable_ratio": self._printable_ratio(data),
            }

        rows = flows_df["payload"].apply(features_for_row)
        for col in ["payload_length", "payload_entropy", "printable_ratio"]:
            features[col] = rows.apply(lambda d: d[col]).astype("float32")

        return features


class GraphFeatureExtractor:
    """Simple graph-style connectivity features.

    This does *not* depend on external graph libraries. It computes basic
    degree-like statistics using groupby counts.
    """

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled

    def extract(self, flows_df: pd.DataFrame) -> pd.DataFrame:
        if not self.enabled:
            return pd.DataFrame(index=flows_df.index)

        if "src_ip" not in flows_df.columns or "dst_ip" not in flows_df.columns:
            return pd.DataFrame(index=flows_df.index)

        df = flows_df
        features = pd.DataFrame(index=df.index)

        # Degree of source and destination nodes
        src_degree = df.groupby("src_ip")["dst_ip"].transform("count").astype("float32")
        dst_degree = df.groupby("dst_ip")["src_ip"].transform("count").astype("float32")

        # Number of flows between src-dst pair
        pair_counts = df.groupby(["src_ip", "dst_ip"]).size().rename("pair_count")
        pair_counts = pair_counts.reset_index().set_index(["src_ip", "dst_ip"]).pair_count
        pair_counts = df.set_index(["src_ip", "dst_ip"]).index.map(pair_counts).astype("float32")

        features["src_degree"] = src_degree
        features["dst_degree"] = dst_degree
        features["pair_count"] = pair_counts

        return features


@dataclass
class NetworkFeatureExtractor:
    """Master feature extractor orchestrating all feature types."""

    window_size: str = "5min"
    max_payload_bytes: int = 256
    use_graph_features: bool = False
    use_payload_features: bool = True

    def __post_init__(self) -> None:
        self.flow_extractor = FlowFeatureExtractor()
        self.behavioral_extractor = BehavioralFeatureExtractor(window_size=self.window_size)
        self.payload_extractor = (
            PayloadFeatureExtractor(max_bytes=self.max_payload_bytes)
            if self.use_payload_features
            else None
        )
        self.graph_extractor = (
            GraphFeatureExtractor(enabled=self.use_graph_features)
            if self.use_graph_features
            else None
        )

    def _pcap_to_flows(self, pcap_path: str) -> pd.DataFrame:
        """Convert PCAP to flow-level DataFrame.

        This is a placeholder; PCAP parsing is highly environment-specific and
        is intentionally left for the user to implement using tools like
        scapy, tshark, or custom NetFlow exporters.
        """

        raise NotImplementedError(
            "PCAP parsing is not implemented. Provide pre-aggregated flow CSVs "
            "or extend NetworkFeatureExtractor._pcap_to_flows yourself."
        )

    def _combine_features(self, parts: List[Optional[pd.DataFrame]]) -> pd.DataFrame:
        valid_parts = [p for p in parts if p is not None and not p.empty]
        if not valid_parts:
            return pd.DataFrame()
        # Align on index
        df = valid_parts[0]
        for part in valid_parts[1:]:
            df = df.join(part, how="left")
        df = df.fillna(0.0)
        return df.astype("float32")

    def extract_features(self, data, data_format: str = "csv") -> pd.DataFrame:
        """Extract all configured feature types from the input.

        Args:
            data: Pandas DataFrame (for CSV / NetFlow) or PCAP path
            data_format: 'csv', 'pcap', or 'netflow'
        """

        if data_format.lower() == "pcap":
            flows = self._pcap_to_flows(str(data))
        else:
            if not isinstance(data, pd.DataFrame):
                raise TypeError(
                    "For data_format='csv' or 'netflow', `data` must be a pandas DataFrame."
                )
            flows = data

        flow_features = self.flow_extractor.extract(flows)
        behavioral_features = self.behavioral_extractor.extract(flows)

        payload_features = (
            self.payload_extractor.extract(flows) if self.payload_extractor is not None else None
        )
        graph_features = (
            self.graph_extractor.extract(flows) if self.graph_extractor is not None else None
        )

        all_features = self._combine_features(
            [flow_features, behavioral_features, payload_features, graph_features]
        )
        return all_features
