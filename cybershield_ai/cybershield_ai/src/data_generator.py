"""Synthetic network-flow generator (CIC-IDS2017-style schema).

IMPORTANT: this data is SYNTHETIC. It is produced by statistical profiles that
imitate how each traffic type tends to look at the flow level (packet counts,
inter-arrival times, TCP flags, ...). It is NOT captured network traffic and
model scores obtained on it must not be read as real-world performance.

To make the demo less trivially separable we add a "stealth" fraction: a share
of attack flows is drawn from the *normal* profile (while keeping the attack
label), so some attacks genuinely look like benign traffic and the model has to
make mistakes. All IPs are private (RFC 1918) or documentation (RFC 5737)
addresses, so nothing here refers to real hosts.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from .config import ALL_CLASSES, NORMAL

DEFAULT_CLASS_WEIGHTS = {
    NORMAL: 0.70,
    "DoS/DDoS": 0.10,
    "Port Scan": 0.07,
    "Brute Force": 0.05,
    "Botnet": 0.04,
    "Web Attack": 0.04,
}

# --- Fake-but-plausible addressing (documentation / private ranges only) ----- #
_SERVERS = [f"10.0.0.{i}" for i in range(10, 18)]
_CLIENTS = [f"192.168.1.{i}" for i in range(20, 120)]
_ATTACKER_POOLS = {
    "DoS/DDoS": [f"203.0.113.{i}" for i in range(10, 40)],  # many sources
    "Port Scan": [f"198.51.100.{i}" for i in range(10, 13)],
    "Brute Force": [f"198.51.100.{i}" for i in range(50, 54)],
    "Botnet": ["192.168.1.37", "192.168.1.88", "192.168.1.91"],  # infected hosts
    "Web Attack": [f"203.0.113.{i}" for i in range(100, 104)],
}
_C2_SERVERS = ["198.51.100.201", "198.51.100.202"]

_NORMAL_PORTS = np.array([443, 80, 53, 22, 8080, 3389, 25, 123, 993, 445])
_NORMAL_PORT_P = np.array([0.38, 0.22, 0.15, 0.04, 0.05, 0.02, 0.03, 0.04, 0.03, 0.04])
_WINDOWS = np.array([8192, 29200, 64240, 65535, 32768, 16384, 5840])


def _ln(rng: np.random.Generator, mu: float, sigma: float, n: int) -> np.ndarray:
    """Log-normal draw: network sizes/times are heavy-tailed."""
    return rng.lognormal(mu, sigma, n)


def _f(d: dict) -> dict:
    """Cast every profile array to float so profiles can be mixed freely."""
    return {k: np.asarray(v, dtype=float) for k, v in d.items()}


# --------------------------------------------------------------------------- #
# Per-class behavioural profiles. Each returns the *raw* quantities; derived
# features (rates, means, ratios) are computed once in _assemble().
# --------------------------------------------------------------------------- #
def _p_normal(rng, n):
    fwd = 1 + rng.poisson(7, n)
    bwd = 1 + rng.poisson(8, n)
    total = fwd + bwd
    return _f(dict(
        dport=rng.choice(_NORMAL_PORTS, size=n, p=_NORMAL_PORT_P),
        duration=np.clip(_ln(rng, 11.5, 1.8, n), 1e3, 1.2e8),
        fwd=fwd, bwd=bwd,
        fwd_len=fwd * _ln(rng, 5.0, 0.9, n),
        bwd_len=bwd * _ln(rng, 6.2, 1.0, n),
        syn=rng.choice([0, 1, 2], size=n, p=[0.15, 0.80, 0.05]),
        ack=rng.binomial(total, 0.85),
        psh=rng.binomial(total, 0.25),
        rst=rng.binomial(1, 0.03, n),
        win=rng.choice(_WINDOWS, size=n),
        iat_ratio=_ln(rng, 0.2, 0.5, n),
    ))


def _p_dos(rng, n):
    # 75% high-rate flood, 25% "low-and-slow" (slowloris-like) variant.
    slow = rng.random(n) < 0.25
    fwd = np.where(slow, 2 + rng.poisson(6, n), 1 + np.round(_ln(rng, 3.6, 0.8, n)))
    bwd = np.where(slow, 1 + rng.poisson(1, n), rng.poisson(0.8, n))
    total = fwd + bwd
    duration = np.where(slow, _ln(rng, 16.5, 0.6, n), _ln(rng, 10.0, 1.5, n))
    return _f(dict(
        dport=rng.choice([80, 443, 8080], size=n, p=[0.6, 0.3, 0.1]),
        duration=np.clip(duration, 1e3, 1.2e8),
        fwd=fwd, bwd=bwd,
        fwd_len=fwd * _ln(rng, 3.7, 0.5, n),
        bwd_len=bwd * _ln(rng, 4.0, 0.5, n),
        syn=rng.integers(1, 6, n),
        ack=rng.binomial(total.astype(int), np.where(slow, 0.7, 0.2)),
        psh=rng.binomial(total.astype(int), np.where(slow, 0.5, 0.1)),
        rst=rng.binomial(1, 0.2, n),
        win=rng.choice([256, 512, 1024, 2048, 29200], size=n),
        iat_ratio=np.where(slow, _ln(rng, 0.3, 0.3, n), _ln(rng, -0.3, 0.3, n)),
    ))


def _p_portscan(rng, n):
    fwd = rng.choice([1, 2], size=n, p=[0.9, 0.1])
    bwd = rng.choice([0, 1], size=n, p=[0.4, 0.6])
    random_port = rng.integers(1, 65536, n)
    common_port = rng.choice(_NORMAL_PORTS, size=n)
    return _f(dict(
        dport=np.where(rng.random(n) < 0.7, random_port, common_port),
        duration=np.clip(_ln(rng, 7.5, 1.0, n), 50, 5e5),
        fwd=fwd, bwd=bwd,
        fwd_len=fwd * rng.choice([0, 0, 44], size=n),
        bwd_len=bwd * rng.choice([0, 0, 44], size=n),
        syn=np.ones(n),
        ack=rng.binomial(bwd, 0.2),
        psh=np.zeros(n),
        rst=np.where(bwd > 0, rng.binomial(1, 0.7, n), 0),
        win=rng.choice([1024, 2048, 4096, 1024], size=n),
        iat_ratio=_ln(rng, -1.0, 0.5, n),
    ))


def _p_bruteforce(rng, n):
    fwd = 8 + rng.poisson(8, n)
    bwd = 8 + rng.poisson(8, n)
    total = fwd + bwd
    return _f(dict(
        dport=rng.choice([22, 21, 3389, 23], size=n, p=[0.5, 0.2, 0.2, 0.1]),
        duration=np.clip(_ln(rng, 14.5, 0.7, n), 1e3, 1.2e8),
        fwd=fwd, bwd=bwd,
        fwd_len=fwd * _ln(rng, 4.2, 0.4, n),
        bwd_len=bwd * _ln(rng, 4.6, 0.5, n),
        syn=np.ones(n),
        ack=rng.binomial(total, 0.9),
        psh=rng.binomial(total, 0.55),
        rst=rng.binomial(1, 0.25, n),
        win=rng.choice([29200, 64240, 65535], size=n),
        iat_ratio=_ln(rng, 0.0, 0.4, n),
    ))


def _p_botnet(rng, n):
    # Command-and-control "beaconing": small, regular, long-lived exchanges.
    fwd = 3 + rng.poisson(3, n)
    bwd = 3 + rng.poisson(3, n)
    total = fwd + bwd
    return _f(dict(
        dport=rng.choice([8080, 6667, 443, 4444, 8443], size=n, p=[0.3, 0.2, 0.25, 0.15, 0.1]),
        duration=np.clip(_ln(rng, 16.0, 0.8, n), 1e3, 1.2e8),
        fwd=fwd, bwd=bwd,
        fwd_len=fwd * _ln(rng, 4.5, 0.4, n),
        bwd_len=bwd * _ln(rng, 5.0, 0.6, n),
        syn=np.ones(n),
        ack=rng.binomial(total, 0.9),
        psh=rng.binomial(total, 0.3),
        rst=rng.binomial(1, 0.05, n),
        win=rng.choice([8192, 64240, 65535], size=n),
        iat_ratio=_ln(rng, -1.5, 0.4, n),  # very regular timing
    ))


def _p_web(rng, n):
    fwd = 4 + rng.poisson(6, n)
    bwd = 3 + rng.poisson(5, n)
    total = fwd + bwd
    return _f(dict(
        dport=rng.choice([80, 443, 8080], size=n, p=[0.55, 0.35, 0.10]),
        duration=np.clip(_ln(rng, 12.5, 0.9, n), 1e3, 1.2e8),
        fwd=fwd, bwd=bwd,
        fwd_len=fwd * _ln(rng, 6.2, 0.9, n),  # large request payloads
        bwd_len=bwd * _ln(rng, 6.0, 1.0, n),
        syn=np.ones(n),
        ack=rng.binomial(total, 0.9),
        psh=rng.binomial(total, 0.5),
        rst=rng.binomial(1, 0.08, n),
        win=rng.choice(_WINDOWS, size=n),
        iat_ratio=_ln(rng, 0.3, 0.5, n),
    ))


PROFILES: Mapping[str, Callable] = {
    NORMAL: _p_normal,
    "DoS/DDoS": _p_dos,
    "Port Scan": _p_portscan,
    "Brute Force": _p_bruteforce,
    "Botnet": _p_botnet,
    "Web Attack": _p_web,
}


def _assemble(p: dict) -> pd.DataFrame:
    """Turn raw profile quantities into CIC-IDS2017-style flow features."""
    total = p["fwd"] + p["bwd"]
    total_len = p["fwd_len"] + p["bwd_len"]
    dur = np.maximum(p["duration"], 1.0)  # microseconds, as in CIC-IDS2017
    dur_s = dur / 1e6
    iat_mean = dur / np.maximum(total - 1, 1)
    return pd.DataFrame({
        "Destination Port": p["dport"].astype(int),
        "Flow Duration": dur.round().astype(np.int64),
        "Total Fwd Packets": p["fwd"].astype(int),
        "Total Backward Packets": p["bwd"].astype(int),
        "Total Length of Fwd Packets": p["fwd_len"].round(),
        "Total Length of Bwd Packets": p["bwd_len"].round(),
        "Fwd Packet Length Mean": (p["fwd_len"] / p["fwd"]).round(3),
        "Bwd Packet Length Mean": np.where(
            p["bwd"] > 0, p["bwd_len"] / np.maximum(p["bwd"], 1), 0.0).round(3),
        "Flow Bytes/s": (total_len / dur_s).round(3),
        "Flow Packets/s": (total / dur_s).round(3),
        "Flow IAT Mean": iat_mean.round(3),
        "Flow IAT Std": (iat_mean * p["iat_ratio"]).round(3),
        "Fwd IAT Mean": (dur / np.maximum(p["fwd"] - 1, 1)).round(3),
        "SYN Flag Count": p["syn"].astype(int),
        "ACK Flag Count": p["ack"].astype(int),
        "RST Flag Count": p["rst"].astype(int),
        "PSH Flag Count": p["psh"].astype(int),
        "Average Packet Size": (total_len / total).round(3),
        "Init_Win_bytes_forward": p["win"].astype(int),
        "Down/Up Ratio": (p["bwd"] / p["fwd"]).round(3),
    })


def _pick_ips(rng, name: str, m: int) -> tuple[np.ndarray, np.ndarray]:
    if name == NORMAL:
        return rng.choice(_CLIENTS, m), rng.choice(_SERVERS, m)
    src = rng.choice(_ATTACKER_POOLS[name], m)
    dst = rng.choice(_C2_SERVERS if name == "Botnet" else _SERVERS, m)
    return src, dst


def generate_dataset(
    n_samples: int = 20000,
    class_weights: Mapping[str, float] | None = None,
    stealth_frac: float = 0.08,
    seed: int | None = 42,
    rng: np.random.Generator | None = None,
    start_time: datetime | None = None,
) -> pd.DataFrame:
    """Generate ``n_samples`` labelled synthetic flows.

    Parameters
    ----------
    class_weights : relative share of each class (need not sum to 1).
    stealth_frac  : fraction of *attack* flows whose statistics are drawn from
                    the normal profile (hard-to-detect attacks).
    seed / rng    : pass ``rng`` to continue an existing random stream
                    (used by the live simulator), otherwise ``seed`` is used.
    start_time    : timestamp of the first flow (default fixed for reproducibility).
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    if not 0.0 <= stealth_frac <= 1.0:
        raise ValueError("stealth_frac must be between 0 and 1")

    rng = rng if rng is not None else np.random.default_rng(seed)
    weights = dict(DEFAULT_CLASS_WEIGHTS if class_weights is None else class_weights)
    unknown = set(weights) - set(PROFILES)
    if unknown:
        raise ValueError(f"Unknown classes: {sorted(unknown)}; valid: {ALL_CLASSES}")
    names = [c for c in ALL_CLASSES if weights.get(c, 0) > 0]
    if not names:
        raise ValueError("class_weights must contain at least one positive weight")
    p = np.array([weights[c] for c in names], dtype=float)
    p /= p.sum()
    counts = rng.multinomial(n_samples, p)  # exact per-class counts

    frames, labels, src_ips, dst_ips = [], [], [], []
    for name, m in zip(names, counts):
        if m == 0:
            continue
        m = int(m)
        prof = PROFILES[name](rng, m)
        if name != NORMAL and stealth_frac > 0:
            # "Stealthy" attacks: behave like normal traffic on the wire.
            mask = rng.random(m) < stealth_frac
            if mask.any():
                blend = _p_normal(rng, int(mask.sum()))
                for key, val in blend.items():
                    if key != "dport":  # keep the targeted port
                        prof[key][mask] = val
        frames.append(_assemble(prof))
        labels += [name] * m
        s, d = _pick_ips(rng, name, m)
        src_ips.append(s)
        dst_ips.append(d)

    df = pd.concat(frames, ignore_index=True)
    df["Label"] = labels
    df.insert(0, "Destination IP", np.concatenate(dst_ips))
    df.insert(0, "Source IP", np.concatenate(src_ips))

    # Shuffle, then give the flows increasing timestamps (Poisson-like arrivals).
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    start = start_time or datetime(2026, 1, 1, 9, 0, 0)
    gaps = rng.exponential(0.05, len(df))
    ts = [start + timedelta(seconds=float(s)) for s in np.cumsum(gaps)]
    df.insert(0, "Timestamp", pd.to_datetime(ts))
    return df
