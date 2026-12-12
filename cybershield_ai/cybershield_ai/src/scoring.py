"""Threat severity scoring.

Risk score (0-100) per flow
---------------------------
    risk = 100 * ( 0.55 * P(attack) * w_class      # how likely, weighted by how damaging
                 + 0.25 * P(attack)                # raw model confidence
                 + 0.20 * anomaly_score )          # how unusual the flow is

* P(attack)      = 1 - RandomForest probability of "Normal".
* w_class        = probability-weighted severity weight of the attack classes
                   (see config.SEVERITY_WEIGHT - a documented policy choice).
* anomaly_score  = Isolation Forest score rescaled to 0-1.

A flow that the Random Forest calls "Normal" but the Isolation Forest flags as
an outlier gets a floor of ``30 + 25 * anomaly_score`` (Medium) so that unknown
patterns are surfaced for a human to look at.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ALERT_THRESHOLD, NORMAL, SEVERITY_BOUNDS, SEVERITY_LEVELS


def compute_risk(
    p_attack: np.ndarray,
    class_weight: np.ndarray,
    anomaly_score: np.ndarray,
    is_anomaly: np.ndarray,
    pred_is_normal: np.ndarray,
) -> np.ndarray:
    """Vectorised risk score in [0, 100]."""
    risk = 100.0 * (0.55 * p_attack * class_weight + 0.25 * p_attack + 0.20 * anomaly_score)
    floor = 30.0 + 25.0 * anomaly_score
    risk = np.where(is_anomaly & pred_is_normal, np.maximum(risk, floor), risk)
    return np.clip(risk, 0.0, 100.0)


def severity_from_risk(risk) -> np.ndarray:
    """Map risk score(s) to Low / Medium / High / Critical."""
    idx = np.digitize(np.asarray(risk, dtype=float), SEVERITY_BOUNDS)
    return np.asarray(SEVERITY_LEVELS)[idx]


def severity_label(risk: float) -> str:
    return str(severity_from_risk(np.array([risk]))[0])


def overall_risk(scored: pd.DataFrame) -> float:
    """Single 0-100 "threat level" for a batch of flows.

    Blends (a) the mean of the highest-risk 5% of flows with (b) the share of
    suspicious flows, saturating at 20%. Either a few severe flows or a broad
    suspicious share will raise the level.
    """
    if scored.empty:
        return 0.0
    risks = np.sort(scored["Risk Score"].to_numpy())[::-1]
    top_n = max(1, int(np.ceil(0.05 * len(risks))))
    top_mean = float(risks[:top_n].mean())
    share = float((scored["Verdict"] != NORMAL).mean())
    return float(np.clip(0.5 * top_mean + 0.5 * 100.0 * min(1.0, 5.0 * share), 0, 100))


def alert_frame(scored: pd.DataFrame, threshold: float = ALERT_THRESHOLD) -> pd.DataFrame:
    """Flows at or above ``threshold`` risk, highest risk first."""
    out = scored[scored["Risk Score"] >= threshold]
    return out.sort_values("Risk Score", ascending=False)
