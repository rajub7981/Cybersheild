"""High-level training entry points shared by train.py and the Streamlit app."""
from __future__ import annotations

import json

from .config import METRICS_PATH, MODEL_PATH, SHIFT_SEED, TRAIN_SEED
from .data_generator import generate_dataset
from .models import ThreatDetector, train_detector


def save_detector(detector: ThreatDetector) -> None:
    """Persist the model and a human-readable copy of its metrics."""
    detector.save(MODEL_PATH)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.write_text(json.dumps(detector.metrics, indent=2))


def train_default(
    n_samples: int = 30000,
    stealth_frac: float = 0.08,
    n_estimators: int = 150,
    k_features: int = 16,
    save: bool = True,
) -> ThreatDetector:
    """Train on synthetic data.

    Two evaluations are produced: a normal hold-out split, and a harder
    "stress test" set generated with a different seed and 25% stealthy attacks.
    """
    train_df = generate_dataset(n_samples, stealth_frac=stealth_frac, seed=TRAIN_SEED)
    stress_df = generate_dataset(max(5000, n_samples // 4), stealth_frac=0.25, seed=SHIFT_SEED)
    detector = train_detector(
        train_df, k_features=k_features, n_estimators=n_estimators, shifted_df=stress_df,
        data_source=f"Synthetic CIC-IDS2017-style flows ({n_samples:,} rows, "
                    f"{stealth_frac:.0%} stealth attacks)",
    )
    if save:
        save_detector(detector)
    return detector
