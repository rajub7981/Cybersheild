"""Simulated live traffic.

THIS IS A SIMULATION. Flows are produced by the synthetic generator at a
configurable rate and scored by the real trained models. No network interface
is read and nothing is blocked. The point is to demonstrate how the detection
pipeline behaves on a stream of flows.
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd

from .config import NORMAL
from .data_generator import generate_dataset
from .models import ThreatDetector
from .scoring import overall_risk

SCENARIOS = {
    "Mixed (realistic blend)": {"DoS/DDoS": .30, "Port Scan": .25, "Brute Force": .20,
                                "Botnet": .10, "Web Attack": .15},
    "DoS/DDoS flood": {"DoS/DDoS": 1.0},
    "Port scan": {"Port Scan": 1.0},
    "Brute-force login": {"Brute Force": 1.0},
    "Botnet beaconing": {"Botnet": 1.0},
    "Web attack": {"Web Attack": 1.0},
}


class TrafficSimulator:
    """Generates batches of flows, scores them, and keeps a rolling history."""

    def __init__(self, detector: ThreatDetector, seed: int | None = None,
                 max_flows: int = 3000, max_ticks: int = 300):
        self.detector = detector
        self.rng = np.random.default_rng(seed)
        self.max_flows, self.max_ticks = max_flows, max_ticks
        self.batch_size, self.attack_rate = 25, 0.12
        self.scenario = next(iter(SCENARIOS))
        self.reset()

    def reset(self) -> None:
        self.buffer = pd.DataFrame()
        self.history: list[dict] = []
        self.total_flows = self.total_threats = self.total_anomalies = 0
        self.tick_count = 0

    def configure(self, batch_size: int, attack_rate: float, scenario: str) -> None:
        self.batch_size = int(batch_size)
        self.attack_rate = float(np.clip(attack_rate, 0.0, 0.95))
        self.scenario = scenario if scenario in SCENARIOS else next(iter(SCENARIOS))

    def _class_weights(self) -> dict[str, float]:
        mix = SCENARIOS[self.scenario]
        total = sum(mix.values())
        weights = {k: self.attack_rate * v / total for k, v in mix.items()}
        weights[NORMAL] = 1.0 - self.attack_rate
        return weights

    def tick(self) -> pd.DataFrame:
        """Generate and score one batch; returns the scored batch."""
        batch = generate_dataset(
            self.batch_size, class_weights=self._class_weights(), stealth_frac=0.10,
            rng=self.rng, start_time=datetime.now())
        batch["Origin"] = "Simulated"
        scored = self.detector.analyze(batch)

        self.tick_count += 1
        threats = int((scored["Predicted Class"] != NORMAL).sum())
        anomalies = int(scored["Is Anomaly"].sum())
        self.total_flows += len(scored)
        self.total_threats += threats
        self.total_anomalies += anomalies
        self.buffer = pd.concat([self.buffer, scored], ignore_index=True).tail(self.max_flows)
        self.history.append({
            "Tick": self.tick_count, "Time": datetime.now(),
            "Flows": len(scored), "Suspicious": int((scored["Verdict"] != NORMAL).sum()),
            "Avg Risk": float(scored["Risk Score"].mean()),
            "Max Risk": float(scored["Risk Score"].max()),
            "Threat Level": overall_risk(scored),
        })
        self.history = self.history[-self.max_ticks:]
        return scored
