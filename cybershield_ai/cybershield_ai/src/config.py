"""Central configuration for CyberShield AI.

Everything that other modules need to agree on (feature names, class names,
severity weights, file locations, colours) lives here so there is one place
to change it.
"""
from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"
MODEL_PATH = MODEL_DIR / "cybershield_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
DEMO_DATASET_PATH = DATA_DIR / "demo_traffic.csv"

# --------------------------------------------------------------------------- #
# Reproducibility. Training, the "stress-test" set and the demo set all use
# different seeds so the model is never scored on rows it was trained on.
# --------------------------------------------------------------------------- #
RANDOM_STATE = 42
TRAIN_SEED = 42
SHIFT_SEED = 99
DEMO_SEED = 7

# --------------------------------------------------------------------------- #
# Classes
# --------------------------------------------------------------------------- #
NORMAL = "Normal"
ANOMALOUS = "Anomalous (unclassified)"  # flagged by Isolation Forest only
ATTACK_CLASSES = ["DoS/DDoS", "Port Scan", "Brute Force", "Botnet", "Web Attack"]
ALL_CLASSES = [NORMAL, *ATTACK_CLASSES]

# How damaging we consider a class when computing the risk score (0..1).
# This is a documented, adjustable *policy* choice - not something learned.
SEVERITY_WEIGHT = {
    "DoS/DDoS": 1.0,
    "Botnet": 1.0,
    "Web Attack": 0.85,
    "Brute Force": 0.85,
    "Port Scan": 0.60,
}
DEFAULT_SEVERITY_WEIGHT = 0.80  # for classes that appear only in user datasets

# Risk score (0-100) -> severity label. Upper bounds are exclusive.
SEVERITY_LEVELS = ["Low", "Medium", "High", "Critical"]
SEVERITY_BOUNDS = [30, 60, 80]
ALERT_THRESHOLD = 40  # flows with risk >= this appear in the alert list

# --------------------------------------------------------------------------- #
# Features (CIC-IDS2017 column names after whitespace stripping)
# --------------------------------------------------------------------------- #
CANDIDATE_FEATURES = [
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Fwd IAT Mean",
    "SYN Flag Count",
    "ACK Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "Average Packet Size",
    "Init_Win_bytes_forward",
    "Down/Up Ratio",
]
DEFAULT_K_FEATURES = 16  # how many of the candidates feature-selection keeps
MIN_FEATURES_REQUIRED = 8  # an uploaded CSV must contain at least this many

META_COLUMNS = ["Timestamp", "Source IP", "Destination IP"]

# Column-name variants used by other CICFlowMeter versions (e.g. CSE-CIC-IDS2018)
# mapped onto our canonical names. Keys are lower-case.
COLUMN_ALIASES = {
    "dst port": "Destination Port",
    "tot fwd pkts": "Total Fwd Packets",
    "tot bwd pkts": "Total Backward Packets",
    "totlen fwd pkts": "Total Length of Fwd Packets",
    "totlen bwd pkts": "Total Length of Bwd Packets",
    "fwd pkt len mean": "Fwd Packet Length Mean",
    "bwd pkt len mean": "Bwd Packet Length Mean",
    "flow byts/s": "Flow Bytes/s",
    "flow pkts/s": "Flow Packets/s",
    "syn flag cnt": "SYN Flag Count",
    "ack flag cnt": "ACK Flag Count",
    "rst flag cnt": "RST Flag Count",
    "psh flag cnt": "PSH Flag Count",
    "pkt size avg": "Average Packet Size",
    "init fwd win byts": "Init_Win_bytes_forward",
    "src ip": "Source IP",
    "dst ip": "Destination IP",
    "source ip": "Source IP",
    "destination ip": "Destination IP",
}
LABEL_COLUMN_NAMES = ["label", "class"]

# --------------------------------------------------------------------------- #
# Look & feel (shared by charts and CSS)
# --------------------------------------------------------------------------- #
VERDICT_COLORS = {
    NORMAL: "#34d399",
    "DoS/DDoS": "#f87171",
    "Port Scan": "#fbbf24",
    "Brute Force": "#fb923c",
    "Botnet": "#c084fc",
    "Web Attack": "#60a5fa",
    ANOMALOUS: "#f472b6",
}
SEVERITY_COLORS = {
    "Low": "#34d399",
    "Medium": "#fbbf24",
    "High": "#fb923c",
    "Critical": "#f43f5e",
}
SEVERITY_ICONS = {"Low": "🟢", "Medium": "🟡", "High": "🟠", "Critical": "🔴"}
