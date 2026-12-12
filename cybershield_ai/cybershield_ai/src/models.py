"""Machine-learning core: Random Forest classifier + Isolation Forest detector.

* Random Forest  (supervised)   -> which known traffic class a flow resembles.
* Isolation Forest (unsupervised, fitted on NORMAL traffic only)
                                -> how unusual a flow is, even for attack types
                                   the classifier never saw.

All reported metrics are computed on held-out data; nothing is hard-coded.
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from .config import (
    ANOMALOUS,
    ATTACK_CLASSES,
    DEFAULT_K_FEATURES,
    DEFAULT_SEVERITY_WEIGHT,
    NORMAL,
    RANDOM_STATE,
    SEVERITY_WEIGHT,
)
from .preprocessing import DataError, FeaturePipeline, normalize_label
from .scoring import compute_risk, severity_from_risk

MIN_CLASS_ROWS = 10  # classes rarer than this cannot be split into train/test


def _ordered_labels(labels) -> list[str]:
    known = [c for c in [NORMAL, *ATTACK_CLASSES] if c in labels]
    return known + sorted(set(labels) - set(known))


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def _binary(truth: np.ndarray, pred: np.ndarray) -> dict:
    tp = int((truth & pred).sum())
    fp = int((~truth & pred).sum())
    fn = int((truth & ~pred).sum())
    tn = int((~truth & ~pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        "precision": precision, "recall": recall, "f1": f1,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def evaluate_predictions(scored: pd.DataFrame) -> dict:
    """Compute metrics from a *scored* frame that also contains ground-truth ``Label``."""
    y_true = scored["Label"].astype(str).to_numpy()
    y_pred = scored["Predicted Class"].astype(str).to_numpy()
    labels = _ordered_labels(set(y_true) | set(y_pred))

    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    avg = {}
    for kind in ("weighted", "macro"):
        ap, ar, af, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=kind, zero_division=0)
        avg[kind] = (float(ap), float(ar), float(af))

    truth = y_true != NORMAL
    rf_pred = y_pred != NORMAL
    if_pred = scored["Is Anomaly"].to_numpy(dtype=bool)
    return {
        "n_samples": int(len(scored)),
        "accuracy": float((y_true == y_pred).mean()),
        "precision_weighted": avg["weighted"][0], "recall_weighted": avg["weighted"][1],
        "f1_weighted": avg["weighted"][2],
        "precision_macro": avg["macro"][0], "recall_macro": avg["macro"][1],
        "f1_macro": avg["macro"][2],
        "per_class": {
            lab: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                  "support": int(s[i])}
            for i, lab in enumerate(labels)
        },
        "confusion": {
            "labels": labels,
            "matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        },
        # Normal-vs-suspicious view for each detector and for the combination.
        "binary": {
            "random_forest": _binary(truth, rf_pred),
            "isolation_forest": _binary(truth, if_pred),
            "hybrid": _binary(truth, rf_pred | if_pred),
        },
    }


# --------------------------------------------------------------------------- #
# Detector
# --------------------------------------------------------------------------- #
class ThreatDetector:
    """Bundle of feature pipeline + both models + calibration + metadata."""

    def __init__(self, pipeline, rf, iforest, anomaly_ref: dict, data_source: str):
        self.pipeline = pipeline
        self.rf = rf
        self.iforest = iforest
        self.anomaly_ref = anomaly_ref  # {"lo","thr","scale"} from normal training data
        self.data_source = data_source
        self.metrics: dict = {}

    @property
    def classes(self) -> list[str]:
        return [str(c) for c in self.rf.classes_]

    def analyze(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return ``df`` plus prediction, anomaly, risk and severity columns."""
        if df is None or len(df) == 0:
            raise DataError("There are no rows to analyse.")
        if self.pipeline.coverage(df) < 0.5:
            raise DataError(
                "Fewer than half of the features the model needs are present in this data.")

        X = self.pipeline.transform(df)
        proba = self.rf.predict_proba(X)
        classes = np.asarray(self.classes)
        normal_idx = int(np.where(classes == NORMAL)[0][0])
        p_attack = 1.0 - proba[:, normal_idx]
        pred = classes[proba.argmax(axis=1)]

        # Isolation Forest: higher raw value == more anomalous.
        raw = -self.iforest.score_samples(X)
        ref = self.anomaly_ref
        anomaly_score = np.clip((raw - ref["lo"]) / ref["scale"], 0.0, 1.0)
        is_anomaly = raw > ref["thr"]

        # Probability-weighted severity weight of the attack classes.
        w = np.array([0.0 if c == NORMAL else SEVERITY_WEIGHT.get(c, DEFAULT_SEVERITY_WEIGHT)
                      for c in classes])
        exp_w = np.where(p_attack > 1e-9, (proba @ w) / np.maximum(p_attack, 1e-9), 0.0)
        risk = compute_risk(p_attack, np.clip(exp_w, 0, 1), anomaly_score,
                            is_anomaly, pred == NORMAL)

        verdict = np.where(pred != NORMAL, pred, np.where(is_anomaly, ANOMALOUS, NORMAL))
        out = df.drop(columns=[c for c in (
            "Predicted Class", "Verdict", "Threat Probability", "Anomaly Score",
            "Is Anomaly", "Risk Score", "Severity") if c in df.columns]).copy()
        out["Predicted Class"] = pred
        out["Verdict"] = verdict
        out["Threat Probability"] = p_attack.round(4)
        out["Anomaly Score"] = anomaly_score.round(4)
        out["Is Anomaly"] = is_anomaly
        out["Risk Score"] = risk.round(2)
        out["Severity"] = severity_from_risk(risk)
        return out

    def feature_importance(self) -> pd.DataFrame:
        return (pd.DataFrame({"feature": self.pipeline.selected_,
                              "importance": self.rf.feature_importances_})
                .sort_values("importance", ascending=False).reset_index(drop=True))

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: Path) -> "ThreatDetector":
        obj = joblib.load(path)
        if not isinstance(obj, ThreatDetector):
            raise ValueError("Model file does not contain a ThreatDetector.")
        return obj


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_detector(
    df: pd.DataFrame,
    *,
    test_size: float = 0.25,
    k_features: int = DEFAULT_K_FEATURES,
    n_estimators: int = 150,
    seed: int = RANDOM_STATE,
    shifted_df: pd.DataFrame | None = None,
    data_source: str = "user data",
) -> ThreatDetector:
    """Fit both models on ``df`` (needs a ``Label`` column) and evaluate on a hold-out split."""
    t0 = time.time()
    if "Label" not in df.columns:
        raise DataError("Training data needs a 'Label' column.")
    data = df.copy()
    data["Label"] = data["Label"].map(normalize_label)

    counts = data["Label"].value_counts()
    if NORMAL not in counts.index:
        raise DataError("Training data must contain Normal/BENIGN rows.")
    if len(counts) < 2:
        raise DataError("Training data must contain at least one attack class.")
    dropped = counts[counts < MIN_CLASS_ROWS].index.tolist()
    data = data[~data["Label"].isin(dropped)]
    if data["Label"].nunique() < 2 or NORMAL in dropped:
        raise DataError("Not enough rows per class to train (need >= %d each)." % MIN_CLASS_ROWS)

    train, test = train_test_split(
        data, test_size=test_size, stratify=data["Label"], random_state=seed)

    # Feature selection + scaling are fitted on the training split only.
    pipe = FeaturePipeline(k=k_features).fit(train, train["Label"])
    X_train = pipe.transform(train)

    rf = RandomForestClassifier(
        n_estimators=n_estimators, min_samples_leaf=2, class_weight="balanced_subsample",
        n_jobs=-1, random_state=seed,
    ).fit(X_train, train["Label"])

    # Isolation Forest learns what NORMAL looks like.
    X_normal = X_train[(train["Label"] == NORMAL).to_numpy()]
    if len(X_normal) > 60000:
        X_normal = X_normal[np.random.default_rng(seed).choice(len(X_normal), 60000, replace=False)]
    iforest = IsolationForest(
        n_estimators=200, max_samples=256, contamination="auto", n_jobs=-1, random_state=seed,
    ).fit(X_normal)
    raw = -iforest.score_samples(X_normal)
    lo, thr = float(np.median(raw)), float(np.percentile(raw, 99))  # ~1% of normal flagged
    ref = {"lo": lo, "thr": thr, "scale": max(2.0 * (thr - lo), 1e-6)}

    detector = ThreatDetector(pipe, rf, iforest, ref, data_source)
    metrics = {"test": evaluate_predictions(detector.analyze(test))}
    if shifted_df is not None:
        metrics["shifted_test"] = evaluate_predictions(detector.analyze(shifted_df))
    metrics["training"] = {
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "class_counts": {k: int(v) for k, v in data["Label"].value_counts().items()},
        "dropped_classes": dropped,
        "seconds": round(time.time() - t0, 1),
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "sklearn_version": sklearn.__version__,
        "k_features": int(k_features), "n_estimators": int(n_estimators),
        "data_source": data_source,
    }
    metrics["feature_ranking"] = pipe.ranking_.to_dict("records")
    metrics["feature_importance"] = detector.feature_importance().to_dict("records")
    detector.metrics = metrics
    return detector
