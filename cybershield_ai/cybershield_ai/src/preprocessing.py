"""CSV loading, cleaning, label normalisation and feature selection.

The :class:`FeaturePipeline` is fitted on training data only and then re-used
unchanged for every later dataset (uploads, live simulation) so that the model
always sees features prepared exactly as it was trained.
"""
from __future__ import annotations

from typing import IO, Any

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

from .config import (
    CANDIDATE_FEATURES,
    COLUMN_ALIASES,
    DEFAULT_K_FEATURES,
    LABEL_COLUMN_NAMES,
    MIN_FEATURES_REQUIRED,
    NORMAL,
    RANDOM_STATE,
)


class DataError(ValueError):
    """A problem with user-supplied data that can be explained to the user."""


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
def normalize_label(value: Any) -> str:
    """Map dataset-specific labels (CIC-IDS2017 etc.) onto our class names.

    Unknown labels are kept (cleaned) so a model retrained on a user's data can
    still learn them.
    """
    raw = str(value).strip()
    s = raw.lower().replace("�", "-")
    if s in {"benign", "normal", "0", "legitimate"}:
        return NORMAL
    if any(k in s for k in ("web attack", "xss", "sql injection", "sql_injection")):
        return "Web Attack"
    if "portscan" in s or "port scan" in s:
        return "Port Scan"
    if "patator" in s or "brute" in s:
        return "Brute Force"
    if "ddos" in s or s.startswith("dos") or " dos" in s:
        return "DoS/DDoS"
    if s == "bot" or "botnet" in s:
        return "Botnet"
    return raw


# --------------------------------------------------------------------------- #
# CSV loading
# --------------------------------------------------------------------------- #
def _read_csv(source: str | IO, max_rows: int | None) -> pd.DataFrame:
    try:
        return pd.read_csv(source, nrows=max_rows, low_memory=False)
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source, nrows=max_rows, low_memory=False, encoding="latin-1")


def load_flow_csv(source: str | IO, max_rows: int | None = 200_000) -> tuple[pd.DataFrame, dict]:
    """Load a flow CSV (path or file-like) and standardise its columns.

    Returns ``(dataframe, info)``; raises :class:`DataError` with a readable
    message if the file cannot be used.
    """
    try:
        df = _read_csv(source, max_rows)
    except pd.errors.EmptyDataError as exc:
        raise DataError("The file is empty.") from exc
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise DataError(f"Could not parse the file as CSV: {exc}") from exc
    if df.empty:
        raise DataError("The file contains a header but no rows.")

    # CIC-IDS2017 headers have stray leading spaces ("  Destination Port").
    canonical = {c.lower(): c for c in CANDIDATE_FEATURES}
    canonical.update(COLUMN_ALIASES)
    df.columns = [canonical.get(str(c).strip().lower(), str(c).strip()) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()].copy()  # CIC has duplicated columns

    matched = [f for f in CANDIDATE_FEATURES if f in df.columns]
    missing = [f for f in CANDIDATE_FEATURES if f not in df.columns]
    if len(matched) < MIN_FEATURES_REQUIRED:
        raise DataError(
            f"Only {len(matched)} of the expected flow features were found "
            f"(need at least {MIN_FEATURES_REQUIRED}). Expected CIC-IDS2017-style columns such as: "
            + ", ".join(CANDIDATE_FEATURES[:8]) + ", ..."
        )

    label_col = next((c for c in df.columns if str(c).strip().lower() in LABEL_COLUMN_NAMES), None)
    if label_col is not None:
        df = df.rename(columns={label_col: "Label"}) if label_col != "Label" else df
        df["Label"] = df["Label"].map(normalize_label)
    if "Timestamp" in df.columns:
        df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")

    info = {
        "rows": int(len(df)),
        "matched_features": matched,
        "missing_features": missing,
        "has_labels": label_col is not None,
        "truncated": bool(max_rows is not None and len(df) >= max_rows),
    }
    return df, info


# --------------------------------------------------------------------------- #
# Feature pipeline
# --------------------------------------------------------------------------- #
def _signed_log1p(x: np.ndarray) -> np.ndarray:
    """log1p that tolerates negatives (some CIC columns contain -1)."""
    return np.sign(x) * np.log1p(np.abs(x))


class FeaturePipeline:
    """Clean -> log-scale -> select top-k by mutual information -> standardise."""

    def __init__(self, candidates: list[str] | None = None, k: int = DEFAULT_K_FEATURES):
        self.candidates = list(candidates or CANDIDATE_FEATURES)
        self.k = k

    # -- helpers ----------------------------------------------------------- #
    def _numeric(self, df: pd.DataFrame) -> pd.DataFrame:
        """Candidate columns as floats; missing columns become NaN, inf -> NaN."""
        out = pd.DataFrame(index=df.index)
        for col in self.candidates:
            series = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
            out[col] = series
        return out.astype(float).replace([np.inf, -np.inf], np.nan)

    # -- API --------------------------------------------------------------- #
    def fit(self, df: pd.DataFrame, y: pd.Series) -> "FeaturePipeline":
        X = self._numeric(df)
        self.medians_ = X.median().fillna(0.0)  # used to impute NaN/inf later
        Xs = _signed_log1p(X.fillna(self.medians_).to_numpy())

        # 1) drop constant columns, 2) rank the rest by mutual information.
        usable = np.where(Xs.var(axis=0) > 1e-12)[0]
        if len(usable) == 0:
            raise DataError("None of the flow features contain usable variation.")
        codes, _ = pd.factorize(pd.Series(y).reset_index(drop=True))
        rng = np.random.default_rng(RANDOM_STATE)
        idx = rng.choice(len(Xs), size=min(len(Xs), 20000), replace=False)
        mi = mutual_info_classif(Xs[idx][:, usable], codes[idx], random_state=RANDOM_STATE)

        ranking = pd.DataFrame({
            "feature": [self.candidates[i] for i in usable],
            "mutual_info": mi,
        }).sort_values("mutual_info", ascending=False).reset_index(drop=True)
        self.selected_ = ranking["feature"].head(self.k).tolist()
        ranking["selected"] = ranking["feature"].isin(self.selected_)
        dropped = [c for c in self.candidates if c not in set(ranking["feature"])]
        self.ranking_ = pd.concat(
            [ranking, pd.DataFrame({"feature": dropped, "mutual_info": 0.0, "selected": False})],
            ignore_index=True,
        )
        cols = [self.candidates.index(f) for f in self.selected_]
        self._sel_idx = cols
        self.scaler_ = StandardScaler().fit(Xs[:, cols])
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if not hasattr(self, "scaler_"):
            raise RuntimeError("FeaturePipeline is not fitted.")
        X = self._numeric(df).fillna(self.medians_)
        Xs = _signed_log1p(X.to_numpy())
        return self.scaler_.transform(Xs[:, self._sel_idx])

    def coverage(self, df: pd.DataFrame) -> float:
        """Share of *selected* features actually present in ``df``."""
        present = sum(f in df.columns for f in self.selected_)
        return present / max(len(self.selected_), 1)
