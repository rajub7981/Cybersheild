import io

import numpy as np
import pandas as pd
import pytest

from src.config import ALL_CLASSES, CANDIDATE_FEATURES, NORMAL
from src.data_generator import generate_dataset
from src.models import evaluate_predictions
from src.preprocessing import DataError, load_flow_csv, normalize_label
from src.recommendations import generate_recommendations
from src.report import build_report_html, build_report_markdown
from src.scoring import compute_risk, overall_risk, severity_from_risk
from src.simulator import TrafficSimulator


# ---- data generation --------------------------------------------------- #
def test_generator_shape_labels_and_reproducibility():
    a = generate_dataset(1000, seed=3)
    b = generate_dataset(1000, seed=3)
    assert len(a) == 1000
    assert set(a["Label"]) <= set(ALL_CLASSES)
    assert all(f in a.columns for f in CANDIDATE_FEATURES)
    pd.testing.assert_frame_equal(a, b)
    assert np.isfinite(a[CANDIDATE_FEATURES].to_numpy()).all()


def test_generator_rejects_bad_input():
    with pytest.raises(ValueError):
        generate_dataset(0)
    with pytest.raises(ValueError):
        generate_dataset(10, class_weights={"Nope": 1})


# ---- loading / preprocessing ------------------------------------------- #
def test_normalize_label_cic_names():
    assert normalize_label("BENIGN") == NORMAL
    assert normalize_label("DDoS") == "DoS/DDoS"
    assert normalize_label("DoS Hulk") == "DoS/DDoS"
    assert normalize_label("FTP-Patator") == "Brute Force"
    assert normalize_label("Web Attack - Brute Force") == "Web Attack"
    assert normalize_label("PortScan") == "Port Scan"
    assert normalize_label("Bot") == "Botnet"
    assert normalize_label("Infiltration") == "Infiltration"


def test_load_csv_handles_cic_style_headers_and_dirty_values():
    df = generate_dataset(200, seed=2)
    df.columns = [" " + c if c in CANDIDATE_FEATURES else c for c in df.columns]  # CIC leading spaces
    df.loc[0, " Flow Bytes/s"] = np.inf
    df["Label"] = df["Label"].replace(NORMAL, "BENIGN")
    buf = io.StringIO(df.to_csv(index=False))
    out, info = load_flow_csv(buf)
    assert info["has_labels"] and not info["missing_features"]
    assert NORMAL in set(out["Label"])


def test_load_csv_errors_are_readable():
    with pytest.raises(DataError):
        load_flow_csv(io.StringIO(""))
    with pytest.raises(DataError):
        load_flow_csv(io.StringIO("a,b\n1,2\n"))


# ---- models ------------------------------------------------------------ #
def test_metrics_are_computed_and_sane(small_detector):
    m = small_detector.metrics["test"]
    for k in ("accuracy", "precision_weighted", "recall_weighted", "f1_weighted"):
        assert 0.5 < m[k] <= 1.0
    cm = np.array(m["confusion"]["matrix"])
    assert cm.sum() == m["n_samples"]
    assert 0 <= m["binary"]["isolation_forest"]["recall"] <= 1


def test_analyze_output_columns_and_bounds(small_detector):
    scored = small_detector.analyze(generate_dataset(500, seed=11))
    assert scored["Risk Score"].between(0, 100).all()
    assert set(scored["Severity"]) <= {"Low", "Medium", "High", "Critical"}
    normal_risk = scored.loc[scored["Label"] == NORMAL, "Risk Score"].mean()
    attack_risk = scored.loc[scored["Label"] != NORMAL, "Risk Score"].mean()
    assert attack_risk > normal_risk + 30  # attacks must score clearly higher
    assert evaluate_predictions(scored)["n_samples"] == 500


def test_analyze_tolerates_missing_columns_and_rejects_garbage(small_detector):
    df = generate_dataset(100, seed=5).drop(columns=["Flow IAT Std", "Down/Up Ratio"])
    assert len(small_detector.analyze(df)) == 100
    with pytest.raises(DataError):
        small_detector.analyze(pd.DataFrame({"x": [1, 2]}))
    with pytest.raises(DataError):
        small_detector.analyze(pd.DataFrame())


# ---- scoring ----------------------------------------------------------- #
def test_severity_bins_and_risk_floor():
    assert list(severity_from_risk([0, 29.9, 30, 59.9, 60, 79.9, 80, 100])) == [
        "Low", "Low", "Medium", "Medium", "High", "High", "Critical", "Critical"]
    one = np.array([1.0])
    zero = np.array([0.0])
    flagged = compute_risk(zero, zero, np.array([0.8]), np.array([True]), np.array([True]))
    unflagged = compute_risk(zero, zero, np.array([0.8]), np.array([False]), np.array([True]))
    assert flagged[0] >= 30 > unflagged[0]
    assert compute_risk(one, one, one, np.array([True]), np.array([False]))[0] == 100


def test_overall_risk_empty_and_clean():
    assert overall_risk(pd.DataFrame(columns=["Risk Score", "Verdict"])) == 0.0


# ---- simulator, recommendations, report -------------------------------- #
def test_simulator_ticks_and_caps(small_detector):
    sim = TrafficSimulator(small_detector, seed=1, max_flows=100)
    sim.configure(30, 0.5, "DoS/DDoS flood")
    for _ in range(6):
        sim.tick()
    assert sim.total_flows == 180 and len(sim.buffer) == 100
    assert (sim.buffer["Origin"] == "Simulated").all()
    assert set(sim.buffer["Label"]) <= {NORMAL, "DoS/DDoS"}
    sim.reset()
    assert sim.total_flows == 0 and sim.buffer.empty


def test_recommendations_and_reports(small_detector):
    scored = small_detector.analyze(generate_dataset(800, seed=21))
    recs = generate_recommendations(scored)
    assert recs and all(r["actions"] for r in recs)
    md = build_report_markdown(scored, small_detector.metrics, None, "test", True)
    assert "Limitations" in md and "does not block" in md and "SYNTHETIC" in md
    html = build_report_html(scored, small_detector.metrics, None, "test", True)
    assert html.startswith("<!doctype html>")


def test_html_report_escapes_untrusted_text(small_detector):
    scored = small_detector.analyze(generate_dataset(400, seed=22))
    scored["Source IP"] = "<script>alert(1)</script>"
    html = build_report_html(scored, small_detector.metrics, None, "<img src=x onerror=1>", False)
    assert "<script>" not in html and "<img src=x" not in html
