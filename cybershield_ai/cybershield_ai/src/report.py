"""Downloadable security analysis report (Markdown and self-contained HTML)."""
from __future__ import annotations

import html
from datetime import datetime

import pandas as pd

from .config import ALERT_THRESHOLD, NORMAL, SEVERITY_LEVELS
from .recommendations import generate_recommendations, global_recommendations
from .scoring import alert_frame, overall_risk, severity_label

LIMITATIONS = [
    "CyberShield AI is a detection and analysis tool. It does not block, filter or modify network traffic.",
    "Scores come from statistical models; they can produce false positives and false negatives and should be reviewed by a human analyst.",
    "Models trained on synthetic data demonstrate the method only; their metrics do not predict performance on a real network.",
    "Risk scores combine model outputs with a documented severity-weight policy (see src/scoring.py).",
]
ALERT_COLS = ["Timestamp", "Source IP", "Destination IP", "Destination Port", "Verdict",
              "Risk Score", "Severity"]


def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_None_\n"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |")
    return "\n".join(lines) + "\n"


def _build_sections(scored: pd.DataFrame, model_metrics: dict | None,
                    eval_metrics: dict | None, source_name: str, synthetic: bool) -> dict:
    """Compute every table once so Markdown and HTML renderers stay in sync."""
    level = overall_risk(scored)
    dist = scored["Verdict"].value_counts().rename_axis("Verdict").reset_index(name="Flows")
    dist["Share"] = (dist["Flows"] / len(scored) * 100).round(2).astype(str) + "%"
    sev = (scored["Severity"].value_counts().reindex(SEVERITY_LEVELS, fill_value=0)
           .rename_axis("Severity").reset_index(name="Flows"))
    sus = scored[scored["Verdict"] != NORMAL]
    sources = pd.DataFrame()
    if "Source IP" in sus.columns and not sus.empty:
        sources = (sus.groupby("Source IP").agg(Flows=("Verdict", "size"),
                                                MaxRisk=("Risk Score", "max"),
                                                Types=("Verdict", lambda v: ", ".join(sorted(set(v)))))
                   .sort_values(["MaxRisk", "Flows"], ascending=False).head(10).reset_index())
        sources["MaxRisk"] = sources["MaxRisk"].round(1)
    alerts = alert_frame(scored, ALERT_THRESHOLD)
    top_alerts = alerts[[c for c in ALERT_COLS if c in alerts.columns]].head(15).copy()
    if "Timestamp" in top_alerts:
        top_alerts["Timestamp"] = top_alerts["Timestamp"].astype(str).str.slice(0, 23)

    perf = []
    for title, m in (("Held-out test set at training time", (model_metrics or {}).get("test")),
                     ("Stress test (extra stealthy attacks)", (model_metrics or {}).get("shifted_test")),
                     ("This dataset (using its ground-truth labels)", eval_metrics)):
        if m:
            perf.append({"Evaluation": title, "Rows": m["n_samples"],
                         "Accuracy": round(m["accuracy"], 4),
                         "Precision (wtd)": round(m["precision_weighted"], 4),
                         "Recall (wtd)": round(m["recall_weighted"], 4),
                         "F1 (wtd)": round(m["f1_weighted"], 4)})
    return {
        "level": level, "level_label": severity_label(level), "dist": dist, "sev": sev,
        "sources": sources, "alerts": top_alerts, "n_alerts": len(alerts),
        "recs": generate_recommendations(scored), "global": global_recommendations(scored, synthetic),
        "perf": pd.DataFrame(perf), "n": len(scored), "n_threat": int((scored["Predicted Class"] != NORMAL).sum()),
        "n_anom": int((scored["Verdict"] == "Anomalous (unclassified)").sum()),
    }


def build_report_markdown(scored, model_metrics, eval_metrics, source_name: str, synthetic: bool) -> str:
    s = _build_sections(scored, model_metrics, eval_metrics, source_name, synthetic)
    out = [
        "# CyberShield AI - Security Analysis Report", "",
        f"- **Generated:** {datetime.now():%Y-%m-%d %H:%M}",
        f"- **Data source:** {source_name}" + (" (SYNTHETIC / SIMULATED - not real network traffic)" if synthetic else ""),
        f"- **Flows analysed:** {s['n']:,}",
        f"- **Overall threat level:** {s['level']:.0f}/100 ({s['level_label']})",
        f"- **Classified threats:** {s['n_threat']:,} | **Anomaly-only flags:** {s['n_anom']:,} | **Alerts (risk >= {ALERT_THRESHOLD}):** {s['n_alerts']:,}",
        "", "## Threat distribution", "", _md_table(s["dist"]),
        "## Severity distribution", "", _md_table(s["sev"]),
        "## Top suspicious sources", "", _md_table(s["sources"]),
        "## Highest-risk alerts", "", _md_table(s["alerts"]),
        "## Recommendations", "",
    ]
    out += [f"- {t}" for t in s["global"]] + [""]
    for r in s["recs"]:
        out += [f"### {r['threat']} - priority {r['priority']}",
                f"{r['flows']:,} flows, max risk {r['max_risk']:.0f}, average {r['avg_risk']:.0f}. {r['summary']}", ""]
        if r["top_sources"]:
            out.append("Top sources: " + ", ".join(f"{ip} ({c})" for ip, c in r["top_sources"]))
        if r["top_ports"]:
            out.append("Top ports: " + ", ".join(f"{p} ({c})" for p, c in r["top_ports"]))
        out += [""] + [f"- {a}" for a in r["actions"]] + [""]
    out += ["## Model performance (measured, not assumed)", "", _md_table(s["perf"]) if len(s["perf"]) else "_No labelled evaluation available._\n",
            "## Limitations", ""] + [f"- {t}" for t in LIMITATIONS]
    return "\n".join(out) + "\n"


def build_report_html(scored, model_metrics, eval_metrics, source_name: str, synthetic: bool) -> str:
    """Self-contained, print-friendly HTML. All dynamic text is HTML-escaped."""
    s = _build_sections(scored, model_metrics, eval_metrics, source_name, synthetic)
    e = html.escape

    def tbl(df):
        return "<p><i>None</i></p>" if df.empty else df.to_html(index=False, border=0, classes="t", escape=True)

    parts = [f"<h1>CyberShield AI &mdash; Security Analysis Report</h1>"
             f"<p class='meta'>Generated {datetime.now():%Y-%m-%d %H:%M} &middot; Source: {e(source_name)}</p>"]
    if synthetic:
        parts.append("<p class='warn'>This report was produced from SYNTHETIC / SIMULATED data, not real network traffic.</p>")
    parts.append(f"<div class='kpis'><div><b>{s['n']:,}</b>flows analysed</div>"
                 f"<div><b>{s['level']:.0f}/100</b>threat level ({e(s['level_label'])})</div>"
                 f"<div><b>{s['n_threat']:,}</b>classified threats</div>"
                 f"<div><b>{s['n_anom']:,}</b>anomaly-only flags</div>"
                 f"<div><b>{s['n_alerts']:,}</b>alerts</div></div>")
    parts += ["<h2>Threat distribution</h2>", tbl(s["dist"]), "<h2>Severity distribution</h2>", tbl(s["sev"]),
              "<h2>Top suspicious sources</h2>", tbl(s["sources"]), "<h2>Highest-risk alerts</h2>", tbl(s["alerts"]),
              "<h2>Recommendations</h2><ul>" + "".join(f"<li>{e(t)}</li>" for t in s["global"]) + "</ul>"]
    for r in s["recs"]:
        parts.append(f"<h3>{e(r['threat'])} <span class='pri'>{e(r['priority'])}</span></h3>"
                     f"<p>{r['flows']:,} flows &middot; max risk {r['max_risk']:.0f} &middot; avg {r['avg_risk']:.0f}. {e(r['summary'])}</p>")
        if r["top_sources"]:
            parts.append("<p><b>Top sources:</b> " + e(", ".join(f"{ip} ({c})" for ip, c in r["top_sources"])) + "</p>")
        parts.append("<ul>" + "".join(f"<li>{e(a)}</li>" for a in r["actions"]) + "</ul>")
    parts += ["<h2>Model performance (measured, not assumed)</h2>",
              tbl(s["perf"]) if len(s["perf"]) else "<p><i>No labelled evaluation available.</i></p>",
              "<h2>Limitations</h2><ul>" + "".join(f"<li>{e(t)}</li>" for t in LIMITATIONS) + "</ul>"]
    css = ("body{font-family:Segoe UI,Arial,sans-serif;max-width:920px;margin:2rem auto;color:#1b2333;line-height:1.5;padding:0 1rem}"
           "h1{border-bottom:3px solid #0891b2;padding-bottom:.3rem}h2{margin-top:2rem;color:#0e7490}"
           ".meta{color:#667}.warn{background:#fff7e0;border:1px solid #f5c542;padding:.5rem .8rem;border-radius:6px}"
           ".kpis{display:flex;gap:.6rem;flex-wrap:wrap}.kpis div{flex:1;min-width:120px;background:#f1f6f9;border-radius:8px;padding:.6rem;font-size:.8rem;color:#556}"
           ".kpis b{display:block;font-size:1.4rem;color:#0e7490}"
           "table.t{border-collapse:collapse;width:100%;font-size:.85rem}table.t th{background:#0e7490;color:#fff;text-align:left}"
           "table.t td,table.t th{padding:.35rem .5rem;border-bottom:1px solid #dde}.pri{font-size:.7rem;background:#e0f2f7;padding:.1rem .5rem;border-radius:99px}")
    return f"<!doctype html><html><head><meta charset='utf-8'><title>CyberShield AI Report</title><style>{css}</style></head><body>{''.join(parts)}</body></html>"
