"""Streamlit styling helpers: CSS, KPI cards, banners, table decoration."""
from __future__ import annotations

import html

import pandas as pd
import streamlit as st

from .config import SEVERITY_ICONS

TONES = {"neutral": "#22d3ee", "good": "#34d399", "warn": "#fbbf24", "bad": "#f87171",
         "crit": "#f43f5e"}

CSS = """
<style>
:root{--panel:#111a2e;--line:#223052;--muted:#8da2c0;}
.block-container{padding-top:1.3rem;max-width:1500px;}
#MainMenu,footer{visibility:hidden;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d1527,#0a101e);border-right:1px solid var(--line);}
.brand{display:flex;align-items:center;gap:.6rem;margin:.2rem 0 .8rem;}
.brand .logo{font-size:1.9rem;}
.brand .name{font-weight:800;font-size:1.25rem;letter-spacing:.02em;line-height:1.1;}
.brand .name span{color:#22d3ee;}
.brand .tag{font-size:.7rem;color:var(--muted);letter-spacing:.08em;text-transform:uppercase;}
.hero h1{font-size:1.9rem;margin:0 0 .15rem;font-weight:800;}
.hero p{color:var(--muted);margin:0 0 .9rem;}
.kpi{background:var(--panel);border:1px solid var(--line);border-left:4px solid var(--tone);
  border-radius:12px;padding:.85rem 1rem;height:100%;}
.kpi .label{font-size:.7rem;letter-spacing:.09em;text-transform:uppercase;color:var(--muted);}
.kpi .value{font-size:1.85rem;font-weight:750;line-height:1.2;color:var(--tone);}
.kpi .sub{font-size:.76rem;color:var(--muted);}
.banner{border-radius:10px;padding:.65rem .9rem;margin:.2rem 0 1rem;font-size:.88rem;
  border:1px solid var(--c);background:var(--bg);}
.banner b{color:var(--c);}
.pill{display:inline-block;padding:.12rem .55rem;border-radius:999px;font-size:.72rem;
  font-weight:700;letter-spacing:.05em;border:1px solid var(--c);color:var(--c);}
.side-note{font-size:.76rem;color:var(--muted);line-height:1.45;}
.panel-title{font-weight:700;font-size:1rem;margin:.2rem 0 .1rem;}
.panel-sub{color:var(--muted);font-size:.8rem;margin-bottom:.4rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, subtitle: str) -> None:
    st.markdown(f"<div class='hero'><h1>{html.escape(title)}</h1><p>{html.escape(subtitle)}</p></div>",
                unsafe_allow_html=True)


def panel(title: str, sub: str = "") -> None:
    st.markdown(f"<div class='panel-title'>{html.escape(title)}</div>"
                f"<div class='panel-sub'>{html.escape(sub)}</div>", unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "", tone: str = "neutral") -> str:
    c = TONES.get(tone, TONES["neutral"])
    return (f"<div class='kpi' style='--tone:{c}'><div class='label'>{html.escape(label)}</div>"
            f"<div class='value'>{html.escape(str(value))}</div>"
            f"<div class='sub'>{html.escape(sub)}</div></div>")


def kpi_row(items: list[tuple]) -> None:
    """items: (label, value, sub, tone)"""
    for col, item in zip(st.columns(len(items)), items):
        col.markdown(kpi(*item), unsafe_allow_html=True)


def banner(kind: str, title: str, text: str) -> None:
    palette = {"sim": ("#fbbf24", "rgba(251,191,36,.08)"),
               "info": ("#22d3ee", "rgba(34,211,238,.07)"),
               "ok": ("#34d399", "rgba(52,211,153,.07)"),
               "warn": ("#fb923c", "rgba(251,146,60,.08)")}
    c, bg = palette[kind]
    st.markdown(f"<div class='banner' style='--c:{c};--bg:{bg}'><b>{html.escape(title)}</b> "
                f"{html.escape(text)}</div>", unsafe_allow_html=True)


def decorate(df: pd.DataFrame) -> pd.DataFrame:
    """Add a severity icon for display (does not modify the input)."""
    out = df.copy()
    if "Severity" in out:
        out["Severity"] = out["Severity"].map(lambda s: f"{SEVERITY_ICONS.get(s, '')} {s}")
    return out


def table_config() -> dict:
    return {
        "Risk Score": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%.0f"),
        "Threat Probability": st.column_config.NumberColumn("P(attack)", format="%.2f"),
        "Anomaly Score": st.column_config.NumberColumn("Anomaly", format="%.2f"),
        "Timestamp": st.column_config.DatetimeColumn("Time", format="HH:mm:ss.SSS"),
    }
