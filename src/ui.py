"""Shared Streamlit helpers: theme CSS, cached loaders and chart builders."""
from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .data import DEFAULT_DATA_PATH, ROOT, load_clean
from .models import (METRICS_PATH, MODELS_DIR, load_message_type_model, load_metrics, load_models,
                     load_reaction_model, load_text_models, models_ready)
from .twin import RETRIEVAL_PATH, TwinEngine

INDIGO, TEAL, AMBER, ROSE, SLATE, VIOLET, SKY = "#4F46E5", "#0D9488", "#D97706", "#E11D48", "#64748B", "#7C3AED", "#0284C7"
SEQ = [INDIGO, TEAL, AMBER, ROSE, VIOLET, SKY, SLATE]
CLASS_COLORS = {
    "Accept": TEAL, "Reject": ROSE, "Delay": AMBER,
    "Direct": INDIGO, "Friendly": TEAL, "Playful/Other": AMBER, "Formal": SLATE,
    "Short": INDIGO, "Medium": VIOLET, "Long": SKY,
    "Yes": TEAL, "No": SLATE,
}

CSS = """
<style>
.block-container {padding-top: 3.2rem; max-width: 1250px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.eyebrow {color:#4F46E5; font-weight:700; font-size:0.78rem; letter-spacing:0.12em; text-transform:uppercase; margin-bottom:0.1rem;}
.page-sub {color:#5B6178; font-size:1.02rem; margin-top:-0.4rem; margin-bottom:1.1rem;}
.card {background:#FFFFFF; border:1px solid #E4E6F0; border-radius:14px; padding:1rem 1.15rem; height:100%;}
.card.soft {background:#F7F7FC;}
.card h4 {margin:0 0 0.35rem 0; font-size:1rem;}
.card p {margin:0; color:#4A5068; font-size:0.92rem;}
.kpi {font-size:1.9rem; font-weight:700; color:#1E2235; line-height:1.1;}
.kpi-label {color:#5B6178; font-size:0.85rem;}
.chip {display:inline-block; padding:0.18rem 0.6rem; margin:0.15rem 0.25rem 0.15rem 0; border-radius:999px;
       font-size:0.8rem; font-weight:600; background:#EEF0FF; color:#3730A3; border:1px solid #DCDFFE;}
.chip.teal {background:#E6F6F4; color:#0F766E; border-color:#C7ECE7;}
.chip.amber {background:#FEF3E2; color:#B45309; border-color:#FBE0B8;}
.chip.rose {background:#FDE8EC; color:#BE123C; border-color:#FAD0D9;}
.chip.slate {background:#F1F3F7; color:#475569; border-color:#E2E6EE;}
.pipeline {display:flex; align-items:stretch; gap:0.5rem; flex-wrap:wrap; margin:0.4rem 0 0.8rem 0;}
.pipe-step {flex:1 1 150px; background:#F7F7FC; border:1px solid #E4E6F0; border-radius:12px; padding:0.75rem 0.85rem;}
.pipe-step b {display:block; color:#1E2235; margin-bottom:0.2rem;}
.pipe-step span {color:#5B6178; font-size:0.84rem;}
.pipe-arrow {align-self:center; color:#A5A9C0; font-size:1.4rem;}
.bubble-in {background:#F1F3F7; border-radius:16px 16px 16px 4px; padding:0.6rem 0.85rem; display:inline-block; max-width:95%;}
.bubble-out {background:#4F46E5; color:#FFFFFF; border-radius:16px 16px 4px 16px; padding:0.6rem 0.85rem; display:inline-block; max-width:95%;}
.bubble-real {background:#0D9488; color:#FFFFFF; border-radius:16px 16px 4px 16px; padding:0.6rem 0.85rem; display:inline-block; max-width:95%;}
.muted {color:#6B7089; font-size:0.85rem;}
.alt-reply {border-left:3px solid #DCDFFE; padding:0.35rem 0.75rem; margin:0.35rem 0;}
.phone {width:340px; margin:0 auto; background:#111827; border-radius:42px; padding:14px; box-shadow:0 18px 40px rgba(30,34,53,0.25);}
.screen {background:linear-gradient(160deg,#C7D2FE 0%,#E0E7FF 45%,#F5F3FF 100%); border-radius:30px; padding:18px 12px 22px 12px; min-height:600px;}
.status-bar {display:flex; justify-content:space-between; font-size:0.78rem; font-weight:600; color:#1E2235; padding:0 10px 4px 10px;}
.lock-time {text-align:center; font-size:3.1rem; font-weight:300; color:#1E2235; line-height:1; margin-top:6px;}
.lock-date {text-align:center; font-size:0.85rem; color:#3B3F56; margin-bottom:14px;}
.notif {background:rgba(255,255,255,0.86); border-radius:18px; padding:10px 12px; margin-bottom:10px; font-size:0.85rem; color:#1E2235;}
.notif-head {display:flex; justify-content:space-between; align-items:center; font-size:0.72rem; color:#5B6178; margin-bottom:3px;}
.app-icon {display:inline-block; width:18px; height:18px; border-radius:5px; vertical-align:middle; margin-right:6px; color:#fff; text-align:center; font-size:0.7rem; line-height:18px;}
.notif-sender {font-weight:700;}
.twin-suggest {margin-top:7px; background:#EEF0FF; border-radius:12px; padding:6px 9px;}
.twin-suggest .lbl {font-size:0.68rem; font-weight:700; color:#4F46E5; text-transform:uppercase; letter-spacing:0.06em;}
.mini-chip {display:inline-block; font-size:0.66rem; padding:1px 7px; border-radius:999px; background:#FFFFFF; border:1px solid #DCDFFE; color:#3730A3; margin:3px 3px 0 0;}
.email-card {background:#FFFFFF; border:1px solid #E4E6F0; border-radius:14px; padding:1rem 1.2rem;}
.email-meta {color:#5B6178; font-size:0.85rem; margin-bottom:0.6rem;}
.email-body {white-space:pre-wrap; font-size:0.95rem; color:#1E2235;}
.banner {background:#FEF3E2; border:1px solid #FBE0B8; color:#92400E; border-radius:12px; padding:0.7rem 1rem; font-weight:600; margin-bottom:1rem;}
</style>
"""


def setup_page() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(eyebrow: str, title: str, subtitle: str = "") -> None:
    setup_page()
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="page-sub">{subtitle}</div>', unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text))


def chip(text: str, tone: str = "") -> str:
    return f'<span class="chip {tone}">{esc(text)}</span>'


def tone_for(label: str) -> str:
    return {"Accept": "teal", "Reject": "rose", "Delay": "amber", "Yes": "teal", "No": "slate",
            "High": "rose", "Medium": "amber", "Low": "teal"}.get(label, "")


# ---------------- data / model loading ----------------
def active_data_path() -> Path:
    return Path(st.session_state.get("data_path", DEFAULT_DATA_PATH))


@st.cache_data(show_spinner=False)
def _cached_clean(path: str, mtime: float):
    res = load_clean(path)
    return res.df, res.log


def _data_mtime(p: Path) -> float:
    """Main file + the hand-correction and statements files, so edits to either refresh the cache."""
    from .data import STATEMENTS_PATH
    from .message_type import REVIEW_PATH
    return max(f.stat().st_mtime for f in (p, STATEMENTS_PATH, REVIEW_PATH) if f.exists())


def get_data(path: Path | None = None):
    p = Path(path) if path else active_data_path()
    return _cached_clean(str(p), _data_mtime(p))


@st.cache_data(show_spinner=False)
def _cached_metrics(mtime: float):
    return load_metrics()


def get_metrics():
    return _cached_metrics(METRICS_PATH.stat().st_mtime) if METRICS_PATH.exists() else None


def trained_data_path(metrics: dict) -> Path:
    p = Path(metrics["meta"]["data_path"])
    p = p if p.is_absolute() else ROOT / p
    return p if p.exists() else DEFAULT_DATA_PATH


@st.cache_resource(show_spinner="Loading the twin…")
def _cached_engine(models_mtime: float, data_path: str, data_mtime: float, extra_mtime: float) -> TwinEngine:
    df, _ = _cached_clean(data_path, data_mtime)
    return TwinEngine(df, load_models(), text_models=load_text_models(),
                      message_type_model=load_message_type_model(), reaction_model=load_reaction_model())


def get_engine() -> TwinEngine | None:
    if not models_ready():
        return None
    metrics = get_metrics()
    path = trained_data_path(metrics)
    mt = max(f.stat().st_mtime for f in MODELS_DIR.rglob("*.joblib"))
    extra = RETRIEVAL_PATH.stat().st_mtime if RETRIEVAL_PATH.exists() else 0.0
    return _cached_engine(mt, str(path), _data_mtime(path), extra)


def require_models() -> TwinEngine:
    engine = get_engine()
    if engine is None:
        st.warning("No trained models yet. Open **Train models** and click *Retrain all models* (about a minute).")
        st.page_link("app_pages/3_train.py", label="Go to Train models", icon=":material/model_training:")
        st.stop()
    return engine


# ---------------- charts ----------------
def _style(fig: go.Figure, height: int = 300) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white", paper_bgcolor="white",
        font=dict(family="Inter, Segoe UI, sans-serif", color="#1E2235", size=13),
        showlegend=False,
    )
    if fig.layout.title.text:
        fig.update_layout(title_font=dict(size=15))
    else:
        fig.update_layout(title_text="")
    fig.update_xaxes(gridcolor="#EEF0F6", zeroline=False)
    fig.update_yaxes(gridcolor="#EEF0F6", zeroline=False)
    return fig


def class_balance_fig(series: pd.Series, title: str, height: int = 260) -> go.Figure:
    counts = series.value_counts()
    colors = [CLASS_COLORS.get(c, INDIGO) for c in counts.index]
    fig = go.Figure(go.Bar(x=counts.index.astype(str), y=counts.values, marker_color=colors,
                           text=counts.values, textposition="outside", cliponaxis=False))
    fig.update_layout(title=title)
    fig.update_yaxes(range=[0, counts.max() * 1.18])
    return _style(fig, height)


def prob_fig(probs: dict, height: int = 150) -> go.Figure:
    items = sorted(probs.items(), key=lambda kv: kv[1])
    labels, vals = [k for k, _ in items], [v for _, v in items]
    fig = go.Figure(go.Bar(x=vals, y=labels, orientation="h",
                           marker_color=[CLASS_COLORS.get(lbl, INDIGO) for lbl in labels],
                           text=[f"{v:.0%}" for v in vals], textposition="outside", cliponaxis=False))
    fig.update_xaxes(range=[0, 1.15], tickformat=".0%", showticklabels=False, showgrid=False)
    fig = _style(fig, height)
    fig.update_layout(margin=dict(l=10, r=10, t=8, b=8))
    return fig


def comparison_fig(target: dict, height: int = 340) -> go.Figure:
    fams = sorted(target["families"], key=lambda f: f["cv_macro_f1"])
    base = next(f for f in fams if f["model"].startswith("Baseline"))
    names = [f["model"] for f in fams]
    colors = [INDIGO if f["model"] == target["best_model"] else ("#CBD5E1" if f is base else "#A5B4FC") for f in fams]
    fig = go.Figure()
    fig.add_bar(y=names, x=[f["cv_macro_f1"] for f in fams], orientation="h", marker_color=colors,
                error_x=dict(type="data", array=[f["cv_macro_f1_std"] for f in fams], color="#94A3B8", thickness=1.2),
                text=[f"{f['cv_macro_f1']:.2f}" for f in fams], textposition="inside", insidetextanchor="start",
                name="CV macro-F1")
    fig.add_scatter(y=names, x=[f["test_macro_f1"] for f in fams], mode="markers", name="Test macro-F1",
                    marker=dict(symbol="diamond", size=10, color=AMBER, line=dict(color="white", width=1)))
    fig.add_vline(x=base["cv_macro_f1"], line_dash="dash", line_color=ROSE,
                  annotation_text="baseline", annotation_position="top", annotation_font_color=ROSE)
    fig.update_xaxes(range=[0, 1], title="macro-F1")
    fig = _style(fig, height)
    fig.update_layout(showlegend=True, legend=dict(orientation="h", y=-0.22, x=0), title="Macro-F1 by model")
    return fig


def confusion_fig(target: dict, height: int = 330) -> go.Figure:
    cm = target["test"]["confusion_matrix"]
    labels = target["classes"]
    fig = px.imshow(cm, x=labels, y=labels, text_auto=True, color_continuous_scale=["#FFFFFF", "#C7D2FE", INDIGO],
                    labels=dict(x="Predicted", y="Actual (Sean)", color="count"), aspect="auto")
    fig.update_layout(title=f"Confusion matrix — {target['best_model']} (test set)", coloraxis_showscale=False)
    return _style(fig, height)


def weights_fig(rows: list[dict], color: str, height: int = 260) -> go.Figure:
    rows = rows[::-1]
    fig = go.Figure(go.Bar(x=[r["weight"] for r in rows], y=[r["feature"] for r in rows], orientation="h",
                           marker_color=color))
    fig = _style(fig, height)
    fig.update_layout(margin=dict(l=10, r=10, t=10, b=10))
    return fig


def perm_fig(rows: list[dict], height: int = 330) -> go.Figure:
    rows = sorted(rows, key=lambda r: r["mean"])
    fig = go.Figure(go.Bar(x=[r["mean"] for r in rows], y=[r["feature"] for r in rows], orientation="h",
                           marker_color=TEAL, error_x=dict(type="data", array=[r["std"] for r in rows], color="#94A3B8")))
    fig.update_layout(title="Random Forest permutation importance (drop in test macro-F1)")
    return _style(fig, height)
