"""Reusable layout pieces and the shared chart style."""
from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ASSETS = Path(__file__).resolve().parents[1] / "assets"

# Palette: one accent, neutrals for context, amber only for warnings
ACCENT = "#1B9E57"
ACCENT_SOFT = "#9ED8B6"
INK = "#14171C"
MUTED = "#5B6270"
NEUTRAL = "#A9AEB8"
NEUTRAL_DARK = "#6B7280"
GRID = "#ECEDEA"
WARN = "#C7801A"
DIVERGING = [[0, "#B4462E"], [0.5, "#F7F7F5"], [1, ACCENT]]

PLOTLY_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]}

_tpl = go.layout.Template()
_tpl.layout = go.Layout(
    font=dict(family="Inter, system-ui, -apple-system, Segoe UI, Roboto, sans-serif", size=13, color=INK),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
    colorway=[ACCENT, NEUTRAL_DARK, WARN, "#3B6EA8", NEUTRAL],
    xaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor="#D5D7D2", ticks="", title_standoff=10, automargin=True),
    yaxis=dict(gridcolor=GRID, zerolinecolor=GRID, linecolor="#D5D7D2", ticks="", title_standoff=10, automargin=True),
    margin=dict(l=10, r=24, t=56, b=10),
    title=dict(font=dict(size=15, color=INK), x=0, xanchor="left"),
    hoverlabel=dict(bgcolor="#FFFFFF", font_size=12, bordercolor="#D5D7D2"),
    legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title_text=""),
)
pio.templates["pa"] = _tpl
pio.templates.default = "pa"


def load_css():
    css = (ASSETS / "style.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str = ""):
    st.markdown(f'<div class="pa-eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    if subtitle:
        st.markdown(f'<div class="pa-subtitle">{subtitle}</div>', unsafe_allow_html=True)


def kpi_row(items, accent_first=False):
    """items: list of (label, value, note)."""
    cols = st.columns(len(items))
    for i, (col, (label, value, note)) in enumerate(zip(cols, items)):
        cls = "pa-kpi accent" if (accent_first and i == 0) else "pa-kpi"
        col.markdown(
            f'<div class="{cls}"><div class="pa-kpi-label">{label}</div>'
            f'<div class="pa-kpi-value">{value}</div><div class="pa-kpi-note">{note}</div></div>',
            unsafe_allow_html=True)


def callout(html: str, kind: str = "key"):
    st.markdown(f'<div class="pa-callout {kind}">{html}</div>', unsafe_allow_html=True)


def stat_card(title: str, rows: list[tuple[str, str]], chip: tuple[str, str] | None = None):
    chip_html = f' <span class="pa-chip {chip[1]}">{chip[0]}</span>' if chip else ""
    body = "".join(f'<div class="pa-row"><div class="k">{k}</div><div>{v}</div></div>' for k, v in rows)
    st.markdown(f'<div class="pa-card"><h4>{title}{chip_html}</h4>{body}</div>', unsafe_allow_html=True)


def show(fig, height: int = 380):
    fig.update_layout(height=height)
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG)


def fmt_int(x) -> str:
    return f"{int(round(x)):,}"


def fmt_pct(x, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"
