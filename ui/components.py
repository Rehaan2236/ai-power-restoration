"""Small reusable HTML/Streamlit building blocks."""
from __future__ import annotations

import html
import inspect

import plotly.graph_objects as go
import streamlit as st


def _stretch(fn) -> dict:
    """Full-width keyword for this Streamlit version (`width` replaced `use_container_width`)."""
    return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}


WIDE = _stretch(st.dataframe)            # also valid for st.button
WIDE_CHART = _stretch(st.plotly_chart)
# toolbar hidden: drag-to-zoom and double-click-to-reset still work, and titles stay unobstructed
PLOTLY_CONFIG = {"displaylogo": False, "displayModeBar": False}

esc = html.escape


def md(markup: str) -> None:
    """Render trusted, locally built HTML (no blank lines, so Markdown leaves it intact)."""
    st.markdown("\n".join(line for line in markup.splitlines() if line.strip()), unsafe_allow_html=True)


def chart(fig: go.Figure, key: str | None = None) -> None:
    """Plot with the app's own dark template (theme=None stops Streamlit overriding it)."""
    st.plotly_chart(fig, theme=None, config=PLOTLY_CONFIG, key=key, **WIDE_CHART)


def section(num: str, title: str, desc: str = "") -> None:
    md(f'<div class="gr-sec"><span class="n">{esc(num)}</span><span class="t">{esc(title)}</span>'
       f'<span class="d">{desc}</span></div>')


def info(markup: str) -> None:
    md(f'<div class="gr-info">{markup}</div>')


def card(title: str, body: str) -> None:
    md(f'<div class="gr-card"><div class="h">{esc(title)}</div>{body}</div>')


def pill(text: str, tone: str) -> str:
    return f'<span class="gr-pill {tone}">{esc(text)}</span>'


def kv(rows: list[tuple[str, str]], prose: bool = False) -> str:
    """Key/value grid; prose=True renders values in the body font instead of monospace."""
    cls = "gr-kv prose" if prose else "gr-kv"
    return f'<div class="{cls}">' + "".join(f'<span class="k">{esc(k)}</span><span class="v">{v}</span>'
                                             for k, v in rows) + "</div>"


def kpi(label: str, value: str, unit: str = "", sub: str = "", tone: str = "") -> str:
    u = f'<span class="unit">{esc(unit)}</span>' if unit else ""
    return (f'<div class="gr-kpi {tone}"><div class="lbl" title="{esc(label)}">{esc(label)}</div>'
            f'<div class="val">{esc(value)}{u}</div><div class="sub" title="{esc(sub)}">{esc(sub) or "&nbsp;"}</div></div>')


def kpi_grid(cards: list[str]) -> None:
    md('<div class="gr-kpis">' + "".join(cards) + "</div>")


def brand() -> None:
    icon = ('<svg width="34" height="34" viewBox="0 0 34 34" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<rect x="0.5" y="0.5" width="33" height="33" rx="7" fill="#0F1A2C" stroke="#1F2F4A"/>'
            '<path d="M6 11h7l3 6h12" stroke="#2CC4AE" stroke-width="2" stroke-linecap="round"/>'
            '<path d="M6 23h7l3-6" stroke="#3AB8E8" stroke-width="2" stroke-linecap="round"/>'
            '<circle cx="6" cy="11" r="2.2" fill="#2CC4AE"/><circle cx="6" cy="23" r="2.2" fill="#3AB8E8"/>'
            '<circle cx="28" cy="17" r="2.6" fill="#F2A93B"/>'
            '<path d="M19.5 8.5l-2.5 4h3l-2.5 4" stroke="#F2A93B" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
            '</svg>')
    md(f'<div class="gr-brand">{icon}<div><div class="name">GRIDRESTORE AI</div>'
       f'<div class="tag">Dynamic Power Restoration</div></div></div>')


def status_badge(label: str, tone: str) -> str:
    return f'<span class="gr-status {tone}"><span class="dot"></span>{esc(label)}</span>'


def side_heading(text: str) -> None:
    md(f'<div class="gr-side-h">{esc(text)}</div>')


def event_log(entries: list[tuple[int | None, str, str, str]]) -> None:
    """entries: (simulated minute or None, kind label, colour css class, message html)."""
    rows = []
    for t, kind, tone, msg in entries:
        ts = "—" if t is None else f"T+{t:03d}"
        rows.append(f'<div class="e"><span class="t">{ts}</span><span class="k {tone}">{esc(kind)}</span>'
                    f'<span class="x">{msg}</span></div>')
    md('<div class="gr-log">' + "".join(rows) + "</div>")


def legend_dummy(fig: go.Figure, name: str, color: str, symbol: str = "circle", size: int = 11,
                 line: bool = False, dash: str | None = None, group: str | None = None) -> None:
    """Legend-only trace (kept off the plot area)."""
    if line:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=name, legendgroup=group,
                                 line=dict(color=color, width=4, dash=dash), hoverinfo="skip"))
    else:
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=name, legendgroup=group,
                                 marker=dict(color=color, symbol=symbol, size=size,
                                             line=dict(color=color, width=1.5)), hoverinfo="skip"))


def style_map(styler, func, subset):
    """Styler.map (pandas >= 2.1) with a fallback to the older applymap."""
    fn = getattr(styler, "map", None) or styler.applymap
    return fn(func, subset=subset)


def left_titles(fig: go.Figure) -> go.Figure:
    """Style make_subplots titles like chart titles: small, muted, left-aligned over each panel."""
    for ann in fig.layout.annotations:
        dom = None
        for ax in fig.layout:
            if ax.startswith("xaxis") and fig.layout[ax].domain and abs(sum(fig.layout[ax].domain) / 2 - ann.x) < 1e-6:
                dom = fig.layout[ax].domain
                break
        if dom:
            ann.update(x=dom[0], xanchor="left", font=dict(size=11.5, color="#8C9DB8"))
    return fig
