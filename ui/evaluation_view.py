"""Tab 7: batch evaluation read from results/ (never re-run inside the app)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from .components import WIDE, card, chart, info, kv, left_titles, md, section
from .theme import AMBER, BORDER, GREY, MUTED, RED, STRATEGY_COLOR, STRATEGY_SHORT, TEAL

RESULTS = Path(__file__).resolve().parent.parent / "results"
METHODS = ["static", "optimizer_no_replan", "full"]


@st.cache_data(show_spinner=False)
def _load(path: str, mtime: float):
    p = Path(path)
    return json.loads(p.read_text()) if p.suffix == ".json" else pd.read_csv(p)


def _read(name: str):
    p = RESULTS / name
    return _load(str(p), p.stat().st_mtime) if p.exists() else None


def render() -> None:
    section("07", "Batch evaluation", "random simulated scenarios · results read from results/")
    s = _read("summary.json")
    if s is None:
        info("<b>No batch results found.</b> <span class='mono'>results/summary.json</span> does not exist. "
             "The evaluation takes about 30 s, so the dashboard never starts it automatically. Generate it from "
             "the project folder with:")
        st.code("python -m restoration.evaluation", language="bash")
        return

    ev = s.get("events", {})
    info(f"<b>{s['scenarios']} random simulated scenarios</b> (seed {s['seed']}): random fault location, demand, "
         f"resource capacities and availability. Mid-restoration events: "
         + ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in ev.items())
         + ". Every strategy runs on the same scenarios. All figures are simulation outputs, not field data.")

    meth = s["methods"]
    rows = []
    for m in METHODS:
        v = meth[m]
        rows.append({"Strategy": v["label"],
                     "Mean weighted ENS": v["mean_weighted_energy_not_served"],
                     "Mean ENS (kWh)": v["mean_energy_not_served_kwh"],
                     "Mean critical restore time (min)": v["mean_critical_restoration_time_min"],
                     "Critical load off until repair (% of scen.)": v["scenarios_with_critical_load_unserved_before_repair_pct"],
                     "Mean utilisation (%)": v["mean_utilisation_pct"],
                     "Mean solve (ms)": v["mean_solve_ms"],
                     "Better vs static (%)": None if m == "static" else v["better_than_static_pct"],
                     "Worse vs static (%)": None if m == "static" else v["worse_than_static_pct"]})
    st.dataframe(pd.DataFrame(rows), hide_index=True, **WIDE, column_config={
        "Mean weighted ENS": st.column_config.NumberColumn(format="%.0f"),
    })

    left, right = st.columns([3, 2], gap="medium")
    with left:
        specs = [("mean_weighted_energy_not_served", "Mean priority-weighted ENS", "{:,.0f}"),
                 ("mean_critical_restoration_time_min", "Mean critical restore time (min)", "{:.1f}"),
                 ("scenarios_with_critical_load_unserved_before_repair_pct", "Critical load off until repair (%)", "{:.1f}"),
                 ("mean_utilisation_pct", "Mean capacity utilisation (%)", "{:.1f}")]
        fig = left_titles(make_subplots(rows=2, cols=2, subplot_titles=[t for _, t, _ in specs],
                                        vertical_spacing=0.2, horizontal_spacing=0.1))
        for i, (k, _, fmt) in enumerate(specs):
            r, c = divmod(i, 2)
            vals = [meth[m][k] for m in METHODS]
            fig.add_trace(go.Bar(x=[STRATEGY_SHORT[m] for m in METHODS], y=vals, showlegend=False,
                                 marker_color=[STRATEGY_COLOR[m] for m in METHODS],
                                 text=[fmt.format(v) for v in vals], textposition="outside", cliponaxis=False,
                                 textfont=dict(size=11, family="Consolas, monospace"),
                                 hovertemplate="%{x}<br>%{y:,.1f}<extra></extra>"), row=r + 1, col=c + 1)
            fig.update_yaxes(range=[0, max(vals) * 1.22], row=r + 1, col=c + 1)
        fig.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10))
        chart(fig, key="batch_bars")
    with right:
        fig = go.Figure()
        cats = [("better_than_static_pct", "Better", TEAL), (None, "Tie", GREY),
                ("worse_than_static_pct", "Worse", RED)]
        for key, name, col in cats:
            ys = []
            for m in ("optimizer_no_replan", "full"):
                b, w = meth[m]["better_than_static_pct"], meth[m]["worse_than_static_pct"]
                ys.append(meth[m][key] if key else round(100 - b - w, 1))
            fig.add_trace(go.Bar(y=[STRATEGY_SHORT["optimizer_no_replan"], STRATEGY_SHORT["full"]], x=ys, name=name, orientation="h",
                                 marker_color=col, text=[f"{v:.1f}%" for v in ys], textposition="inside",
                                 hovertemplate=f"{name}: %{{x:.1f}}% of scenarios<extra></extra>"))
        fig.update_layout(barmode="stack", title="Weighted ENS vs static baseline, per scenario", height=230,
                          xaxis=dict(title="% of scenarios", range=[0, 100]), legend=dict(orientation="h", y=1.18, x=1, xanchor="right"),
                          margin=dict(l=10, r=10, t=36, b=10))
        chart(fig, key="batch_bw")
        df = _read("scenario_results.csv")
        if df is not None:
            w = df.pivot(index="scenario", columns="method", values="weighted_energy_not_served")
            diff = (w["full"] - w["static"])
            nz = diff[diff.abs() > 1e-6]
            f2 = go.Figure(go.Histogram(x=nz, nbinsx=40, marker=dict(color=AMBER, line=dict(color=BORDER, width=0.5)),
                                        hovertemplate="Δ %{x}<br>%{y} scenarios<extra></extra>"))
            f2.add_vline(x=0, line=dict(color=MUTED, dash="dash"))
            f2.update_layout(title=f"Δ weighted ENS, re-plan − static ({len(nz)} non-tied)",
                             height=270, xaxis_title="Δ weighted ENS (negative = re-planning better)",
                             yaxis_title="scenarios", bargap=0.05, margin=dict(l=10, r=10, t=36, b=10))
            chart(f2, key="batch_hist")

    a, b = st.columns(2, gap="medium")
    with a:
        card("What the metrics mean", kv([
            ("Weighted ENS", "Σ weight/kW × kW × hours off, over 180 min. Lower is better."),
            ("ENS (kWh)", "Unweighted energy not served."),
            ("Critical restore time", "When the last affected hospital/emergency load is back (scenarios with one affected)."),
            ("Critical off until repair", "% of those scenarios where a critical load waits for repair."),
            ("Utilisation", "Allocated ÷ usable backup capacity at the end."),
            ("Better / worse", "Share of scenarios where weighted ENS is lower / higher than static."),
        ], prose=True))
    with b:
        dm = _read("detection_metrics.json")
        if dm:
            card("Fault detection (held-out synthetic runs)", kv([
                ("Fault / normal runs", f"{dm['fault_runs']} / {dm['normal_runs']}"),
                ("Detection rate", f"{dm['detection_rate']:.0%}"),
                ("False alarm rate", f"{dm['false_alarm_rate']:.0%}"),
                ("Location accuracy", f"{dm['location_accuracy']:.0%}"),
                ("Fault-type accuracy", f"{dm['fault_type_accuracy']:.0%}"),
            ]) + "<p class='muted' style='margin:8px 0 0 0;font-size:11.5px'>Clean synthetic signatures; this does not "
                 "indicate real-world accuracy.</p>")
        df = _read("scenario_results.csv")
        if df is not None:
            w = df.pivot(index="scenario", columns="method", values="weighted_energy_not_served")
            evs = df[df.method == "static"].set_index("scenario").event
            worse = w.index[w["full"] > w["static"] + 1e-6]
            by_ev = evs[worse].value_counts().to_dict()
            split = ", ".join(f"{k.replace('_', ' ')} {v}" for k, v in by_ev.items()) or "none"
            info(f"<b>Trade-offs.</b> Re-planning lowers the mean weighted ENS, but it is worse than the static "
                 f"baseline in {len(worse)} of {len(w)} scenarios (by event type: {split}), for example when "
                 "re-routing after an event costs switching time. It is not guaranteed to win.")
    st.caption("Regenerate with `python -m restoration.evaluation` (about 30 s). Results are cached by file "
               "modification time and are never recomputed by the dashboard.")
