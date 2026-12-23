"""Tab 2: IsolationForest anomaly scores and RandomForest fault classification."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from restoration.network import SEGMENTS
from restoration.sensors import true_labels

from .components import WIDE, card, chart, esc, info, kv, left_titles, pill, section, style_map
from .context import Scenario
from .theme import AMBER, BORDER, CYAN, MUTED, RED, SURFACE, TEAL, TEXT

RESULTS = Path(__file__).resolve().parent.parent / "results"
CLASS_TONE = {"short_circuit": "red", "open_conductor": "red", "downstream_outage": "grey",
              "upstream_supplied": "teal", "normal": "teal"}
CLASS_COLOR = {"short_circuit": RED, "open_conductor": RED, "downstream_outage": MUTED,
               "upstream_supplied": TEAL, "normal": TEAL}


def _vmarkers(fig, sc: Scenario, row=None, label=True):
    kw = dict(row=row, col=1) if row else {}
    fig.add_vline(x=sc.fault_minute, line=dict(color=RED, dash="dash", width=1.5), **kw)
    if sc.det.event_minute is not None and sc.det.event_minute != sc.fault_minute:
        fig.add_vline(x=sc.det.event_minute, line=dict(color=CYAN, dash="dot", width=1.5), **kw)


def render(sc: Scenario) -> None:
    det = sc.det
    section("02", "Fault detection", "two ML stages on synthetic minute-by-minute sensor data")

    # ---- top: injected vs predicted
    truth = true_labels([{"segment": sc.fault_segment, "type": sc.fault_type, "minute": sc.fault_minute}])
    tbl = det.segment_table.set_index("segment")
    c1, c2, c3 = st.columns(3)
    with c1:
        card("Injected fault (ground truth)", kv([
            ("Segment", f'<span class="c-red">{esc(sc.fault_segment)}</span>'),
            ("Type", esc(sc.fault_type.replace("_", " "))),
            ("Sensor minute", str(sc.fault_minute)),
            ("Demand / noise seed", str(sc.seed)),
        ]))
    with c2:
        if det.event_minute is None:
            body = "<p>No anomaly persisted for three consecutive minutes. No event window to classify.</p>"
        else:
            iso = det.minute_scores
            n_flag = int(iso[iso.minute.between(det.event_minute, det.event_minute + 10)].groupby("segment").flagged.any().sum())
            body = kv([
                ("Anomaly first persists", f"minute {det.event_minute}"),
                ("Delay vs injection", f"{det.event_minute - sc.fault_minute:+d} min"),
                ("Segments flagged", f"{n_flag} of {len(SEGMENTS)} (event window)"),
                ("Contamination", "0.2% (model setting)"),
            ])
        card("Stage 1 · IsolationForest", body)
    with c3:
        if det.faulted_segments:
            s0 = det.faulted_segments[0]
            pred = tbl.predicted[s0]
            ok_seg = det.faulted_segments == [sc.fault_segment]
            ok_type = ok_seg and pred == sc.fault_type
            verdict = pill("MATCHES INJECTED FAULT", "teal") if ok_type else pill("DIFFERS FROM INJECTED FAULT", "amber")
            body = kv([
                ("Predicted segment", f'<span class="c-red">{esc(", ".join(det.faulted_segments))}</span>'),
                ("Predicted type", esc(pred.replace("_", " "))),
                ("RF vote share", f"{tbl.confidence[s0]:.2f}"),
                ("Comparison", verdict),
            ])
        else:
            body = "<p>No segment classified as short circuit or open conductor.</p>"
        card("Stage 2 · RandomForest", body)

    # ---- heatmap + traces
    left, right = st.columns([3, 2], gap="medium")
    scores = det.minute_scores
    with left:
        sub = scores[scores.minute >= 50]
        heat = sub.pivot(index="segment", columns="minute", values="anomaly_score").reindex(SEGMENTS[::-1])
        flagged = sub[sub.flagged]
        fig = go.Figure(go.Heatmap(
            z=heat.values, x=heat.columns, y=heat.index,
            colorscale=[[0, SURFACE], [0.45, "#1E3A5F"], [0.7, AMBER], [1, RED]],
            colorbar=dict(title=dict(text="score", side="right"), thickness=10, len=0.9, outlinewidth=0,
                          tickfont=dict(color=MUTED, size=10)),
            hovertemplate="Segment %{y}<br>Minute %{x}<br>Anomaly score %{z:.3f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=flagged.minute, y=flagged.segment, mode="markers", name="flagged by IsolationForest",
                                 marker=dict(symbol="circle", size=4, color=TEXT, opacity=0.85),
                                 hovertemplate="Flagged: %{y} at minute %{x}<extra></extra>"))
        _vmarkers(fig, sc)
        fig.add_annotation(x=sc.fault_minute, y=1.02, yref="paper", text="injected", showarrow=False,
                           font=dict(color=RED, size=10), xanchor="right")
        fig.update_layout(title="IsolationForest anomaly score (higher = more unusual)",
                          height=330, xaxis_title="sensor minute", legend=dict(orientation="h", y=-0.28, x=0),
                          margin=dict(l=56, r=10, t=40, b=10))
        fig.update_yaxes(categoryorder="array", categoryarray=SEGMENTS[::-1], gridcolor="rgba(0,0,0,0)",
                         tickfont=dict(family="Consolas, monospace", size=11, color=TEXT))
        fig.update_xaxes(gridcolor="rgba(0,0,0,0)")
        chart(fig, key="heat")

        default = det.faulted_segments[0] if det.faulted_segments else sc.fault_segment
        if st.session_state.get("_trace_default") != default or st.session_state.get("trace_seg") not in SEGMENTS:
            st.session_state["_trace_default"] = default      # follow the fault when the scenario changes
            st.session_state["trace_seg"] = default
        seg = st.selectbox("Sensor traces for segment", SEGMENTS, key="trace_seg")
        d = sc.readings[sc.readings.segment == seg]
        fl = scores[(scores.segment == seg) & scores.flagged]
        f2 = left_titles(make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1,
                                       subplot_titles=("Bus voltage (per unit)", "Segment current (A)")))
        f2.add_trace(go.Scatter(x=d.minute, y=d.voltage_pu, name="voltage", line=dict(color=TEAL, width=1.8),
                                hovertemplate="min %{x}: %{y:.3f} pu<extra></extra>"), row=1, col=1)
        f2.add_trace(go.Scatter(x=d.minute, y=d.current_a, name="current", line=dict(color=CYAN, width=1.8),
                                hovertemplate="min %{x}: %{y:.1f} A<extra></extra>"), row=2, col=1)
        ci = d.set_index("minute").current_a
        f2.add_trace(go.Scatter(x=fl.minute, y=ci.reindex(fl.minute), mode="markers", name="flagged minute",
                                marker=dict(color=RED, size=6), hovertemplate="flagged min %{x}<extra></extra>"),
                     row=2, col=1)
        for r in (1, 2):
            _vmarkers(f2, sc, row=r)
        f2.update_layout(height=340, showlegend=True, legend=dict(orientation="h", y=1.1, x=1, xanchor="right"),
                         margin=dict(l=10, r=10, t=30, b=10))
        f2.update_xaxes(range=[50, sc.readings.minute.max()], row=2, col=1, title_text="sensor minute")
        f2.update_yaxes(tickfont=dict(size=10))
        f2.update_xaxes(range=[50, sc.readings.minute.max()], row=1, col=1)
        chart(f2, key="traces")
        st.caption("Red dashed line: injected fault minute. Cyan dotted line (if shown): first persistent detection, "
                   "when different from the injection minute.")

    with right:
        t = det.segment_table.copy()
        t["truth"] = t.segment.map(truth)
        rows = []
        for _, r in t.iterrows():
            rows.append({
                "Segment": r.segment,
                "Injected (truth)": r.truth,
                "RF predicted": r.predicted,
                "Vote share": float(r.confidence),
                "IF flagged": bool(r.get("flagged_by_iforest", False)),
                "Max I ratio": round(float(r["max_current_ratio"]), 2) if "max_current_ratio" in r else None,
                "V after (pu)": round(float(r["final_voltage"]), 3) if "final_voltage" in r else None,
                "Match": "yes" if r.predicted == r.truth else "no",
            })
        df = pd.DataFrame(rows)

        def color_cls(v):
            return f"color: {CLASS_COLOR.get(v, TEXT)}"

        styled = style_map(df.style, color_cls, ["Injected (truth)", "RF predicted"])
        styled = style_map(styled, lambda v: f"color: {TEAL if v == 'yes' else AMBER}", ["Match"])
        st.markdown("**Segment classification of the event window**")
        st.dataframe(styled, hide_index=True, **WIDE, height=300, column_config={
            "Vote share": st.column_config.NumberColumn(format="%.2f",
                                                        help="Fraction of the 200 trees voting for the predicted class"),
            "Max I ratio": st.column_config.NumberColumn(help="Peak current / pre-event mean current"),
        })
        info("<b>Classes:</b> <span class='c-red'>short_circuit / open_conductor</span> = faulted segment · "
             "<span class='c-grey'>downstream_outage</span> = healthy but de-energised · "
             "<span class='c-teal'>upstream_supplied</span> = upstream of the fault, still supplied. "
             "The vote share is the fraction of trees agreeing; it is not a calibrated real-world probability.")

        with st.expander("How the two models work", expanded=False):
            st.markdown(
                "**IsolationForest (unsupervised).** Trained only on normal-operation minutes. Each minute of each "
                "segment is described by voltage, current relative to its recent baseline, and parent-bus voltage. "
                "Minutes that are easy to isolate are anomalous. An event is declared when a segment stays flagged "
                "for three consecutive minutes.\n\n"
                "**RandomForest (supervised).** Trained on labelled synthetic fault windows. For a 10-minute window "
                "around the detected event it labels every segment; the segment labelled *short circuit* or *open "
                "conductor* is the located fault and is passed to the planner.")
        _metrics_panel()


def _metrics_panel() -> None:
    p = RESULTS / "detection_metrics.json"
    if not p.exists():
        st.caption("No held-out detection metrics found (run `python -m restoration.evaluation`).")
        return
    dm = json.loads(p.read_text())
    card("Held-out evaluation (synthetic data only)", kv([
        ("Fault / normal runs", f"{dm['fault_runs']} / {dm['normal_runs']}"),
        ("Detection rate", f"{dm['detection_rate']:.0%}"),
        ("False alarm rate", f"{dm['false_alarm_rate']:.0%}"),
        ("Location accuracy", f"{dm['location_accuracy']:.0%}"),
        ("Fault-type accuracy", f"{dm['fault_type_accuracy']:.0%}"),
    ]) + "<p class='muted' style='margin:8px 0 0 0;font-size:11.5px'>Synthetic fault signatures are far cleaner "
        "than real ones, so these numbers say nothing about real-world accuracy.</p>")
