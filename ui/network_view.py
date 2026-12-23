"""Tab 1: single-line diagram of the simulated network and the situation summary.

The drawing is generated from restoration.network (SEGMENT_PARENT, LOADS,
resources); only the x/y screen positions are defined here.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from restoration.network import (FEEDER_OF, LOAD_BY_ID, LOADS, SEGMENT_PARENT, SEGMENTS, NetworkState)

from .components import WIDE, card, chart, esc, info, kv, legend_dummy, md, pill, section
from .context import OUTCOME, Scenario
from .theme import AMBER, BORDER, CAT_COLOR, CYAN, FAINT, GREY, MUTED, RED, SURFACE, TEAL, TEXT

# --------------------------------------------------------------------------- screen layout only
Y = {"F1": 1.25, "F2": -1.25}
HEAD_X = 0.9
BUS_X = {"S1-1": 2.9, "S1-2": 4.9, "S1-3": 6.9, "S1-4": 8.9, "S2-1": 2.9, "S2-2": 4.9, "S2-3": 6.9}
LOAD_DROP = 0.72
RES_Y = 2.25
SYMBOL = {"Hospital": "diamond", "Emergency services": "diamond", "Industrial": "square", "Residential": "circle"}
SEG_STATE = {"faulted": ("Faulted (isolated by protection)", RED), "live": ("Supplied by substation", TEAL),
             "restored": ("Re-energised by recommended plan", AMBER), "dead": ("Healthy, de-energised", GREY)}


def _bus(seg: str) -> tuple[float, float]:
    return BUS_X[seg], Y[FEEDER_OF[seg]]


def _start(seg: str) -> tuple[float, float]:
    p = SEGMENT_PARENT[seg]
    return _bus(p) if p else (HEAD_X, Y[FEEDER_OF[seg]])


def _load_positions() -> dict[str, tuple[float, float]]:
    pos = {}
    for s in SEGMENTS:
        ls = [l for l in LOADS if l.segment == s]
        (x0, y0), (x1, _) = _start(s), _bus(s)
        for k, l in enumerate(ls):
            # every second load on a segment hangs lower so neighbouring labels never overlap
            pos[l.id] = (x0 + (k + 1) / (len(ls) + 1) * (x1 - x0), y0 - LOAD_DROP - 0.5 * (k % 2))
    return pos


def _resource_xy(r) -> tuple[float, float]:
    if r.kind == "tie" and r.other_end not in SEGMENT_PARENT:     # tie to external feeder
        return BUS_X[r.bus] + 0.95, Y[FEEDER_OF[r.bus]]
    if r.kind == "tie":                                            # tie between two segments
        return BUS_X[r.bus], 0.0
    return BUS_X[r.bus], RES_Y


def network_figure(sc: Scenario, state: NetworkState, assignment: dict[str, str] | None,
                   height: int = 580) -> go.Figure:
    demand = sc.demand
    assignment = assignment or {}
    live = state.energized
    used_res = set(assignment.values())
    load_pos = _load_positions()
    fig = go.Figure()

    def seg_state(s):
        if s in state.faults:
            return "faulted"
        if s in live:
            return "live"
        if any(l.segment == s and l.id in assignment for l in LOADS):
            return "restored"
        return "dead"

    # substation busbar and feeder heads
    fig.add_trace(go.Scatter(x=[0, 0], y=[Y["F2"] - 0.15, Y["F1"] + 0.15], mode="lines",
                             line=dict(color=TEAL, width=6), hoverinfo="skip", showlegend=False))
    for f in ("F1", "F2"):
        fig.add_trace(go.Scatter(x=[0, HEAD_X], y=[Y[f], Y[f]], mode="lines", line=dict(color=TEAL, width=5),
                                 hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=[HEAD_X / 2], y=[Y[f]], mode="markers", showlegend=False,
                                 marker=dict(symbol="square", size=11, color=SURFACE, line=dict(color=TEAL, width=2)),
                                 hovertext=f"Feeder {f} breaker (closed)", hoverinfo="text"))
        fig.add_annotation(x=HEAD_X / 2, y=Y[f] + 0.24, text=f"<b>{f}</b>", showarrow=False,
                           font=dict(size=12, color=MUTED, family="Consolas, monospace"))
    fig.add_trace(go.Scatter(x=[0], y=[0], mode="markers", showlegend=False,
                             marker=dict(symbol="square", size=30, color=SURFACE, line=dict(color=TEAL, width=2.5)),
                             hovertext="Substation (always energised in this simulation)", hoverinfo="text"))
    fig.add_annotation(x=-0.32, y=0, text="SUB", showarrow=False, xanchor="right",
                       font=dict(size=12, color=TEXT, family="Consolas, monospace"))

    # tie and resource connections drawn underneath the segments
    for r in state.resources:
        x, y = _resource_xy(r)
        bx, by = _bus(r.bus)
        used = r.id in used_res
        col = AMBER if used else (FAINT if r.available else GREY)
        dash = "solid" if used else "dot"
        if r.kind == "tie" and r.other_end in SEGMENT_PARENT:
            ox, oy = _bus(r.other_end)
            fig.add_trace(go.Scatter(x=[bx, bx, ox], y=[by, oy, oy], mode="lines", hoverinfo="skip", showlegend=False,
                                     line=dict(color=col, width=2.5 if used else 1.8, dash=dash)))
        elif r.kind == "tie":
            fig.add_trace(go.Scatter(x=[bx, x + 0.75], y=[by, y], mode="lines", hoverinfo="skip", showlegend=False,
                                     line=dict(color=col, width=2.5 if used else 1.8, dash=dash)))
            fig.add_trace(go.Scatter(x=[x + 0.85], y=[y], mode="markers", showlegend=False,
                                     marker=dict(symbol="circle", size=16, color=SURFACE, line=dict(color=TEAL, width=2)),
                                     hovertext=f"Neighbouring feeder {r.other_end} (treated as energised)", hoverinfo="text"))
            fig.add_annotation(x=x + 0.85, y=y - 0.32, text=f"{r.other_end}<br><span style='font-size:9px'>neighbour</span>",
                               showarrow=False, font=dict(size=11, color=MUTED, family="Consolas, monospace"))
        else:
            fig.add_trace(go.Scatter(x=[bx, x], y=[by, y], mode="lines", hoverinfo="skip", showlegend=False,
                                     line=dict(color=col, width=2.5 if used else 1.8, dash=dash)))

    # segments
    for s in SEGMENTS:
        (x0, y0), (x1, y1) = _start(s), _bus(s)
        ss = seg_state(s)
        label, col = SEG_STATE[ss]
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=col, width=9 if ss == "faulted" else 6)))
        ls = [l for l in LOADS if l.segment == s]
        seg_kw = sum(demand[l.id] for l in ls)
        res_here = [r.id for r in state.resources if r.bus == s or r.other_end == s]
        hover = (f"<b>{s}</b> · feeder {FEEDER_OF[s]} · parent {SEGMENT_PARENT[s] or 'substation'}<br>"
                 f"State: {label}<br>Connected demand: {seg_kw:,.0f} kW<br>"
                 + "<br>".join(f"&nbsp;&nbsp;{l.id} {l.name} ({demand[l.id]:.0f} kW)" for l in ls)
                 + (f"<br>Resources connected: {', '.join(res_here)}" if res_here else ""))
        fig.add_trace(go.Scatter(x=[(x0 + x1) / 2], y=[y0], mode="markers", showlegend=False,
                                 marker=dict(size=26, color="rgba(0,0,0,0)"), hovertext=hover, hoverinfo="text"))
        tag = " · FAULT" if ss == "faulted" else ""
        fig.add_annotation(x=(x0 + x1) / 2, y=y0 + 0.27, text=f"<b>{s}</b>{tag}", showarrow=False,
                           font=dict(size=12, color=col if ss != "dead" else MUTED, family="Consolas, monospace"))
        fig.add_trace(go.Scatter(x=[x1], y=[y1], mode="markers", showlegend=False, hoverinfo="skip",
                                 marker=dict(size=9, color=SURFACE, line=dict(color=col, width=2))))

    # loads
    for l in LOADS:
        lx, ly = load_pos[l.id]
        oc = sc.outcome(l.id, state, assignment)
        olabel, col, _ = OUTCOME[oc]
        via = f"<br>Assigned resource: <b>{assignment[l.id]}</b>" if l.id in assignment else ""
        fig.add_trace(go.Scatter(x=[lx, lx], y=[Y[FEEDER_OF[l.segment]], ly], mode="lines", hoverinfo="skip", showlegend=False,
                                 line=dict(color=col if oc != "unreachable" and oc != "capacity" else BORDER, width=1.4)))
        size = 13 + min(demand[l.id], 320) / 320 * 9
        fig.add_trace(go.Scatter(
            x=[lx], y=[ly], mode="markers+text", showlegend=False,
            marker=dict(symbol=SYMBOL[l.category], size=size, color=col,
                        line=dict(color=CAT_COLOR[l.category] if l.category in ("Hospital", "Emergency services") else SURFACE,
                                  width=2)),
            text=[f"<b>{l.id}</b><br>{demand[l.id]:.0f} kW"], textposition="bottom center",
            textfont=dict(size=10.5, color=TEXT if oc != "capacity" and oc != "unreachable" else MUTED,
                          family="Consolas, monospace"),
            hovertext=(f"<b>{l.id} · {l.name}</b><br>{l.category} · weight {l.weight}/kW<br>"
                       f"Segment {l.segment} · demand {demand[l.id]:.1f} kW<br>"
                       f"Priority score {l.weight * demand[l.id]:,.0f}<br>Status: {olabel}{via}"),
            hoverinfo="text"))

    # resources
    cap = state.capacities()
    for r in state.resources:
        x, y = _resource_xy(r)
        used = r.id in used_res
        alloc = sum(demand[l] for l, rr in assignment.items() if rr == r.id)
        if not r.available:
            col, fill, status = GREY, GREY, "UNAVAILABLE"
        elif used:
            col, fill, status = AMBER, AMBER, ("closed by plan" if r.kind == "tie" else "allocated by plan")
        else:
            col, fill, status = CYAN, SURFACE, ("normally open" if r.kind == "tie" else "standby")
        sym = {"generator": "square", "battery": "hexagon", "tie": "diamond-wide"}[r.kind]
        if r.kind == "tie" and not used:
            sym = "diamond-wide-open"
        extra = ""
        if r.kind == "battery":
            extra = (f"<br>Energy {r.energy_kwh:.0f} kWh × SOC {r.soc:.0%} over {state.window_h:g} h window")
        hover = (f"<b>{r.id}</b> · {r.name}<br>Type: {r.kind} · bus {r.bus}"
                 + (f" ↔ {r.other_end}" if r.other_end else "")
                 + f"<br>Rated {r.capacity_kw:.0f} kW · usable now {cap[r.id]:.0f} kW{extra}"
                 + f"<br>Status: {status}" + (f" · {alloc:.0f} kW assigned" if used else ""))
        fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", showlegend=False,
                                 marker=dict(symbol=sym, size=24 if r.kind != "tie" else 22, color=fill,
                                             line=dict(color=col, width=2.5)),
                                 hovertext=hover, hoverinfo="text"))
        if not r.available:
            fig.add_trace(go.Scatter(x=[x], y=[y], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(symbol="x-thin", size=20, line=dict(color=RED, width=3))))
        if r.kind == "tie" and r.other_end in SEGMENT_PARENT:
            lx, ly, anchor = x + 0.25, y, "left"
        elif r.kind == "tie":
            lx, ly, anchor = x, y + 0.34, "center"
        else:
            lx, ly, anchor = x + 0.3, y, "left"
        sub = "OUT" if not r.available else f"{cap[r.id]:.0f} kW"
        fig.add_annotation(x=lx, y=ly, xanchor=anchor, showarrow=False,
                           text=f"<b>{r.id}</b> <span style='color:{MUTED}'>{sub}</span>",
                           font=dict(size=11.5, color=col if r.available else MUTED, family="Consolas, monospace"))

    # legend
    for key in ("live", "faulted", "dead", "restored"):
        legend_dummy(fig, SEG_STATE[key][0], SEG_STATE[key][1], line=True)
    legend_dummy(fig, "Generator", CYAN, "square-open")
    legend_dummy(fig, "Battery", CYAN, "hexagon-open")
    legend_dummy(fig, "Tie switch (open)", CYAN, "diamond-wide-open")
    legend_dummy(fig, "Critical load", MUTED, "diamond")
    legend_dummy(fig, "Industrial load", MUTED, "square")
    legend_dummy(fig, "Residential load", MUTED, "circle")

    fig.update_layout(
        height=height, margin=dict(l=4, r=4, t=8, b=4), dragmode=False, hovermode="closest",
        xaxis=dict(visible=False, range=[-0.95, 11.0], fixedrange=True),
        yaxis=dict(visible=False, range=[-3.05, 2.7], fixedrange=True),
        legend=dict(orientation="h", y=-0.02, yanchor="top", x=0, font=dict(size=11), itemclick=False,
                    itemdoubleclick=False),
    )
    return fig


# --------------------------------------------------------------------------- tab
def render(sc: Scenario) -> None:
    views = ["Current state (after protection)", "With recommended plan"]
    replan = sc.runs["full"].plan_after_event if sc.event else None
    if replan is not None:
        views.append("After event + re-plan")
    section("01", "Network overview", "11 kV two-feeder radial network · simulated")
    view = st.radio("Diagram view", views, horizontal=True, key="net_view", label_visibility="collapsed")
    if view == views[1]:
        state, assign = sc.state, sc.plan.assignment
        caption = "Recommended switching shown in amber. Nothing has been switched: this is the optimizer's proposal."
    elif replan is not None and view == views[2]:
        state, assign = sc.state_after_event, replan.assignment
        caption = "Network after the mid-restoration event, with the re-optimised assignment."
    else:
        state, assign = sc.state, None
        caption = "Snapshot at T+0: protection has isolated the faulted segment; no restoration switching yet."

    left, right = st.columns([7, 3], gap="medium")
    with left:
        chart(network_figure(sc, state, assign), key="netfig")
        st.caption(caption + " Hover a segment, load or resource for details.")
    with right:
        _situation(sc)

    with st.expander("Load status table (all 11 loads)", expanded=False):
        rows = []
        for l in LOADS:
            oc = sc.outcome(l.id)
            rows.append({"Load": l.id, "Name": l.name, "Category": l.category, "Segment": l.segment,
                         "Demand (kW)": round(sc.demand[l.id], 1), "Now": sc.status[l.id],
                         "After recommended plan": OUTCOME[oc][0] + (f" ({sc.plan.assignment[l.id]})"
                                                                    if l.id in sc.plan.assignment else "")})
        st.dataframe(pd.DataFrame(rows), hide_index=True, **WIDE,
                     column_config={"Demand (kW)": st.column_config.NumberColumn(format="%.1f")})


def _situation(sc: Scenario) -> None:
    det = sc.det
    injected = f"{sc.fault_segment} · {sc.fault_type.replace('_', ' ')}"
    if det.faulted_segments:
        tbl = det.segment_table.set_index("segment")
        detected = ", ".join(f"{s} · {tbl.predicted[s].replace('_', ' ')}" for s in det.faulted_segments)
    else:
        detected = "none"
    match = sc.detected_faults == {sc.fault_segment}
    islands = sorted(set().union(*sc.state.islands)) if sc.state.islands else []
    restored_kw = sum(sc.demand[l] for l in sc.plan.assignment)
    off_kw = sum(sc.demand[l.id] for l in sc.off_loads)
    body = kv([
        ("Injected fault", esc(injected)),
        ("Detected (ML)", f'<span class="{"c-teal" if match else "c-amber"}">{esc(detected)}</span>'),
        ("Supplied segments", esc(", ".join(sorted(sc.state.energized)) or "none")),
        ("Faulted segments", f'<span class="c-red">{esc(", ".join(sorted(sc.state.faults)))}</span>'),
        ("Healthy, de-energised", esc(", ".join(islands) or "none")),
        ("Interrupted demand", f"{off_kw:,.0f} kW"),
        ("Plan restores", f'<span class="c-amber">{len(sc.plan.assignment)} loads · {restored_kw:,.0f} kW</span>'),
    ])
    card("Situation summary · T+0", body)
    if not match:
        info("<b>Detector output differs from the injected fault.</b> Planning uses the detector output "
             "(or the injected fault if nothing was detected).")

    crit_rows = []
    for l in LOADS:
        if l.category not in ("Hospital", "Emergency services"):
            continue
        oc = sc.outcome(l.id)
        crit_rows.append(f'<li><span class="mono">{l.id}</span> {esc(l.name)} '
                         f'{pill(OUTCOME[oc][0].split(":")[0], OUTCOME[oc][2])}</li>')
    card("Critical loads · recommended plan", "<ul>" + "".join(crit_rows) + "</ul>")

    waits = [l for l in LOADS if sc.outcome(l.id) == "faulted"]
    left = [l for l in LOADS if sc.outcome(l.id) in ("capacity", "unreachable")]
    notes = []
    if waits:
        notes.append(f"<li><span class='c-red'>Waiting for repair</span>: {', '.join(l.id for l in waits)} "
                     "(on a faulted segment, cannot be re-energised by switching)</li>")
    if left:
        notes.append(f"<li><span class='c-grey'>Not restored</span>: {', '.join(l.id for l in left)} "
                     "(no reachable capacity left)</li>")
    if notes:
        card("Constraints", "<ul>" + "".join(notes) + "</ul>")
