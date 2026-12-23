"""Tab 5 (restoration sequence + simulated approval) and tab 6 (dynamic re-planning)."""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from restoration.network import CRITICAL, LOAD_BY_ID, LOADS
from restoration.planning import HORIZON_MIN, STEP_MIN, Timeline

from .components import WIDE, card, chart, esc, event_log, info, kv, left_titles, md, pill, section
from .context import OUTCOME, Scenario
from .theme import (AMBER, BORDER, CAT_COLOR, CAT_SHORT, CYAN, GREY, MUTED, RED, STRATEGY_COLOR,
                    STRATEGY_LABEL, STRATEGY_SHORT, TEAL, TEXT)

METHODS = ["static", "optimizer_no_replan", "full"]


# =========================================================================== approval (session only)
def _approve(key: str, n_steps: int) -> None:
    st.session_state["approval"] = {"key": key, "time": datetime.now().strftime("%H:%M:%S"), "steps": n_steps}


def _revoke() -> None:
    st.session_state.pop("approval", None)


# =========================================================================== tab 5
def render_sequence(sc: Scenario) -> None:
    plan, demand = sc.plan, sc.demand
    section("05", "Restoration sequence", f"recommended plan · {STEP_MIN} min per switching step (assumption)")

    if sc.approved:
        st.success(f"Plan acknowledged by the operator at {sc.approval['time']} (wall clock), recorded in this browser "
                   "session only. This is a simulated acknowledgement: no switching command has been sent, and "
                   "this prototype has no interface to real equipment.")
    elif sc.approval_stale:
        st.warning(f"An approval was recorded at {sc.approval['time']} for a different scenario. The inputs have "
                   "changed since, so the current plan has not been approved.")
    else:
        info("<b>Recommendation only.</b> The steps below are the optimizer's proposal for operator review. "
             "Approving records an acknowledgement in this session; it does not operate any switch.")

    left, right = st.columns([5, 7], gap="medium")
    with left:
        steps = []
        cls = "gr-step approved" if sc.approved else "gr-step"
        status = pill("approved · simulated", "cyan") if sc.approved else pill("awaiting approval", "amber")
        for s in plan.sequence:
            ld = LOAD_BY_ID[s["load"]]
            steps.append(
                f'<div class="{cls}"><div class="no">{s["step"]}</div>'
                f'<div><div class="a">Close switch: connect <b>{esc(ld.name)}</b> to <span class="mono">{s["resource"]}</span></div>'
                f'<div class="m"><span class="mono">{ld.id}</span> · {esc(ld.category)} · segment '
                f'<span class="mono">{ld.segment}</span> · {status}</div></div>'
                f'<div class="r">{s["kw"]:.0f} kW<small>ETA T+{s["time_min"]} min</small></div></div>')
        if not steps:
            steps.append('<div class="gr-step end"><div class="no">–</div><div><div class="a">No switching steps: '
                         'no de-energised load can be supplied by the available resources.</div></div><div></div></div>')
        steps.append(f'<div class="gr-step end"><div class="no">R</div><div><div class="a">Repair crews clear the fault; '
                     f'remaining loads return</div><div class="m">assumed repair time</div></div>'
                     f'<div class="r">all<small>T+{HORIZON_MIN} min</small></div></div>')
        md('<div class="gr-steps">' + "".join(steps) + "</div>")

        b1, b2 = st.columns([3, 2])
        with b1:
            st.button("Approve recommended plan", type="primary", on_click=_approve, args=(sc.plan_key, len(plan.sequence)),
                      disabled=sc.approved or not plan.sequence, **WIDE)
        with b2:
            st.button("Clear approval", on_click=_revoke, disabled=not sc.approval, **WIDE)

    with right:
        chart(_gantt(sc), key="gantt")
        chart(_restored_curve(sc), key="restored_curve")

    c1, c2 = st.columns(2)
    with c1:
        waits = [l for l in LOADS if sc.outcome(l.id) == "faulted"]
        rest = [l for l in LOADS if sc.outcome(l.id) in ("capacity", "unreachable")]
        items = [f"<li><span class='mono'>{l.id}</span> {esc(l.name)}: on faulted segment {l.segment}, isolated by "
                 f"protection; returns after repair (T+{HORIZON_MIN}).</li>" for l in waits]
        items += [f"<li><span class='mono'>{l.id}</span> {esc(l.name)} ({demand[l.id]:.0f} kW): "
                  f"{OUTCOME[sc.outcome(l.id)][0].split(': ')[1]}.</li>" for l in rest]
        card("Loads that remain unavailable", "<ul>" + "".join(items) + "</ul>" if items
             else "<p class='muted'>None.</p>")
    with c2:
        with st.expander("Same scenario with the static rule-based procedure", expanded=False):
            sp = pd.DataFrame(sc.static.sequence)
            if not sp.empty:
                st.dataframe(sp.rename(columns={"step": "Step", "time_min": "ETA (min)", "name": "Load",
                                                "resource": "Resource", "kw": "kW"})[["Step", "ETA (min)", "Load", "Resource", "kW"]],
                             hide_index=True, **WIDE)
            st.markdown(f"Weighted kW restored: static **{sc.static.objective:,.0f}** vs optimizer "
                        f"**{sc.plan.objective:,.0f}**. Static procedure leaves unrestored: "
                        f"{', '.join(LOAD_BY_ID[l].name for l in sc.static.unserved) or 'none'}.")


def _gantt(sc: Scenario) -> go.Figure:
    seq = sc.plan.sequence
    fig = go.Figure()
    labels = [f"{s['step']:02d} {s['load']} {CAT_SHORT[LOAD_BY_ID[s['load']].category]}" for s in seq]
    for s, lab in zip(seq, labels):
        ld = LOAD_BY_ID[s["load"]]
        fig.add_trace(go.Bar(
            y=[lab], x=[STEP_MIN], base=[s["time_min"] - STEP_MIN], orientation="h", showlegend=False,
            marker=dict(color=CAT_COLOR[ld.category], line=dict(width=0)),
            text=f"  via {s['resource']} · {s['kw']:.0f} kW", textposition="outside", cliponaxis=False,
            textfont=dict(color=MUTED, size=11, family="Consolas, monospace"),
            hovertemplate=(f"<b>Step {s['step']}</b> {ld.name}<br>{ld.category}<br>"
                           f"T+{s['time_min'] - STEP_MIN} → T+{s['time_min']} min<br>{s['kw']:.0f} kW via {s['resource']}<extra></extra>")))
    for cat, col in CAT_COLOR.items():
        if any(LOAD_BY_ID[s["load"]].category == cat for s in seq):
            fig.add_trace(go.Bar(x=[None], y=[None], name=cat, marker_color=col))
    fig.add_vline(x=HORIZON_MIN, line=dict(color=GREY, dash="dash"))
    fig.add_annotation(x=HORIZON_MIN, y=1.0, yref="paper", text="repair (assumed)", showarrow=False,
                       xanchor="right", font=dict(color=MUTED, size=10))
    fig.update_layout(title="Restoration timeline (simulated minutes after fault isolation)", barmode="overlay",
                      height=max(220, 90 + 36 * len(seq)), bargap=0.4,
                      xaxis=dict(title="T+ minutes", range=[0, HORIZON_MIN + 6], dtick=20),
                      yaxis=dict(autorange="reversed", tickfont=dict(size=11, family="Consolas, monospace")),
                      legend=dict(orientation="h", y=-0.25, x=0), margin=dict(l=10, r=10, t=36, b=10))
    return fig


def _restored_curve(sc: Scenario) -> go.Figure:
    t = np.arange(0, HORIZON_MIN + 1)
    seq = sc.plan.sequence
    tot = np.zeros_like(t, dtype=float)
    crit = np.zeros_like(t, dtype=float)
    for s in seq:
        on = t >= s["time_min"]
        tot += on * s["kw"]
        if LOAD_BY_ID[s["load"]].category in CRITICAL:
            crit += on * s["kw"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=tot, name="all restored load", line=dict(color=AMBER, width=2.5, shape="hv"),
                             hovertemplate="T+%{x}: %{y:.0f} kW<extra></extra>"))
    fig.add_trace(go.Scatter(x=t, y=crit, name="critical (hospital + emergency)", line=dict(color=CAT_COLOR["Hospital"], width=2, shape="hv"),
                             hovertemplate="T+%{x}: %{y:.0f} kW<extra></extra>"))
    off_kw = sum(sc.demand[l.id] for l in sc.off_loads)
    fig.add_hline(y=off_kw, line=dict(color=RED, dash="dot", width=1))
    fig.add_annotation(x=2, y=off_kw, text=f"interrupted {off_kw:.0f} kW", showarrow=False, yshift=9, xanchor="left",
                       font=dict(color=RED, size=10))
    fig.update_layout(title="Load restored by the plan before repair (kW)", height=230,
                      xaxis=dict(title="T+ minutes", range=[0, HORIZON_MIN]), yaxis=dict(title="kW", rangemode="tozero"),
                      legend=dict(orientation="h", y=-0.35, x=0), margin=dict(l=10, r=10, t=36, b=10))
    return fig


# =========================================================================== tab 6
def _event_text(ev: dict) -> str:
    if ev["type"] == "resource_failure":
        r = ev["resource"]
        return f"{r} becomes unavailable"
    return f"new fault on segment {ev['segment']}"


def _supplied(tl: Timeline, demand: dict, ids: list[str], t: np.ndarray) -> np.ndarray:
    out = np.zeros_like(t, dtype=float)
    for l in ids:
        ch = tl.log[l]
        for k, (tt, on) in enumerate(ch):
            end = ch[k + 1][0] if k + 1 < len(ch) else HORIZON_MIN + 1
            if on:
                out[(t >= tt) & (t < end)] += demand[l]
    return out


def render_replanning(sc: Scenario) -> None:
    section("06", "Dynamic re-planning", "event during restoration → network state updated → integer program re-solved")
    runs, demand, ev = sc.runs, sc.demand, sc.event
    full = runs["full"]

    if ev is None:
        info("<b>No mid-restoration event configured.</b> Choose <i>Resource failure</i> or <i>New fault</i> under "
             "<b>Mid-restoration event</b> in the sidebar (or use URL parameters such as "
             "<span class='mono'>?event=new_fault&amp;segment=S1-3&amp;after=2</span>). The comparison below is the "
             "same scenario without an event.")
        _comparison(sc)
        return

    te = ev["after_step"] * STEP_MIN
    lost = sorted(l for l, ch in full.log.items() if any(t == te and not on for t, on in ch[1:]))
    regained = sorted({l for l, ch in full.log.items() if any(te < t < HORIZON_MIN and on for t, on in ch)})
    nr = runs["optimizer_no_replan"]
    skipped = [a for a in nr.actions if str(a["action"]).startswith("Skipped")]
    plan1 = full.plan_after_event

    c1, c2, c3 = st.columns([1.1, 1, 1])
    with c1:
        executed = sum(1 for s in full.plan_initial.sequence if s["time_min"] <= te)
        card("Injected event", kv([
            ("Event", f'<span class="c-red">{esc(_event_text(ev))}</span>'),
            ("When", f"T+{te} min (after step {ev['after_step']})"),
            ("Initial steps executed", f"{executed} of {len(full.plan_initial.sequence)}"),
            ("Re-solve", f"{plan1.status}, {plan1.solve_ms:.0f} ms" if plan1 else "-"),
        ]))
    with c2:
        body = (f"<p><b class='c-red'>Lose supply at T+{te}:</b> "
                + (", ".join(f"<span class='mono'>{l}</span> {esc(LOAD_BY_ID[l].name)}" for l in lost) or "none") + "</p>"
                f"<p style='margin-top:6px'><b class='c-amber'>Connected after the event (re-plan):</b> "
                + (", ".join(f"<span class='mono'>{l}</span> {esc(LOAD_BY_ID[l].name)}" for l in regained) or "none") + "</p>")
        card("Impact with re-planning", body)
    with c3:
        body = ("<p>Remaining steps of the initial plan are followed; steps whose resource is no longer usable "
                "are skipped.</p><p style='margin-top:6px'><b class='c-amber'>Skipped:</b> "
                + (", ".join(f"<span class='mono'>{a['load']}</span> via {a['resource']}" for a in skipped) or "none")
                + "</p>")
        card("Without re-planning", body)

    left, right = st.columns([1, 1], gap="medium")
    with left:
        st.markdown("**Initial plan** (computed at T+0)")
        rows = []
        for s in full.plan_initial.sequence:
            if s["time_min"] <= te:
                at = "done · lost at event" if s["load"] in lost else "done · kept"
            else:
                at = "pending → re-planned"
            rows.append({"Step": s["step"], "T+": s["time_min"], "Load": f"{s['load']} {s['name']}",
                         "Resource": s["resource"], "kW": round(s["kw"]), "At event": at})
        st.dataframe(pd.DataFrame(rows), hide_index=True, **WIDE)
    with right:
        st.markdown(f"**Revised plan** (re-solved at T+{te})")
        if plan1 is None:
            st.caption("The event happens after the restoration horizon; no re-plan was needed.")
        else:
            new_steps = {a["load"]: a for a in full.actions if a["phase"] == "re-plan" and isinstance(a["step"], int)}
            shed = {a["load"] for a in full.actions if a["action"] == "Shed to free capacity"}
            init_res = {s["load"]: s["resource"] for s in full.plan_initial.sequence}
            rows = []
            for l, r in sorted(plan1.assignment.items(), key=lambda x: (LOAD_BY_ID[x[0]].rank, x[0])):
                if l in new_steps:
                    a = new_steps[l]
                    ch = f"new step at T+{a['time_min']}" + (f" (was {init_res[l]})" if l in init_res and init_res[l] != r else "")
                else:
                    ch = "kept (already connected)"
                rows.append({"Load": f"{l} {LOAD_BY_ID[l].name}", "Resource": r, "kW": round(demand[l]), "Change": ch})
            for l in sorted(shed):
                rows.append({"Load": f"{l} {LOAD_BY_ID[l].name}", "Resource": "-", "kW": round(demand[l]),
                             "Change": "shed to free capacity for higher priority"})
            for l in plan1.unserved:
                if l not in shed:
                    rows.append({"Load": f"{l} {LOAD_BY_ID[l].name}", "Resource": "-", "kW": round(demand[l]),
                                 "Change": "not restored (capacity)"})
            st.dataframe(pd.DataFrame(rows), hide_index=True, **WIDE)

    g, logc = st.columns([3, 2], gap="medium")
    with g:
        chart(_supply_over_time(sc, te), key="replan_curve")
    with logc:
        st.markdown("**Event log** · optimizer + re-planning")
        event_log(_log_entries(sc, te))
        st.caption("Entries are generated from the simulated timeline; times are simulated minutes after fault isolation.")

    _comparison(sc)


def _log_entries(sc: Scenario, te: int) -> list:
    full, det, demand = sc.runs["full"], sc.det, sc.demand
    e = [(0, "FAULT", "c-red", f"Fault on <span class='mono'>{esc(sc.fault_segment)}</span> "
                              f"({sc.fault_type.replace('_', ' ')}) isolated by protection")]
    if det.event_minute is not None:
        e.append((0, "DETECT", "c-cyan", f"IsolationForest event at sensor minute {det.event_minute}; RandomForest "
                                         f"locates {esc(', '.join(det.faulted_segments) or 'none')}"))
    p0 = full.plan_initial
    e.append((0, "PLAN", "c-cyan", f"Initial plan computed: {len(p0.sequence)} steps · CBC {p0.status} · {p0.solve_ms:.0f} ms"))
    for a in full.actions:
        if a["phase"] == "initial plan" and isinstance(a["step"], int) and a["time_min"] <= te:
            e.append((a["time_min"], "STEP", "c-teal", f"Step {a['step']}: {esc(a['name'])} connected via {a['resource']} ({a['kw']:.0f} kW)"))
    e.append((te, "EVENT", "c-red", esc(_event_text(sc.event)[0].upper() + _event_text(sc.event)[1:])))
    acted = {a["load"] for a in full.actions if a["phase"] == "event"}
    ev = sc.event
    for a in full.actions:
        if a["phase"] != "event":
            continue
        if ev["type"] == "resource_failure" and a["resource"] == ev["resource"]:
            why = f"{a['resource']} unavailable"
        elif ev["type"] == "new_fault" and LOAD_BY_ID[a["load"]].segment == ev["segment"]:
            why = "load is on the newly faulted segment"
        else:
            why = f"{a['resource']} can no longer reach or carry it"
        e.append((te, "LOST", "c-red", f"{esc(a['name'])} lost supply ({why})"))
    for l, ch in full.log.items():
        if l not in acted and any(t == te and not on for t, on in ch[1:]):
            e.append((te, "LOST", "c-red", f"{esc(LOAD_BY_ID[l].name)} de-energised by the new fault"))
    p1 = full.plan_after_event
    if p1 is not None:
        e.append((te, "RE-PLAN", "c-cyan", f"Plan recalculated with updated network: {len(p1.assignment)} assignments · "
                                           f"CBC {p1.status} · {p1.solve_ms:.0f} ms"))
        for a in full.actions:
            if a["action"] == "Shed to free capacity":
                e.append((te, "SHED", "c-amber", f"{esc(a['name'])} shed to free capacity on {a['resource']}"))
        steps = [a for a in full.actions if a["phase"] == "re-plan" and isinstance(a["step"], int)]
        if steps:
            e.append((te, "REVISED", "c-amber", f"Revised recommendation generated: {len(steps)} new switching step(s)"))
        for a in steps:
            e.append((a["time_min"], "STEP", "c-amber", f"Revised step: {esc(a['name'])} via {a['resource']} ({a['kw']:.0f} kW)"))
    e.append((HORIZON_MIN, "REPAIR", "c-grey", "Repair crews finish (assumed); all loads back on"))
    return e


def _supply_over_time(sc: Scenario, te: int | None) -> go.Figure:
    t = np.arange(0, HORIZON_MIN + 1)
    crit = [l.id for l in LOADS if l.category in CRITICAL]
    allids = [l.id for l in LOADS]
    fig = left_titles(make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.12,
                                    subplot_titles=("Critical load supplied (hospital + emergency), kW",
                                                    "All load supplied, kW")))
    for m in METHODS:
        tl = sc.runs[m]
        width = 3 if m == "full" else 2
        for row, ids in ((1, crit), (2, allids)):
            fig.add_trace(go.Scatter(x=t, y=_supplied(tl, sc.demand, ids, t), mode="lines", name=STRATEGY_LABEL[m],
                                     legendgroup=m, showlegend=row == 1,
                                     line=dict(color=STRATEGY_COLOR[m], width=width, shape="hv",
                                               dash="solid" if m == "full" else ("dash" if m == "static" else "dot")),
                                     hovertemplate=f"{STRATEGY_LABEL[m]}<br>T+%{{x}}: %{{y:.0f}} kW<extra></extra>"),
                          row=row, col=1)
        if te is not None:
            fig.add_vline(x=te, line=dict(color=RED, dash="dash", width=1.5), row=row, col=1)
    if te is not None:
        fig.add_annotation(x=te, y=1.06, yref="paper", text="event", showarrow=False, font=dict(color=RED, size=11))
    fig.update_layout(height=430, legend=dict(orientation="h", y=-0.12, x=0), margin=dict(l=10, r=10, t=36, b=10),
                      hovermode="x unified")
    fig.update_xaxes(title_text="T+ minutes after fault isolation", row=2, col=1, range=[0, HORIZON_MIN])
    return fig


def _comparison(sc: Scenario) -> None:
    runs = sc.runs
    st.markdown("**This scenario, three strategies** (simulated; same fault, demand, resources and event)")
    labels = {
        "weighted_energy_not_served": "Priority-weighted energy not served",
        "energy_not_served_kwh": "Energy not served (kWh)",
        "critical_restoration_time_min": "Restorable critical loads all back by (min)",
        "critical_loads_unserved_before_repair": "Critical loads still off before repair",
        "switching_steps": "Switching steps",
        "utilisation": "Usable capacity used at end",
    }
    tbl = {}
    for m in METHODS:
        mt = runs[m].metrics
        tbl[STRATEGY_SHORT[m]] = {v: (f"{mt[k]:.0%}" if k == "utilisation" and mt[k] is not None
                                      else ("-" if mt[k] is None else f"{mt[k]:,.1f}" if isinstance(mt[k], float) else f"{mt[k]:,}"))
                                  for k, v in labels.items()}
    a, b = st.columns([3, 2], gap="medium")
    with a:
        st.dataframe(pd.DataFrame(tbl), **WIDE)
        w = {m: runs[m].metrics["weighted_energy_not_served"] for m in METHODS}
        d_nr = w["full"] - w["optimizer_no_replan"]
        d_st = w["full"] - w["static"]

        def verdict(d, other):
            if abs(d) < 1e-6:
                return f"the same as {other}"
            pct = d / max(w["full"] - d, 1e-9)
            return f"{'lower' if d < 0 else 'higher'} than {other} by {abs(d):,.0f} ({abs(pct):.1%})"
        info(f"In this scenario, priority-weighted energy not served with re-planning is <b>{verdict(d_nr, 'without re-planning')}</b> "
             f"and <b>{verdict(d_st, 'the static baseline')}</b>. Re-planning is not guaranteed to win: shedding or "
             "re-routing loads after an event can cost switching time, and the batch evaluation shows scenarios where "
             "it does worse than the baseline.")
    with b:
        fig = go.Figure(go.Bar(
            x=[STRATEGY_SHORT[m] for m in METHODS], y=[runs[m].metrics["weighted_energy_not_served"] for m in METHODS],
            marker_color=[STRATEGY_COLOR[m] for m in METHODS], text=[f"{runs[m].metrics['weighted_energy_not_served']:,.0f}" for m in METHODS],
            textposition="outside", cliponaxis=False, textfont=dict(family="Consolas, monospace"),
            hovertemplate="%{x}<br>%{y:,.1f}<extra></extra>"))
        fig.update_layout(title="Priority-weighted energy not served (lower is better)", height=300,
                          yaxis=dict(title="weight × kWh", rangemode="tozero"), xaxis=dict(tickfont=dict(size=11)),
                          margin=dict(l=10, r=10, t=40, b=10))
        chart(fig, key="cmp_bar")
