"""Tab 3 (load prioritisation) and tab 4 (resource allocation)."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from restoration.network import CATEGORY_WEIGHT, FEEDER_OF, LOAD_BY_ID, SEGMENT_PARENT
from restoration.planning import utilisation

from .components import WIDE, card, chart, esc, info, kv, md, pill, section, style_map
from .context import OUTCOME, Scenario
from .theme import AMBER, BORDER, CAT_COLOR, CAT_SHORT, GREY, MUTED, RED, SURFACE_2, TEAL, TEXT

KIND_LABEL = {"generator": "Generator", "battery": "Battery", "tie": "Tie switch"}


# =========================================================================== tab 3
def render_priority(sc: Scenario) -> None:
    section("03", "Affected loads and prioritisation", "rule-based ranking · weights are utility-set assumptions")
    chips = " ".join(f'<span class="gr-chip">{esc(k)} · {v}/kW</span>' for k, v in CATEGORY_WEIGHT.items())
    md(f'<div style="margin:-2px 0 12px 0">{chips} <span class="c-grey" style="font-size:12px;margin-left:6px">'
       f'Hospital &gt; Emergency services &gt; Industrial &gt; Residential is never violated in the sequence. '
       f'Priority score = weight per kW × current demand.</span></div>')

    if not sc.prio:
        info("No loads are without supply in this scenario.")
        return
    rows = []
    for r in sc.prio:
        oc = sc.outcome(r["load"])
        rows.append({
            "Rank": r["rank"], "Load": r["load"], "Name": r["name"], "Category": r["category"],
            "Segment": r["segment"], "Demand (kW)": float(r["demand_kw"]), "Weight/kW": r["weight_per_kw"],
            "Priority score": int(r["priority_score"]),
            "Reachable via": r["reachable_resources"],
            "Plan outcome": OUTCOME[oc][0] + (f" ({sc.plan.assignment[r['load']]})" if r["load"] in sc.plan.assignment else ""),
            "_oc": oc,
        })
    df = pd.DataFrame(rows)

    tone_col = {k: v[1] for k, v in OUTCOME.items()}
    show = df.drop(columns="_oc")
    styled = style_map(show.style, lambda v: _outcome_css(v, tone_col), ["Plan outcome"])
    styled = style_map(styled, lambda v: f"color: {CAT_COLOR.get(v, TEXT)}", ["Category"])
    st.dataframe(styled, hide_index=True, **WIDE, height=min(42 + 35 * len(df), 460), column_config={
        "Rank": st.column_config.NumberColumn(width="small"),
        "Demand (kW)": st.column_config.NumberColumn(format="%.1f"),
        "Priority score": st.column_config.ProgressColumn(format="%d", min_value=0,
                                                          max_value=int(df["Priority score"].max())),
    })
    st.caption("Click a column header to sort. Ranking puts loads that switching can restore first, then "
               "category order, then priority score (same rule as the planner).")

    left, right = st.columns([3, 2], gap="medium")
    with left:
        q = df.iloc[::-1]
        colors = [OUTCOME[o][1] for o in q._oc]
        fig = go.Figure(go.Bar(
            x=q["Priority score"], y=[f"{l} {CAT_SHORT[c]}" for l, c in zip(q.Load, q.Category)], orientation="h",
            marker=dict(color=colors, line=dict(width=0)), text=[f"{v:,}" for v in q["Priority score"]],
            textposition="outside", cliponaxis=False, textfont=dict(color=TEXT, size=11, family="Consolas, monospace"),
            customdata=list(zip(q.Name, q.Category, q["Demand (kW)"], q["Weight/kW"], q["Plan outcome"])),
            hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]}<br>%{customdata[2]:.1f} kW × %{customdata[3]}/kW"
                          " = %{x:,}<br>%{customdata[4]}<extra></extra>"))
        for k in ("restored", "faulted", "capacity"):
            fig.add_trace(go.Bar(x=[None], y=[None], name=OUTCOME[k][0], marker_color=OUTCOME[k][1]))
        fig.update_layout(title="Priority score by load (bar colour = plan outcome)", barmode="overlay",
                          height=max(300, 80 + 32 * len(df)), bargap=0.35,
                          xaxis=dict(title="priority score (weight × kW)", range=[0, q["Priority score"].max() * 1.12]),
                          yaxis=dict(tickfont=dict(size=11, family="Consolas, monospace")),
                          legend=dict(orientation="h", y=-0.22, x=0), margin=dict(l=10, r=20, t=36, b=10))
        chart(fig, key="prio_bar")
    with right:
        card("How the ranking works", "<ul><li>Category order is a hard rule: a hospital is always switched in "
             "before an emergency service, industrial or residential load.</li><li>The weight per kW turns the rule "
             "into the optimizer's objective, so 1 kW of hospital load is worth 20× 1 kW of residential load.</li>"
             "<li>Within a category, larger weighted demand goes first.</li><li>Loads on a faulted segment cannot be "
             "reached by switching and are listed separately.</li></ul>")
        faulted = df[df._oc == "faulted"]
        if not faulted.empty:
            info(f"<b>Physically unreachable:</b> {', '.join(faulted.Load)} sit on a faulted segment. Protection has "
                 "isolated it, so no switching action can re-energise these loads; they wait for the repair crew "
                 "(assumed back at T+180 min). The optimizer does not consider them.")


def _outcome_css(v: str, tone_col: dict) -> str:
    for k, (label, col, _) in OUTCOME.items():
        if v.startswith(label):
            return f"color: {col}"
    return ""


# =========================================================================== tab 4
def render_allocation(sc: Scenario) -> None:
    plan, state, demand = sc.plan, sc.state, sc.demand
    section("04", "Resource allocation", "integer program · PuLP with the CBC solver")
    u = utilisation(state, plan.assignment)
    reach = state.reach()

    tot_u = sum(v["capacity_kw"] for v in u.values())
    tot_a = sum(v["allocated_kw"] for v in u.values())
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        tone = "teal" if plan.status == "Optimal" else "amber"
        card("Solver", kv([("Status", pill(plan.status, tone)), ("Solve time", f"{plan.solve_ms:.0f} ms"),
                           ("Solver", "CBC via PuLP")]))
    with c2:
        card("Objective", kv([("Weighted kW restored", f"{plan.objective:,.0f}"),
                              ("Loads assigned", f"{len(plan.assignment)}"),
                              ("Restorable loads", f"{len(plan.assignment) + len(plan.unserved)}")]))
    with c3:
        card("Capacity", kv([("Usable now", f"{tot_u:,.0f} kW"), ("Allocated", f"{tot_a:,.0f} kW"),
                             ("Utilisation", f"{(tot_a / tot_u if tot_u else 0):.0%}")]))
    with c4:
        unserved_kw = sum(demand[l] for l in plan.unserved)
        card("Left unrestored", kv([("Restorable, unserved", f"{len(plan.unserved)} loads"),
                                    ("Demand", f"{unserved_kw:,.0f} kW"),
                                    ("Faulted-segment loads", str(sum(1 for l in sc.off_loads if sc.status[l.id] == 'faulted segment')))]))

    left, right = st.columns([3, 2], gap="medium")
    with left:
        chart(_allocation_figure(sc, u), key="alloc_fig")
    with right:
        _bottlenecks(sc, u, reach)

    rows = []
    for r in state.resources:
        uu = u[r.id]
        assigned = [l for l, rr in plan.assignment.items() if rr == r.id]
        if not r.available:
            note = "unavailable (operator input)"
        elif uu["capacity_kw"] == 0:
            note = "cannot reach any de-energised load"
        elif r.kind == "battery":
            e = (r.energy_kwh or 0) * (r.soc or 0)
            note = f"{e:.0f} kWh stored ÷ {state.window_h:g} h window = {e / state.window_h:.0f} kW sustainable"
        elif r.kind == "tie":
            note = (f"spare capacity of feeder {FEEDER_OF[r.other_end]} via {r.other_end}" if r.other_end in SEGMENT_PARENT
                    else f"spare capacity of neighbouring feeder {r.other_end}")
        else:
            note = ""
        rows.append({"Resource": r.id, "Type": KIND_LABEL[r.kind], "Connects at": r.bus + (f" ↔ {r.other_end}" if r.other_end else ""),
                     "Rated (kW)": r.capacity_kw, "Usable (kW)": uu["capacity_kw"], "Allocated (kW)": uu["allocated_kw"],
                     "Remaining (kW)": round(uu["capacity_kw"] - uu["allocated_kw"], 1),
                     "Utilisation": (100 * uu["allocated_kw"] / uu["capacity_kw"]) if uu["capacity_kw"] else 0.0,
                     "Assigned loads": ", ".join(f"{l} ({demand[l]:.0f})" for l in assigned) or "-",
                     "Note": note})
    st.dataframe(pd.DataFrame(rows), hide_index=True, **WIDE, column_config={
        "Rated (kW)": st.column_config.NumberColumn(format="%.0f"),
        "Usable (kW)": st.column_config.NumberColumn(format="%.0f"),
        "Allocated (kW)": st.column_config.NumberColumn(format="%.0f"),
        "Remaining (kW)": st.column_config.NumberColumn(format="%.0f"),
        "Utilisation": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
    })

    with st.expander("How the allocation works", expanded=False):
        st.markdown(
            r"""
Each de-energised but healthy load $l$ can be assigned whole to one resource $r$ that can reach it through
healthy switching paths (binary variable $x_{l,r}$). The integer program is solved with PuLP using the
bundled CBC solver:

$$\max \sum_{l,r} w_l \, d_l \, x_{l,r} \quad \text{s.t.} \quad \sum_r x_{l,r} \le 1 \;\; \forall l, \qquad
\sum_l d_l \, x_{l,r} \le C_r \;\; \forall r, \qquad x_{l,r} \in \{0,1\}$$

$w_l$ is the category weight per kW, $d_l$ the current demand and $C_r$ the usable capacity. For the battery,
$C_r = \min(\text{rating},\ \text{energy} \times \text{SOC} / \text{window})$, so the battery can hold its
output for the whole restoration window. There is no power-flow or voltage check in this prototype.
""")


def _allocation_figure(sc: Scenario, u: dict) -> go.Figure:
    plan, demand = sc.plan, sc.demand
    res = sc.state.resources
    ylab = {r.id: f"{r.id} · {KIND_LABEL[r.kind]}" for r in res}
    order = [ylab[r.id] for r in res][::-1]
    fig = go.Figure()
    shown = set()
    for r in res:
        assigned = sorted([l for l, rr in plan.assignment.items() if rr == r.id], key=lambda l: LOAD_BY_ID[l].rank)
        for l in assigned:
            ld = LOAD_BY_ID[l]
            fig.add_trace(go.Bar(
                y=[ylab[r.id]], x=[demand[l]], orientation="h", name=ld.category, legendgroup=ld.category,
                showlegend=ld.category not in shown,
                marker=dict(color=CAT_COLOR[ld.category], line=dict(color="#0A1120", width=1.5)),
                text=f"{l} · {demand[l]:.0f}", textposition="inside", insidetextanchor="middle", textangle=0,
                textfont=dict(color="#0A1120" if ld.category in ("Hospital", "Emergency services") else TEXT, size=11),
                hovertemplate=f"<b>{l} {ld.name}</b><br>{ld.category}<br>{demand[l]:.1f} kW via {r.id}<extra></extra>"))
            shown.add(ld.category)
        spare = u[r.id]["capacity_kw"] - u[r.id]["allocated_kw"]
        if spare > 0.05:
            fig.add_trace(go.Bar(
                y=[ylab[r.id]], x=[spare], orientation="h", name="Unused usable capacity", legendgroup="spare",
                showlegend="spare" not in shown, marker=dict(color=SURFACE_2, line=dict(color=BORDER, width=1),
                                                              pattern=dict(shape="/", fgcolor=BORDER, size=6)),
                text=f"spare {spare:.0f}", textposition="inside", textangle=0, textfont=dict(color=MUTED, size=10.5),
                hovertemplate=f"{r.id}: {spare:.1f} kW usable but not allocated<extra></extra>"))
            shown.add("spare")
    fig.add_trace(go.Scatter(
        y=[ylab[r.id] for r in res], x=[r.capacity_kw for r in res], mode="markers", name="Rated capacity",
        marker=dict(symbol="line-ns", size=26, line=dict(color=TEXT, width=2.5)),
        hovertemplate="%{y}: rated %{x:.0f} kW<extra></extra>"))
    for r in res:
        if not r.available:
            fig.add_annotation(y=ylab[r.id], x=0, text="UNAVAILABLE", xanchor="left", showarrow=False,
                               font=dict(color=RED, size=11, family="Consolas, monospace"))
        elif u[r.id]["capacity_kw"] == 0:
            fig.add_annotation(y=ylab[r.id], x=0, text="NO REACH TO DE-ENERGISED AREA", xanchor="left", showarrow=False,
                               font=dict(color=MUTED, size=11, family="Consolas, monospace"))
    xmax = max([r.capacity_kw for r in res] + [u[r.id]["capacity_kw"] for r in res]) * 1.08
    fig.update_layout(barmode="stack", height=360, bargap=0.38, uniformtext=dict(minsize=9, mode="hide"),
                      title="Allocated vs usable capacity per resource (bar length = usable kW; tick = rated kW)",
                      xaxis=dict(title="kW", range=[0, xmax]),
                      yaxis=dict(categoryorder="array", categoryarray=order, tickfont=dict(size=12, family="Consolas, monospace")),
                      legend=dict(orientation="h", y=-0.2, x=0), margin=dict(l=10, r=10, t=40, b=10))
    return fig


def _bottlenecks(sc: Scenario, u: dict, reach: dict) -> None:
    items = []
    for r in sc.state.resources:
        uu = u[r.id]
        if not r.available:
            items.append(("red", f"<b>{r.id}</b> unavailable: contributes 0 kW."))
        elif uu["capacity_kw"] == 0:
            items.append(("grey", f"<b>{r.id}</b> is not connected to any de-energised island in this fault case."))
        elif uu["allocated_kw"] >= 0.95 * uu["capacity_kw"]:
            items.append(("amber", f"<b>{r.id}</b> is a bottleneck: {uu['allocated_kw']:.0f} of {uu['capacity_kw']:.0f} kW "
                                   f"allocated ({uu['allocated_kw'] / uu['capacity_kw']:.0%})."))
        elif uu["allocated_kw"] == 0:
            items.append(("cyan", f"<b>{r.id}</b> unused: {uu['capacity_kw']:.0f} kW spare, but no remaining load fits it."))
    for l in sc.plan.unserved:
        ld = LOAD_BY_ID[l]
        cands = [r for r, ls in reach.items() if l in ls and u[r]["capacity_kw"] > 0]
        if cands:
            best = max(cands, key=lambda r: u[r]["capacity_kw"] - u[r]["allocated_kw"])
            spare = u[best]["capacity_kw"] - u[best]["allocated_kw"]
            items.append(("grey", f"<b>{l}</b> {esc(ld.name)} needs {sc.demand[l]:.0f} kW; largest spare among "
                                  f"reachable resources is {best} ({spare:.0f} kW). Loads are not split between resources."))
        else:
            items.append(("grey", f"<b>{l}</b> {esc(ld.name)}: no available resource reaches its island."))
    body = "<ul style='list-style:none;padding-left:0'>" + "".join(f'<li style="margin-bottom:4px"><span class="c-{t}">●</span> {m}</li>' for t, m in items) + "</ul>" if items else \
        "<p class='muted'>No capacity constraints are binding.</p>"
    card("Bottlenecks and unused capacity", body)
    info("The chart shows the solver's result unchanged. Each load is supplied whole by exactly one resource, so "
         "spare capacity can remain even while a load stays off.")
