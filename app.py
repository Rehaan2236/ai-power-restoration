"""GRIDRESTORE AI: operator dashboard for the power restoration prototype.

Run with:  streamlit run app.py

Everything shown is computed live from a simulated network and synthetic
sensor data by the `restoration` package. The dashboard recommends actions for
an operator; it does not connect to or control any real equipment. The `ui`
package only handles presentation.
"""
from __future__ import annotations

import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from restoration.detection import DetectionResult, FaultDetector
from restoration.network import LOADS, SEGMENTS, NetworkState, default_resources
from restoration.planning import (HORIZON_MIN, apply_event, optimize_plan, priority_table, simulate_timeline,
                                  static_rule_plan)
from restoration.sensors import FAULT_TYPES, demand_snapshot, simulate_readings

st.set_page_config(page_title="GRIDRESTORE AI · Grid Operations Center", page_icon="⚡", layout="wide",
                   initial_sidebar_state="expanded")

from ui import allocation_view, evaluation_view, fault_detection_view, network_view, restoration_view  # noqa: E402
from ui.components import WIDE, brand, kpi, kpi_grid, md, side_heading, status_badge  # noqa: E402
from ui.context import Scenario  # noqa: E402
from ui.theme import inject_css  # noqa: E402

FAULT_MINUTE = 95          # sensor minute at which the fault is injected
EVENT_TYPES = ["None", "Resource failure", "New fault"]
EVENT_FROM_QP = {"none": "None", "resource_failure": "Resource failure", "new_fault": "New fault"}
RES_IDS = ["TS1", "DG1", "BESS1", "TS2"]

DEFAULTS = {
    "fault_segment": "S1-1", "fault_type": "short_circuit", "seed": 11,
    "dg_on": True, "dg_kw": 350, "bess_on": True, "soc": 80, "ts1_on": True, "ts1_kw": 300,
    "ts2_on": True, "ts2_kw": 200, "window_h": 2.0,
    "ev_type": "Resource failure", "ev_res": "TS1", "ev_seg": "S1-3", "after_step": 3,
}


# --------------------------------------------------------------------------- cached computations
@st.cache_resource(show_spinner="Training fault detector on synthetic data (first run only)...")
def get_detector() -> FaultDetector:
    return FaultDetector(seed=7).fit()


@st.cache_data(show_spinner=False)
def get_readings(seed: int, fault_segment: str, fault_type: str) -> tuple[dict, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    demand = demand_snapshot(rng)
    df = simulate_readings(demand, [{"segment": fault_segment, "type": fault_type, "minute": FAULT_MINUTE}], rng)
    return demand, df


@st.cache_data(show_spinner=False)
def get_detection(seed: int, fault_segment: str, fault_type: str) -> DetectionResult:
    """Detection depends only on the readings, so it is cached with the same key."""
    _, readings = get_readings(seed, fault_segment, fault_type)
    return get_detector().detect(readings)


# --------------------------------------------------------------------------- session state
def init_state() -> None:
    """Defaults first, then URL parameters (only on a new session, so reruns never re-apply them)."""
    if st.session_state.get("_init"):
        return
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v)
    qp = st.query_params
    if qp.get("fault") in SEGMENTS:
        st.session_state["fault_segment"] = qp["fault"]
    if qp.get("type") in FAULT_TYPES:
        st.session_state["fault_type"] = qp["type"]
    if qp.get("event") in EVENT_FROM_QP:
        st.session_state["ev_type"] = EVENT_FROM_QP[qp["event"]]
    if qp.get("resource") in RES_IDS:
        st.session_state["ev_res"] = qp["resource"]
    if qp.get("segment") in SEGMENTS:
        st.session_state["ev_seg"] = qp["segment"]
    try:
        if "after" in qp:
            st.session_state["after_step"] = min(5, max(1, int(qp["after"])))
    except ValueError:
        pass
    st.session_state["_init"] = True


def reset_defaults() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v
    for k in ("approval", "net_view", "trace_seg", "_trace_default"):
        st.session_state.pop(k, None)
    st.query_params.clear()


init_state()
inject_css()
ss = st.session_state

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    brand()
    status_slot = st.empty()

    side_heading("Scenario · fault injection")
    st.selectbox("Injected fault segment", SEGMENTS, key="fault_segment",
                 help="Segment where the simulated fault is injected into the synthetic sensor data.")
    st.selectbox("Fault type", FAULT_TYPES, key="fault_type", format_func=lambda s: s.replace("_", " ").capitalize())
    st.number_input("Demand / noise seed", step=1, key="seed",
                    help="Seeds the random demand snapshot and sensor noise.")

    side_heading("Backup resources")
    md('<div class="gr-res-h">DG1 <span>· diesel generator at S1-2</span></div>')
    st.toggle("DG1 available", key="dg_on")
    st.slider("DG1 capacity (kW)", 100, 600, step=10, key="dg_kw", disabled=not ss["dg_on"])
    md('<div class="gr-res-h">BESS1 <span>· battery at S1-4, 400 kWh / 200 kW</span></div>')
    st.toggle("BESS1 available", key="bess_on")
    st.slider("BESS1 state of charge (%)", 0, 100, step=5, key="soc", disabled=not ss["bess_on"])
    st.slider("Restoration window (h)", 1.0, 4.0, step=0.5, key="window_h",
              help="The battery must hold its output for this long: usable kW = min(rating, kWh × SOC ÷ window).")
    _bess = next(r for r in default_resources() if r.id == "BESS1")
    _bess.soc, _bess.available = ss["soc"] / 100, ss["bess_on"]
    st.caption(f"Usable battery power: **{_bess.effective_capacity(ss['window_h']):.0f} kW** "
               f"({_bess.energy_kwh * _bess.soc:.0f} kWh ÷ {ss['window_h']:g} h, max {_bess.capacity_kw:.0f} kW)")
    md('<div class="gr-res-h">TS1 <span>· tie to neighbour feeder F3</span></div>')
    st.toggle("TS1 available", key="ts1_on")
    st.slider("TS1 spare capacity (kW)", 0, 400, step=10, key="ts1_kw", disabled=not ss["ts1_on"])
    md('<div class="gr-res-h">TS2 <span>· tie F1 ↔ F2 (S1-4 ↔ S2-3)</span></div>')
    st.toggle("TS2 available", key="ts2_on")
    st.slider("TS2 spare capacity (kW)", 0, 300, step=10, key="ts2_kw", disabled=not ss["ts2_on"])

    side_heading("Mid-restoration event")
    st.selectbox("Event type", EVENT_TYPES, key="ev_type",
                 help="Applied once, at the chosen step of the simulated restoration. It does not accumulate on reruns.")
    healthy = [s for s in SEGMENTS if s != ss["fault_segment"]]
    if ss.get("ev_seg") not in healthy:
        ss["ev_seg"] = healthy[0]
    st.selectbox("Resource that fails", RES_IDS, key="ev_res", disabled=ss["ev_type"] != "Resource failure")
    st.selectbox("Segment with new fault", healthy, key="ev_seg", disabled=ss["ev_type"] != "New fault")
    st.slider("Event happens after step", 1, 5, key="after_step", disabled=ss["ev_type"] == "None")

    st.button("Reset to defaults", on_click=reset_defaults, **WIDE,
              help="Restore default inputs, clear URL parameters and clear any plan approval.")
    md('<div class="gr-disclaimer">SIMULATION ONLY — NO LIVE GRID CONNECTION</div>')

# --------------------------------------------------------------------------- pipeline (restoration package)
fault_segment, fault_type, seed = ss["fault_segment"], ss["fault_type"], int(ss["seed"])
window_h = float(ss["window_h"])
demand, readings = get_readings(seed, fault_segment, fault_type)
det = get_detection(seed, fault_segment, fault_type)
faults_for_planning = set(det.faulted_segments) or {fault_segment}

resources = default_resources()
for r in resources:
    if r.id == "DG1":
        r.available, r.capacity_kw = ss["dg_on"], float(ss["dg_kw"])
    elif r.id == "BESS1":
        r.available, r.soc = ss["bess_on"], ss["soc"] / 100
    elif r.id == "TS1":
        r.available, r.capacity_kw = ss["ts1_on"], float(ss["ts1_kw"])
    elif r.id == "TS2":
        r.available, r.capacity_kw = ss["ts2_on"], float(ss["ts2_kw"])
state = NetworkState(faults_for_planning, demand, resources, window_h)
plan = optimize_plan(state)
static = static_rule_plan(state)

event = None
if ss["ev_type"] == "Resource failure":
    event = {"type": "resource_failure", "resource": ss["ev_res"], "after_step": int(ss["after_step"])}
elif ss["ev_type"] == "New fault":
    event = {"type": "new_fault", "segment": ss["ev_seg"], "after_step": int(ss["after_step"])}
runs = {m: simulate_timeline(m, state, event) for m in ("full", "optimizer_no_replan", "static")}

# approval is tied to the plan it was given for; a changed scenario needs a new approval
plan_key = hashlib.sha1(repr((fault_segment, fault_type, seed, window_h,
                              [(r.id, r.available, r.capacity_kw, r.soc) for r in resources],
                              sorted(plan.assignment.items()))).encode()).hexdigest()[:12]
scenario_key = (plan_key, repr(event))
if ss.get("_scenario_key") != scenario_key:
    ss["_scenario_key"] = scenario_key
    ss["_updated_at"] = datetime.now().strftime("%H:%M:%S")

sc = Scenario(fault_segment=fault_segment, fault_type=fault_type, seed=seed, window_h=window_h, event=event,
              fault_minute=FAULT_MINUTE, demand=demand, readings=readings, det=det, state=state, plan=plan,
              static=static, prio=priority_table(state), runs=runs,
              state_after_event=apply_event(state, event) if event else None,
              approval=ss.get("approval"), plan_key=plan_key, updated_at=ss["_updated_at"])

# --------------------------------------------------------------------------- header
status_label, status_tone = sc.network_status()
with status_slot.container():
    md(f'<div style="margin:2px 0 4px 0"><div class="gr-meta"><span class="lbl">NETWORK STATUS</span></div>'
       f'<div style="margin-top:5px">{status_badge(status_label, status_tone)}</div></div>')

det_txt = f"min {det.event_minute}" if det.event_minute is not None else "none"
md(f'<div class="gr-header"><div><div class="gr-eyebrow">GRIDRESTORE AI · 11 kV DISTRIBUTION · F1 / F2 '
   f'&nbsp;<span class="gr-chip sim">SIMULATION · NO LIVE DATA</span></div>'
   f'<h1>Grid Operations Center</h1></div><div class="gr-h-right">'
   f'<div class="gr-meta"><span class="lbl">NETWORK STATUS</span>{status_badge(status_label, status_tone)}</div>'
   f'<div class="gr-meta"><span class="lbl">SIMULATED CLOCK</span><span class="v">T+0 min <small>· horizon '
   f'T+{HORIZON_MIN}</small></span></div>'
   f'<div class="gr-meta"><span class="lbl">SENSOR MINUTE</span><span class="v">fault {FAULT_MINUTE} '
   f'<small>· detected {det_txt}</small></span></div>'
   f'<div class="gr-meta"><span class="lbl">SCENARIO UPDATED</span><span class="v">{sc.updated_at} '
   f'<small>local</small></span></div></div></div>')

# --------------------------------------------------------------------------- KPIs
off = sc.off_loads
crit_off = sc.critical_off()
usable = sum(state.capacities().values())
rated_avail = sum(r.capacity_kw for r in resources if r.available)
if det.faulted_segments:
    tbl = det.segment_table.set_index("segment")
    fd_val = ", ".join(det.faulted_segments)
    fd_sub = f"{tbl.predicted[det.faulted_segments[0]].replace('_', ' ')} · sensor min {det.event_minute}"
    fd_tone = "red" if set(det.faulted_segments) == {fault_segment} else "amber"
else:
    fd_val, fd_sub, fd_tone = "None", "no persistent anomaly", "teal"
kpi_grid([
    kpi("Total loads", f"{len(LOADS)}", sub=f"2 feeders · {len(SEGMENTS)} segments", tone="cyan"),
    kpi("Loads without supply", f"{len(off)}", f"/ {len(LOADS)}",
        sub=f"{len(plan.assignment)} restorable by switching", tone="red" if off else "teal"),
    kpi("Interrupted demand", f"{sum(demand[l.id] for l in off):,.0f}", "kW",
        sub=f"of {sum(demand.values()):,.0f} kW total demand", tone="amber" if off else "teal"),
    kpi("Critical loads affected", f"{len(crit_off)}",
        sub=", ".join(l.id for l in crit_off) or "hospital / emergency all supplied", tone="red" if crit_off else "teal"),
    kpi("Usable backup capacity", f"{usable:,.0f}", "kW", sub=f"rated {rated_avail:,.0f} kW available", tone="cyan"),
    kpi("Fault detection", fd_val, sub=fd_sub, tone=fd_tone),
])

# --------------------------------------------------------------------------- tabs
tabs = st.tabs(["Network Overview", "Fault Detection", "Load Prioritization", "Resource Allocation",
                "Restoration Sequence", "Dynamic Re-planning", "Batch Evaluation"])
with tabs[0]:
    network_view.render(sc)
with tabs[1]:
    fault_detection_view.render(sc)
with tabs[2]:
    allocation_view.render_priority(sc)
with tabs[3]:
    allocation_view.render_allocation(sc)
with tabs[4]:
    restoration_view.render_sequence(sc)
with tabs[5]:
    restoration_view.render_replanning(sc)
with tabs[6]:
    evaluation_view.render()

# --------------------------------------------------------------------------- about + footer
with st.expander("About this prototype: methods, scope and future work", expanded=False):
    a, b = st.columns(2)
    with a:
        st.markdown(
            "**Implemented (running in this dashboard)**\n"
            "- **Isolation Forest anomaly detection:** unsupervised model trained on normal synthetic readings; flags "
            "unusual minutes per segment.\n"
            "- **Random Forest fault classification:** supervised model on 10-minute event windows; labels each "
            "segment and locates the faulted one with its type.\n"
            "- **Rule-based load prioritisation:** Hospital > Emergency services > Industrial > Residential, weights "
            "100 / 80 / 20 / 5 per kW.\n"
            "- **Integer-program resource allocation:** PuLP + CBC maximises weighted kW restored within resource "
            "capacity and reachability.\n"
            "- **Restoration sequencing:** category order, then larger weighted demand; 10 min per switching step.\n"
            "- **Dynamic re-planning:** after a resource failure or new fault, the network state is updated and the "
            "integer program re-solved, keeping already-restored loads where possible.")
    with b:
        st.markdown(
            "**Not implemented (proposed future work)**\n"
            "- ARIMA / LSTM time-series demand forecasting (the planner uses a demand snapshot).\n"
            "- Database persistence (approval is stored in this browser session only).\n"
            "- Real utility or IEEE test-feeder data.\n"
            "- Electrical power-flow and voltage validation.\n"
            "- Reinforcement learning.\n\n"
            "**Assumptions:** synthetic 11 kV network, demand and fault signatures; 10 min per switching step; "
            "repairs finish at 180 min; each load supplied whole by one resource.")
md('<div class="gr-footer"><div><b>AI-Based Dynamic Power Restoration and Resource Allocation System</b></div>'
   '<div>Student prototype | Synthetic network and sensor data | Decision support only</div></div>')
