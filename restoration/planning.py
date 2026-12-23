"""Load prioritisation, resource allocation and restoration sequencing.

* optimize_plan:    integer program solved with PuLP (CBC). Each de-energised
                    load is either assigned whole to one resource or left
                    unserved; resource capacities are hard limits.
* static_rule_plan: the baseline. A fixed standard operating procedure: loads in
                    a fixed priority list, resources tried in a fixed order,
                    first one with enough spare capacity wins (first-fit).
* simulate_timeline: plays a scenario forward in time (10 min per switching
                    step), applies an optional mid-restoration event, and
                    either re-plans or keeps following the original plan.

All timings (10 min per switching step, 180 min repair time) are assumptions
of the simulation, not measured field values.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pulp

from .network import (CATEGORY_RANK, CRITICAL, LOAD_BY_ID, LOADS, NetworkState, Resource,
                      copy_resources)

STEP_MIN = 10          # minutes per switching step (assumed)
HORIZON_MIN = 180      # faults assumed repaired after 3 h; everything is back then
SOP_RESOURCE_ORDER = ["DG1", "TS1", "TS2", "BESS1"]   # baseline: start generator first, battery last


@dataclass
class Plan:
    method: str
    assignment: dict[str, str]                 # load id -> resource id
    sequence: list[dict]                       # ordered switching steps
    unserved: list[str]                        # restorable loads left without supply
    status: str = "Optimal"
    objective: float = 0.0
    solve_ms: float = 0.0


def priority_table(state: NetworkState) -> list[dict]:
    """Affected loads ranked by the rule-based criticality order."""
    status = state.load_status()
    reach = state.reach()
    rows = []
    for l in LOADS:
        if status[l.id] == "supplied":
            continue
        reachable = sorted(r for r, ls in reach.items() if l.id in ls)
        rows.append({
            "load": l.id, "name": l.name, "category": l.category, "segment": l.segment,
            "demand_kw": state.demand_kw[l.id], "weight_per_kw": l.weight,
            "priority_score": round(l.weight * state.demand_kw[l.id]),
            "status": "waits for repair" if status[l.id] == "faulted segment"
                      else ("restorable" if reachable else "unreachable"),
            "reachable_resources": ", ".join(reachable) or "-",
        })
    rows.sort(key=lambda r: (r["status"] != "restorable", CATEGORY_RANK[r["category"]], -r["priority_score"]))
    for i, r in enumerate(rows, 1):
        r["rank"] = i
    return rows


def _order(load_ids, demand, method):
    if method == "static":
        return sorted(load_ids, key=lambda l: (LOAD_BY_ID[l].rank, l))
    # rule layer: category order is never violated; inside a category, larger weighted kW first
    return sorted(load_ids, key=lambda l: (LOAD_BY_ID[l].rank, -LOAD_BY_ID[l].weight * demand[l], l))


def _make_sequence(assignment, demand, method, start_min=0, only=None):
    ids = [l for l in assignment if only is None or l in only]
    seq = []
    for k, l in enumerate(_order(ids, demand, method), 1):
        ld = LOAD_BY_ID[l]
        seq.append({"step": k, "time_min": start_min + k * STEP_MIN, "load": l, "name": ld.name,
                    "category": ld.category, "resource": assignment[l], "kw": demand[l],
                    "action": f"Close switch to connect {ld.name} to {assignment[l]}"})
    return seq


def restorable_loads(state: NetworkState) -> list[str]:
    status = state.load_status()
    return [l.id for l in LOADS if status[l.id] == "de-energised"]


def optimize_plan(state: NetworkState, prev_assignment: dict[str, str] | None = None,
                  change_penalty: float = 1.0) -> Plan:
    t0 = time.perf_counter()
    reach, cap, d = state.reach(), state.capacities(), state.demand_kw
    cands = set(restorable_loads(state))
    prob = pulp.LpProblem("restoration", pulp.LpMaximize)
    x = {(l, r): pulp.LpVariable(f"x_{l}_{r}", cat="Binary")
         for r, ls in reach.items() if cap[r] > 0 for l in ls if l in cands}
    if not x:
        return Plan("optimizer", {}, [], sorted(cands), "No feasible resource", 0.0,
                    (time.perf_counter() - t0) * 1000)
    for l in cands:
        terms = [v for (ll, _), v in x.items() if ll == l]
        if terms:
            prob += pulp.lpSum(terms) <= 1, f"one_source_{l}"
    for r in reach:
        terms = [d[l] * v for (l, rr), v in x.items() if rr == r]
        if terms:
            prob += pulp.lpSum(terms) <= cap[r], f"capacity_{r}"
    obj = pulp.lpSum(LOAD_BY_ID[l].weight * d[l] * v for (l, _), v in x.items())
    if prev_assignment:   # discourage moving loads that are already back on
        obj -= pulp.lpSum(change_penalty * (1 - x[(l, r)])
                          for l, r in prev_assignment.items() if (l, r) in x)
    prob += obj
    prob.solve(pulp.PULP_CBC_CMD(msg=0))
    assign = {l: r for (l, r), v in x.items() if v.value() is not None and v.value() > 0.5}
    plan = Plan("optimizer", assign, _make_sequence(assign, d, "optimizer"),
                sorted(cands - set(assign)), pulp.LpStatus[prob.status], float(pulp.value(prob.objective) or 0),
                (time.perf_counter() - t0) * 1000)
    return plan


def static_rule_plan(state: NetworkState) -> Plan:
    t0 = time.perf_counter()
    reach, cap, d = state.reach(), state.capacities(), state.demand_kw
    left = dict(cap)
    assign = {}
    for l in _order(restorable_loads(state), d, "static"):
        for r in SOP_RESOURCE_ORDER:
            if l in reach.get(r, set()) and left.get(r, 0) >= d[l]:
                assign[l] = r
                left[r] -= d[l]
                break
    cands = set(restorable_loads(state))
    return Plan("static", assign, _make_sequence(assign, d, "static"), sorted(cands - set(assign)),
                "Rule-based", sum(LOAD_BY_ID[l].weight * d[l] for l in assign),
                (time.perf_counter() - t0) * 1000)


def utilisation(state: NetworkState, assignment: dict[str, str]) -> dict[str, dict]:
    cap = state.capacities()
    out = {}
    for r in state.resources:
        used = sum(state.demand_kw[l] for l, rr in assignment.items() if rr == r.id)
        out[r.id] = {"name": r.name, "kind": r.kind, "capacity_kw": round(cap[r.id], 1), "allocated_kw": round(used, 1),
                     "available": r.available, "rated_kw": r.capacity_kw}
    return out


# ---------------------------------------------------------------------------
# Timeline simulation with an optional mid-restoration event
# ---------------------------------------------------------------------------
@dataclass
class Timeline:
    method: str
    log: dict[str, list[tuple[int, bool]]]          # load -> [(minute, is_on)]
    plan_initial: Plan
    plan_after_event: Plan | None
    event: dict | None
    actions: list[dict] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)


def apply_event(state: NetworkState, event: dict) -> NetworkState:
    res = copy_resources(state.resources)
    faults = set(state.faults)
    if event["type"] == "resource_failure":
        for r in res:
            if r.id == event["resource"]:
                r.available = False
    elif event["type"] == "new_fault":
        faults.add(event["segment"])
    return NetworkState(faults, dict(state.demand_kw), res, state.window_h)


def _still_feasible(state: NetworkState, assignment: dict[str, str]) -> dict[str, str]:
    """Keep restored loads whose resource still reaches them, within capacity."""
    reach, cap = state.reach(), state.capacities()
    status = state.load_status()
    keep, used = {}, {r: 0.0 for r in cap}
    for l in _order(list(assignment), state.demand_kw, "optimizer"):
        r = assignment[l]
        if status[l] == "de-energised" and l in reach.get(r, set()) and used[r] + state.demand_kw[l] <= cap[r] + 1e-6:
            keep[l] = r
            used[r] += state.demand_kw[l]
    return keep


def simulate_timeline(method: str, state0: NetworkState, event: dict | None = None) -> Timeline:
    """method: 'full' (optimizer + re-planning), 'optimizer_no_replan' or 'static'."""
    planner = static_rule_plan if method == "static" else optimize_plan
    plan0 = planner(state0)
    status0 = state0.load_status()
    log = {l.id: [(0, status0[l.id] == "supplied")] for l in LOADS}
    actions = []

    def set_on(l, t, on):
        if log[l][-1][1] != on:
            log[l].append((t, on))

    te = event["after_step"] * STEP_MIN if event else HORIZON_MIN + 1
    executed = [s for s in plan0.sequence if s["time_min"] <= te]
    pending = [s for s in plan0.sequence if s["time_min"] > te]
    current = {}
    for s in executed:
        set_on(s["load"], s["time_min"], True)
        current[s["load"]] = s["resource"]
        actions.append({**s, "phase": "initial plan"})

    plan1 = None
    if event and te < HORIZON_MIN:
        state1 = apply_event(state0, event)
        status1 = state1.load_status()
        # loads that were on through the substation but are now cut off
        for l in LOADS:
            if status0[l.id] == "supplied" and status1[l.id] != "supplied":
                set_on(l.id, te, False)
        kept = _still_feasible(state1, current)
        for l in set(current) - set(kept):
            set_on(l, te, False)
            actions.append({"step": "-", "time_min": te, "load": l, "name": LOAD_BY_ID[l].name,
                            "category": LOAD_BY_ID[l].category, "resource": current[l], "kw": state0.demand_kw[l],
                            "action": "Supply lost after event", "phase": "event"})
        if method == "full":
            plan1 = optimize_plan(state1, prev_assignment=kept)
            for l in set(kept) - set(plan1.assignment):     # shed to make room for higher priority
                set_on(l, te, False)
                actions.append({"step": "-", "time_min": te, "load": l, "name": LOAD_BY_ID[l].name,
                                "category": LOAD_BY_ID[l].category, "resource": kept[l], "kw": state0.demand_kw[l],
                                "action": "Shed to free capacity", "phase": "re-plan"})
            moves = {l for l, r in plan1.assignment.items() if kept.get(l) != r}
            seq = _make_sequence(plan1.assignment, state1.demand_kw, "optimizer", start_min=te, only=moves)
            for s in seq:
                if s["time_min"] < HORIZON_MIN:
                    set_on(s["load"], s["time_min"], True)
                    actions.append({**s, "phase": "re-plan"})
            final_assign = dict(plan1.assignment)
            final_state = state1
        else:
            reach, cap = state1.reach(), state1.capacities()
            used = {r: sum(state1.demand_kw[l] for l, rr in kept.items() if rr == r) for r in cap}
            final_assign = dict(kept)
            for s in pending:
                l, r = s["load"], s["resource"]
                if status1[l] == "de-energised" and l in reach.get(r, set()) and used[r] + state1.demand_kw[l] <= cap[r] + 1e-6:
                    used[r] += state1.demand_kw[l]
                    final_assign[l] = r
                    if s["time_min"] < HORIZON_MIN:
                        set_on(l, s["time_min"], True)
                    actions.append({**s, "phase": "initial plan (continued)"})
                else:
                    actions.append({**s, "action": "Skipped: resource no longer usable", "phase": "initial plan (continued)"})
            final_state = state1
    else:
        for s in pending:
            if s["time_min"] < HORIZON_MIN:
                set_on(s["load"], s["time_min"], True)
            actions.append({**s, "phase": "initial plan"})
        final_assign = dict(plan0.assignment)
        final_state = state0

    for l in log:                      # repair crews finish at the horizon
        set_on(l, HORIZON_MIN, True)
    tl = Timeline(method, log, plan0, plan1, event, actions)
    tl.metrics = timeline_metrics(tl, state0, final_state, final_assign)
    return tl


def off_minutes(changes: list[tuple[int, bool]]) -> float:
    total, last_t, last_on = 0.0, 0, changes[0][1]
    for t, on in changes[1:]:
        if not last_on:
            total += t - last_t
        last_t, last_on = t, on
    if not last_on:
        total += HORIZON_MIN - last_t
    return total


def timeline_metrics(tl: Timeline, state0: NetworkState, final_state: NetworkState,
                     final_assign: dict[str, str]) -> dict:
    d = state0.demand_kw
    off = {l: off_minutes(c) for l, c in tl.log.items()}
    wens = sum(LOAD_BY_ID[l].weight * d[l] * m / 60 for l, m in off.items())
    ens = sum(d[l] * m / 60 for l, m in off.items())
    status_final = final_state.load_status()
    crit = [l.id for l in LOADS if l.category in CRITICAL and status_final[l.id] == "de-energised"]
    def final_on_time(l):
        ch = tl.log[l]
        offs = [i for i, (_, on) in enumerate(ch) if not on]
        if not offs:
            return 0
        nxt = [t for t, on in ch[offs[-1] + 1:] if on]
        return nxt[0] if nxt else HORIZON_MIN
    crit_affected = [l for l in crit if any(not on for _, on in tl.log[l])]
    crit_time = max((final_on_time(l) for l in crit_affected), default=0)
    cap = final_state.capacities()
    usable = sum(c for c in cap.values())
    used = sum(d[l] for l in final_assign)
    before_repair = {l: tl.log[l][-2][1] if len(tl.log[l]) > 1 and tl.log[l][-1][0] == HORIZON_MIN else tl.log[l][-1][1]
                     for l in tl.log}
    return {
        "weighted_energy_not_served": round(wens, 1),
        "energy_not_served_kwh": round(ens, 1),
        "critical_restoration_time_min": crit_time,
        "critical_loads_affected": len(crit_affected),
        "critical_loads_unserved_before_repair": sum(1 for l in crit_affected if not before_repair[l]),
        "served_kw_from_resources": round(used, 1),
        "usable_capacity_kw": round(usable, 1),
        "utilisation": round(used / usable, 3) if usable > 0 else None,
        "switching_steps": sum(1 for a in tl.actions if isinstance(a["step"], int) and not a["action"].startswith("Skipped")),
    }


# ---------------------------------------------------------------------------
# Scenarios
# ---------------------------------------------------------------------------
def demo_state(seed: int = 11, fault_segment: str = "S1-1") -> NetworkState:
    """The fixed demonstration scenario used by the dashboard and the slides."""
    from .network import default_resources
    from .sensors import demand_snapshot
    rng = np.random.default_rng(seed)
    return NetworkState({fault_segment}, demand_snapshot(rng), default_resources())


def random_state(rng: np.random.Generator) -> NetworkState:
    from .network import SEGMENTS, default_resources
    from .sensors import demand_snapshot
    res = default_resources()
    for r in res:
        r.available = bool(rng.random() < 0.9)
        if r.id == "DG1":
            r.capacity_kw = float(rng.integers(15, 51) * 10)
        elif r.id == "BESS1":
            r.soc = float(round(rng.uniform(0.2, 1.0), 2))
        elif r.id == "TS1":
            r.capacity_kw = float(rng.integers(10, 41) * 10)
        elif r.id == "TS2":
            r.capacity_kw = float(rng.integers(10, 31) * 10)
    return NetworkState({str(rng.choice(SEGMENTS))}, demand_snapshot(rng), res)


def random_event(rng: np.random.Generator, state: NetworkState) -> dict | None:
    from .network import SEGMENTS
    u = rng.random()
    k = int(rng.integers(1, 5))
    if u < 0.2:
        return None
    if u < 0.6:
        avail = [r.id for r in state.resources if r.available]
        return {"type": "resource_failure", "resource": str(rng.choice(avail)), "after_step": k} if avail else None
    healthy = [s for s in SEGMENTS if s not in state.faults]
    return {"type": "new_fault", "segment": str(rng.choice(healthy)), "after_step": k}
