import numpy as np
import pytest

from restoration.network import (LOAD_BY_ID, NetworkState, default_resources, energized_segments, islands)
from restoration.planning import (demo_state, optimize_plan, simulate_timeline, static_rule_plan)
from restoration.sensors import demand_snapshot, simulate_readings


def test_fault_isolates_downstream():
    assert energized_segments({"S1-2"}) == {"S1-1", "S2-1", "S2-2", "S2-3"}
    assert islands({"S1-2"}) == [{"S1-3", "S1-4"}]


def test_new_fault_splits_island():
    isl = islands({"S1-1", "S1-3"})
    assert {"S1-2"} in isl and {"S1-4"} in isl


def test_battery_capacity_limited_by_energy():
    bess = [r for r in default_resources() if r.id == "BESS1"][0]
    # 400 kWh * 0.8 SOC over a 2 h window = 160 kW, below the 200 kW rating
    assert bess.effective_capacity(2.0) == pytest.approx(160.0)


def test_optimizer_respects_capacity_and_reach():
    st = demo_state()
    plan = optimize_plan(st)
    assert plan.status == "Optimal"
    cap, reach = st.capacities(), st.reach()
    for r, c in cap.items():
        used = sum(st.demand_kw[l] for l, rr in plan.assignment.items() if rr == r)
        assert used <= c + 1e-6
    for l, r in plan.assignment.items():
        assert l in reach[r]


def test_critical_loads_sequenced_first():
    plan = optimize_plan(demo_state())
    ranks = [LOAD_BY_ID[s["load"]].rank for s in plan.sequence]
    assert ranks == sorted(ranks)


def test_optimizer_never_below_static_on_snapshot():
    rng = np.random.default_rng(5)
    from restoration.planning import random_state
    for _ in range(40):
        st = random_state(rng)
        assert optimize_plan(st).objective >= static_rule_plan(st).objective - 1e-6


def test_replanning_recovers_hospital_after_tie_switch_loss():
    st = demo_state()
    event = {"type": "resource_failure", "resource": "TS1", "after_step": 3}
    full = simulate_timeline("full", st, event)
    noreplan = simulate_timeline("optimizer_no_replan", st, event)
    assert full.metrics["critical_loads_unserved_before_repair"] == 0
    assert noreplan.metrics["critical_loads_unserved_before_repair"] == 1
    assert full.metrics["weighted_energy_not_served"] < noreplan.metrics["weighted_energy_not_served"]


def test_short_circuit_signature():
    rng = np.random.default_rng(0)
    df = simulate_readings(demand_snapshot(rng), [{"segment": "S1-2", "type": "short_circuit", "minute": 90}], rng)
    s12 = df[(df.segment == "S1-2")].set_index("minute")
    assert s12.current_a[90] > 4 * s12.current_a[80]
    assert s12.voltage_pu[95] < 0.05
