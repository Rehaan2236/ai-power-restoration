"""One object holding every result of the current scenario, so all views stay consistent.

The fields are filled in app.py from the real `restoration` pipeline. The
helpers here only classify those results for display.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from restoration.detection import DetectionResult
from restoration.network import CRITICAL, LOAD_BY_ID, LOADS, NetworkState
from restoration.planning import Plan, Timeline

from .theme import AMBER, GREY, RED, TEAL

# load outcome -> (label, colour, css tone)
OUTCOME = {
    "supplied": ("Supplied by substation", TEAL, "teal"),
    "restored": ("Restoration recommended", AMBER, "amber"),
    "faulted": ("Faulted segment: waits for repair", RED, "red"),
    "capacity": ("Not restored: insufficient capacity", GREY, "grey"),
    "unreachable": ("Not restored: no resource can reach", GREY, "grey"),
}


@dataclass
class Scenario:
    # inputs
    fault_segment: str
    fault_type: str
    seed: int
    window_h: float
    event: dict | None
    fault_minute: int
    # pipeline results
    demand: dict[str, float]
    readings: pd.DataFrame
    det: DetectionResult
    state: NetworkState
    plan: Plan
    static: Plan
    prio: list[dict]
    runs: dict[str, Timeline]
    state_after_event: NetworkState | None
    # session
    approval: dict | None = None
    plan_key: str = ""
    updated_at: str = ""
    status: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        self.status = self.state.load_status()

    # ------------------------------------------------------------------ helpers
    @property
    def detected_faults(self) -> set[str]:
        return set(self.det.faulted_segments)

    @property
    def off_loads(self) -> list:
        return [l for l in LOADS if self.status[l.id] != "supplied"]

    @property
    def approved(self) -> bool:
        return bool(self.approval) and self.approval.get("key") == self.plan_key

    @property
    def approval_stale(self) -> bool:
        return bool(self.approval) and self.approval.get("key") != self.plan_key

    def outcome(self, load_id: str, state: NetworkState | None = None,
                assignment: dict[str, str] | None = None) -> str:
        """Display class of a load under a state and an assignment (defaults: current state + plan)."""
        state = state or self.state
        assignment = self.plan.assignment if assignment is None else assignment
        s = state.load_status()[load_id]
        if s == "supplied":
            return "supplied"
        if s == "faulted segment":
            return "faulted"
        if load_id in assignment:
            return "restored"
        reach = state.reach()
        return "capacity" if any(load_id in ls for ls in reach.values()) else "unreachable"

    def network_status(self) -> tuple[str, str]:
        """(label, css tone) derived from the simulated state and the session approval."""
        if not self.off_loads:
            return "NORMAL", "normal"
        if not self.approved:
            return "FAULT DETECTED", "fault"
        if self.plan.unserved:
            return "PARTIALLY RESTORED", "partial"
        return "RESTORATION IN PROGRESS", "progress"

    def critical_off(self) -> list:
        return [l for l in self.off_loads if l.category in CRITICAL]

    def load_name(self, load_id: str) -> str:
        return LOAD_BY_ID[load_id].name
