"""Synthetic sensor data for the simulated network.

Each segment reports, once per minute, the voltage at its downstream bus (per
unit) and the current through the segment (amperes, 11 kV feeder). Faults are
injected with simple physical rules:

* short_circuit at segment k: one minute of fault current (5-10x) through the
  path substation -> k with a voltage dip, then the protection at the upstream
  end of k trips. Segment k and everything downstream goes dead.
* open_conductor at segment k: no fault current; k and everything downstream
  loses voltage and current immediately.

These rules are simplifications chosen for a classroom prototype. Real fault
waveforms are far messier than this.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .network import LOADS, SEGMENT_PARENT, SEGMENTS, path_from_substation

KV = 11.0
PF = 0.95
FAULT_TYPES = ["short_circuit", "open_conductor"]


def kw_to_amps(kw: float) -> float:
    return kw / (np.sqrt(3) * KV * PF)


def demand_snapshot(rng: np.random.Generator, spread: float = 0.15) -> dict[str, float]:
    """Current demand of every load: nominal value +/- spread (uniform)."""
    return {l.id: round(l.nominal_kw * rng.uniform(1 - spread, 1 + spread), 1) for l in LOADS}


def _downstream(seg: str) -> set[str]:
    return {s for s in SEGMENTS if seg in path_from_substation(s)}


def simulate_readings(demand_kw: dict[str, float], events: list[dict], rng: np.random.Generator,
                      minutes: int = 120) -> pd.DataFrame:
    """Minute-by-minute readings for every segment.

    events: list of {"segment", "type", "minute"}; applied in time order.
    Returns long-format DataFrame: minute, segment, voltage_pu, current_a.
    """
    t = np.arange(minutes)
    profile = 1 + 0.06 * np.sin(2 * np.pi * (t / minutes + rng.uniform()))  # slow load drift
    seg_kw = {s: sum(demand_kw[l.id] for l in LOADS if l.segment == s) for s in SEGMENTS}

    dead_from = {s: minutes for s in SEGMENTS}        # minute a segment loses supply
    spikes: list[tuple[int, str]] = []                # (minute, faulted segment)
    for ev in sorted(events, key=lambda e: e["minute"]):
        for s in _downstream(ev["segment"]):
            dead_from[s] = min(dead_from[s], ev["minute"] + (1 if ev["type"] == "short_circuit" else 0))
        if ev["type"] == "short_circuit":
            spikes.append((ev["minute"], ev["segment"]))

    rows = []
    for s in SEGMENTS:
        down = _downstream(s)
        for m in t:
            alive_down = [d for d in down if dead_from[d] > m]
            kw = sum(seg_kw[d] for d in alive_down) * profile[m]
            alive = dead_from[s] > m
            if alive:
                v = 1.0 - 0.012 * len(path_from_substation(s)) - 0.00002 * kw + rng.normal(0, 0.004)
                i = kw_to_amps(kw) * (1 + rng.normal(0, 0.02))
            else:
                v = abs(rng.normal(0, 0.004))
                i = abs(rng.normal(0, 0.3))
            for sm, fseg in spikes:
                if m == sm and s in path_from_substation(fseg):
                    i = kw_to_amps(kw) * rng.uniform(5, 10)
                    v = rng.uniform(0.15, 0.45) if s == fseg else rng.uniform(0.45, 0.8)
            rows.append((int(m), s, float(v), float(i)))
    return pd.DataFrame(rows, columns=["minute", "segment", "voltage_pu", "current_a"])


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def minute_features(df: pd.DataFrame, baseline_window: int = 30) -> pd.DataFrame:
    """Per-minute features used by the anomaly detector.

    voltage_pu, current ratio vs. the rolling median of the previous
    `baseline_window` minutes, and the voltage of the parent bus (1.0 at the
    substation).
    """
    wide_v = df.pivot(index="minute", columns="segment", values="voltage_pu")
    wide_i = df.pivot(index="minute", columns="segment", values="current_a")
    base = wide_i.shift(1).rolling(baseline_window, min_periods=10).median()
    ratio = (wide_i / base.clip(lower=1.0)).fillna(1.0)
    out = []
    for s in SEGMENTS:
        parent = SEGMENT_PARENT[s]
        pv = wide_v[parent] if parent else pd.Series(1.0, index=wide_v.index)
        out.append(pd.DataFrame({"minute": wide_v.index, "segment": s, "voltage_pu": wide_v[s].values,
                                 "current_ratio": ratio[s].values, "parent_voltage_pu": pv.values}))
    return pd.concat(out, ignore_index=True)


WINDOW_FEATURES = ["min_voltage", "max_current_ratio", "final_voltage", "final_current_ratio", "parent_final_voltage"]


def window_features(df: pd.DataFrame, event_minute: int, pre: int = 30, post: int = 10) -> pd.DataFrame:
    """Summary features per segment around an event minute (for fault classification)."""
    rows = []
    for s in SEGMENTS:
        d = df[df.segment == s].set_index("minute")
        before = d.loc[event_minute - pre:event_minute - 1]
        after = d.loc[event_minute:event_minute + post]
        settled = d.loc[event_minute + 2:event_minute + post]
        i_pre = max(before.current_a.mean(), 1.0)
        parent = SEGMENT_PARENT[s]
        if parent:
            p = df[(df.segment == parent) & (df.minute.between(event_minute + 2, event_minute + post))]
            pfv = p.voltage_pu.mean()
        else:
            pfv = 1.0
        rows.append({
            "segment": s,
            "min_voltage": after.voltage_pu.min(),
            "max_current_ratio": after.current_a.max() / i_pre,
            "final_voltage": settled.voltage_pu.mean(),
            "final_current_ratio": settled.current_a.mean() / i_pre,
            "parent_final_voltage": pfv,
        })
    return pd.DataFrame(rows)


def true_labels(events: list[dict]) -> dict[str, str]:
    """Ground-truth class of each segment for a set of simultaneous faults."""
    lab = {s: "normal" for s in SEGMENTS}
    for ev in events:
        f = ev["segment"]
        for s in SEGMENTS:
            path = path_from_substation(s)
            if s == f:
                lab[s] = ev["type"]
            elif f in path and lab[s] == "normal":
                lab[s] = "downstream_outage"
            elif s in path_from_substation(f) and lab[s] == "normal":
                lab[s] = "upstream_supplied"
    return lab
