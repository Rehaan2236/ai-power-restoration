"""Batch evaluation on random simulated scenarios.

Run:  python -m restoration.evaluation
Writes results/scenario_results.csv, results/summary.json and
results/detection_metrics.json. Every number comes from running the code on
synthetic scenarios; none of it is field data.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .detection import FaultDetector
from .planning import random_event, random_state, simulate_timeline

METHODS = {"static": "Static rule-based baseline",
           "optimizer_no_replan": "Optimizer, no re-planning",
           "full": "Optimizer + dynamic re-planning"}
OUT = Path(__file__).resolve().parent.parent / "results"


def run_planning_eval(n: int = 500, seed: int = 2026) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        state = random_state(rng)
        event = random_event(rng, state)
        for m in METHODS:
            tl = simulate_timeline(m, state, event)
            rows.append({"scenario": i, "method": m, "event": event["type"] if event else "none",
                         "solve_ms": round(tl.plan_initial.solve_ms, 2), **tl.metrics})
    df = pd.DataFrame(rows)
    summary = {"scenarios": n, "seed": seed, "methods": {}}
    base = df[df.method == "static"].set_index("scenario")
    for m, label in METHODS.items():
        d = df[df.method == m].set_index("scenario")
        crit = d[d.critical_loads_affected > 0]
        summary["methods"][m] = {
            "label": label,
            "mean_weighted_energy_not_served": round(d.weighted_energy_not_served.mean(), 1),
            "mean_energy_not_served_kwh": round(d.energy_not_served_kwh.mean(), 1),
            "mean_critical_restoration_time_min": round(crit.critical_restoration_time_min.mean(), 1),
            "scenarios_with_critical_load_unserved_before_repair_pct":
                round(100 * (crit.critical_loads_unserved_before_repair > 0).mean(), 1),
            "mean_utilisation_pct": round(100 * d.utilisation.dropna().mean(), 1),
            "mean_solve_ms": round(d.solve_ms.mean(), 1),
            "better_than_static_pct": round(100 * (d.weighted_energy_not_served < base.weighted_energy_not_served - 1e-6).mean(), 1),
            "worse_than_static_pct": round(100 * (d.weighted_energy_not_served > base.weighted_energy_not_served + 1e-6).mean(), 1),
        }
    summary["events"] = df[df.method == "static"].event.value_counts().to_dict()
    summary["scenarios_with_critical_loads_affected"] = int((base.critical_loads_affected > 0).sum())
    return df, summary


def main():
    OUT.mkdir(exist_ok=True)
    df, summary = run_planning_eval()
    df.to_csv(OUT / "scenario_results.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    det = FaultDetector().fit().evaluate()
    (OUT / "detection_metrics.json").write_text(json.dumps(det, indent=2))
    print({k: v for k, v in det.items() if k not in ("classification_report", "confusion_matrix")})


if __name__ == "__main__":
    main()
