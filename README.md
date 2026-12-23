# AI-Based Dynamic Power Restoration and Resource Allocation System (student prototype)

A runnable prototype of the case study: it detects a fault on a simulated
distribution network, ranks the affected loads, allocates generator, battery
and tie-switch capacity with an integer program, recommends a switching
sequence, and re-plans when a resource fails or a new fault appears. An
interactive Streamlit dashboard shows every step.

**Scope.** Everything runs on a small simulated network with synthetic sensor
data. The dashboard only recommends actions. It never connects to or controls
real equipment.

## What is implemented

| Part | How it works | File |
|---|---|---|
| Simulated network | 11 kV, 2 feeders, 7 segments, 11 loads, 4 resources (DG1 generator, BESS1 battery, TS1/TS2 tie switches) | `restoration/network.py` |
| Sensor data | Minute-by-minute voltage and current; short circuits and open conductors injected with simple rules | `restoration/sensors.py` |
| Fault detection | scikit-learn `IsolationForest`, trained on normal readings only | `restoration/detection.py` |
| Fault type and location | scikit-learn `RandomForestClassifier` on 10-minute event windows | `restoration/detection.py` |
| Load prioritization | Rule-based: Hospital > Emergency services > Industrial > Residential; weight per kW 100 / 80 / 20 / 5 | `restoration/network.py`, `planning.py` |
| Resource allocation | Integer program in PuLP (CBC solver): maximise weighted kW restored, subject to capacity and reachability | `restoration/planning.py` |
| Restoration sequence | Category order first, then larger weighted demand; 10 min per switching step (assumed) | `restoration/planning.py` |
| Dynamic re-planning | After a resource failure or new fault, re-solve with the new network state | `restoration/planning.py` |
| Baseline | Static rule-based procedure: fixed priority list, resources tried in fixed order (generator first), first fit | `restoration/planning.py` |
| Batch evaluation | 500 random scenarios, three strategies, same scenarios for each | `restoration/evaluation.py` |
| Dashboard | Streamlit + Plotly "GRIDRESTORE AI" control-centre UI: network diagram, KPIs, 7 tabs, simulated "Approve recommended plan" acknowledgement | `app.py`, `ui/` |
| Tests | 8 pytest checks | `tests/test_core.py` |

**Not implemented (still proposed):** time-series forecasting (the plan uses a
demand snapshot plus a battery energy check), a database, real or IEEE
test-feeder data, power-flow checks, and reinforcement learning.

## Setup

You need Python 3.10 or newer. It was tested on Python 3.13 with streamlit 1.65,
pandas 3.0, numpy 2.5, scikit-learn 1.9, plotly 7.1 and pulp 2.9.

```bash
cd power_restoration_prototype
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

`pulp` is pinned below 3.0 because PuLP 2.x ships with the CBC solver. Newer
PuLP releases may install without a solver.

## Run

```bash
streamlit run app.py
```

The dashboard opens at http://localhost:8501. The first load takes about 15 to 30
seconds because the two detection models are trained on synthetic data and then
cached.

Things to try in the sidebar:

- **Injected fault segment / fault type:** move the fault and see the detector, ranking and plan change.
- **Backup resources:** change the generator capacity, battery state of charge or tie-switch spare capacity.
- **Mid-restoration event:** a resource failure or a new fault after step N. The *Dynamic re-planning* tab compares three strategies.

The dashboard has seven tabs: Network Overview (single-line diagram of the
simulated network with current / recommended-plan / after-event views), Fault
Detection, Load Prioritization, Resource Allocation, Restoration Sequence (with
the approval button), Dynamic Re-planning and Batch Evaluation. *Reset to
defaults* at the bottom of the sidebar restores the default scenario and clears
any approval. The approval is a session-only acknowledgement; nothing is
switched.

The presentation code lives in `ui/` (`theme.py` design tokens and CSS,
`components.py`, one module per view). It only reads results from the
`restoration` package.

You can also set the event from the URL, for example
`http://localhost:8501/?event=new_fault&segment=S1-3&after=2`.

## Tests and batch evaluation

```bash
python -m pytest -q                 # 8 tests
python -m restoration.evaluation    # about 30 s; writes results/*.json and results/scenario_results.csv
```

The *Batch evaluation* tab reads `results/summary.json`.

## Screenshots

The `screenshots/` folder holds the images used in the presentation, captured
from the running app. To capture them again:

```bash
pip install playwright
playwright install chromium
streamlit run app.py                # in one terminal
python tools/capture_screenshots.py # in another; writes screenshots/*.png
```

On Windows you can also just press Win+Shift+S on each dashboard tab.

## Results from the included run (simulation only)

From `results/summary.json` (500 scenarios, seed 2026):

| Strategy | Mean priority-weighted energy not served | Mean time to restore critical loads |
|---|---|---|
| Static rule-based baseline | 68,091 | 101.5 min |
| Optimizer, no re-planning | 67,627 | 103.4 min |
| Optimizer + re-planning | 61,025 | 83.4 min |

Optimizer + re-planning beat the baseline in 27.0% of scenarios, lost in 7.8%
(always after a mid-restoration event), and tied in the rest. The detector
scored 100% on held-out synthetic faults. That reflects how clean the simulated
signatures are, not real-world accuracy.

## Assumptions to state when presenting

- The network, demand, fault signatures and resource values are synthetic.
- Switching takes 10 minutes per step, and repairs finish at 180 minutes.
- The battery's usable power is capped at the stored energy divided by the restoration window (2 h by default).
- Each load is supplied by exactly one resource. There is no power-flow or voltage check.
