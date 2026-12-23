"""Fault / outage detection and fault classification.

Two trained models, both fitted on synthetic data from sensors.py:

1. IsolationForest (unsupervised) on per-minute readings of every segment.
   It is trained on normal operation only and flags minutes that look unusual.
2. RandomForestClassifier (supervised) on 10-minute window features around the
   detected event. It labels each segment as normal, short_circuit,
   open_conductor, downstream_outage or upstream_supplied.

The faulted segment(s) are the ones the classifier labels as short_circuit or
open_conductor. Because the synthetic fault signatures are clean, both models
score very high on synthetic test data; that says nothing about real feeders.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from .network import SEGMENTS
from .sensors import (FAULT_TYPES, WINDOW_FEATURES, demand_snapshot, minute_features,
                      simulate_readings, true_labels, window_features)

MINUTE_FEATURES = ["voltage_pu", "current_ratio", "parent_voltage_pu"]
FAULT_CLASSES = {"short_circuit", "open_conductor"}


def random_fault_events(rng: np.random.Generator, minute: int | None = None) -> list[dict]:
    return [{"segment": str(rng.choice(SEGMENTS)), "type": str(rng.choice(FAULT_TYPES)),
             "minute": int(minute if minute is not None else rng.integers(60, 100))}]


@dataclass
class DetectionResult:
    minute_scores: pd.DataFrame      # per segment-minute anomaly score and flag
    event_minute: int | None
    segment_table: pd.DataFrame      # per segment window features + predicted class
    faulted_segments: list[str]


class FaultDetector:
    def __init__(self, seed: int = 7):
        self.seed = seed
        self.iforest = IsolationForest(n_estimators=200, contamination=0.002, random_state=seed)
        self.clf = RandomForestClassifier(n_estimators=200, random_state=seed)
        self.threshold = 0.0

    # ------------------------------------------------------------------ fit
    def build_classifier_data(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        frames = []
        for k in range(n):
            demand = demand_snapshot(rng)
            if k % 5 == 0:   # some fault-free windows so 'normal' is represented
                events, m = [], int(rng.integers(60, 100))
            else:
                events = random_fault_events(rng)
                m = events[0]["minute"]
            df = simulate_readings(demand, events, rng)
            wf = window_features(df, m)
            lab = true_labels(events)
            wf["label"] = wf.segment.map(lab)
            frames.append(wf)
        return pd.concat(frames, ignore_index=True)

    def fit(self, n_normal_runs: int = 40, n_classifier_runs: int = 300) -> "FaultDetector":
        rng = np.random.default_rng(self.seed)
        normal = [minute_features(simulate_readings(demand_snapshot(rng), [], rng))
                  for _ in range(n_normal_runs)]
        normal = pd.concat(normal, ignore_index=True)
        normal = normal[normal.minute >= 10]
        self.iforest.fit(normal[MINUTE_FEATURES].values)
        train = self.build_classifier_data(n_classifier_runs, rng)
        self.clf.fit(train[WINDOW_FEATURES].values, train.label.values)
        return self

    # --------------------------------------------------------------- detect
    def score_minutes(self, readings: pd.DataFrame) -> pd.DataFrame:
        mf = minute_features(readings)
        mf["anomaly_score"] = -self.iforest.decision_function(mf[MINUTE_FEATURES].values)
        mf["flagged"] = self.iforest.predict(mf[MINUTE_FEATURES].values) == -1
        mf.loc[mf.minute < 10, "flagged"] = False   # rolling baseline not ready yet
        return mf

    @staticmethod
    def first_event_minute(scores: pd.DataFrame) -> int | None:
        """First minute at which some segment is flagged for three consecutive minutes."""
        flags = scores.pivot(index="minute", columns="segment", values="flagged")
        run = flags & flags.shift(-1, fill_value=False) & flags.shift(-2, fill_value=False)
        hit = run.any(axis=1)
        return int(hit[hit].index[0]) if hit.any() else None

    def detect(self, readings: pd.DataFrame) -> DetectionResult:
        scores = self.score_minutes(readings)
        m = self.first_event_minute(scores)
        if m is None or m + 10 > readings.minute.max():
            table = pd.DataFrame({"segment": SEGMENTS, "predicted": "normal", "confidence": 1.0})
            return DetectionResult(scores, None, table, [])
        wf = window_features(readings, m)
        proba = self.clf.predict_proba(wf[WINDOW_FEATURES].values)
        wf["predicted"] = self.clf.classes_[proba.argmax(axis=1)]
        wf["confidence"] = proba.max(axis=1).round(3)
        flagged = scores[scores.minute.between(m, m + 10)].groupby("segment").flagged.any()
        wf["flagged_by_iforest"] = wf.segment.map(flagged)
        faulted = wf[wf.predicted.isin(FAULT_CLASSES)].segment.tolist()
        return DetectionResult(scores, m, wf, faulted)

    # ------------------------------------------------------------- evaluate
    def evaluate(self, n_fault_runs: int = 150, n_normal_runs: int = 50, seed: int = 1234) -> dict:
        """Held-out evaluation on fresh synthetic runs (different random seed)."""
        rng = np.random.default_rng(seed)
        y_true, y_pred = [], []
        detected = located = type_ok = 0
        for _ in range(n_fault_runs):
            events = random_fault_events(rng)
            df = simulate_readings(demand_snapshot(rng), events, rng)
            res = self.detect(df)
            if res.event_minute is not None:
                detected += 1
                lab = true_labels(events)
                y_true += [lab[s] for s in res.segment_table.segment]
                y_pred += list(res.segment_table.predicted)
                if res.faulted_segments == [events[0]["segment"]]:
                    located += 1
                    pred_type = res.segment_table.set_index("segment").predicted[events[0]["segment"]]
                    type_ok += int(pred_type == events[0]["type"])
        false_alarms = 0
        for _ in range(n_normal_runs):
            df = simulate_readings(demand_snapshot(rng), [], rng)
            false_alarms += int(self.detect(df).event_minute is not None)
        labels = sorted(set(y_true) | set(y_pred))
        return {
            "fault_runs": n_fault_runs,
            "normal_runs": n_normal_runs,
            "detection_rate": detected / n_fault_runs,
            "false_alarm_rate": false_alarms / n_normal_runs,
            "location_accuracy": located / n_fault_runs,
            "fault_type_accuracy": type_ok / n_fault_runs,
            "classification_report": classification_report(y_true, y_pred, labels=labels,
                                                           output_dict=True, zero_division=0),
            "confusion_labels": labels,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
        }
