from __future__ import annotations

import numpy as np
import pandas as pd

from brfss_heart_disease.metrics import (
    build_validation_scenarios,
    score_from_probabilities,
    select_final_scenario_from_validation,
    threshold_sweep,
)


def test_score_from_probabilities_returns_core_metrics() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.05, 0.35, 0.65, 0.95])

    result = score_from_probabilities(
        model_label="Example",
        sampling_label="Original",
        y_true=y_true,
        y_prob=y_prob,
        threshold=0.50,
    )

    assert result["TP"] == 2
    assert result["FP"] == 0
    assert result["FN"] == 0
    assert result["precision"] == 1.0
    assert result["recall"] == 1.0


def test_threshold_sweep_uses_all_thresholds() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.05, 0.35, 0.65, 0.95])
    thresholds = np.array([0.25, 0.50, 0.75])

    table = threshold_sweep(y_true=y_true, y_prob=y_prob, thresholds=thresholds)

    assert table.shape[0] == 3
    assert table["threshold"].tolist() == [0.25, 0.50, 0.75]


def test_final_scenario_is_selected_from_validation_not_test() -> None:
    validation_scenarios = pd.DataFrame(
        [
            {"sampling": "RandomOverSampler", "scenario": "Maximise F2", "threshold": 0.30, "F2": 0.70, "PR_AUC": 0.40},
            {"sampling": "RandomOverSampler", "scenario": "Maximise F5", "threshold": 0.10, "F2": 0.60, "PR_AUC": 0.50},
        ]
    )

    selected = select_final_scenario_from_validation(
        validation_scenarios,
        best_sampler="RandomOverSampler",
        selection_metric="F2",
    )

    assert selected["scenario"] == "Maximise F2"
    assert selected["threshold"] == 0.30


def test_build_validation_scenarios_labels_sampling_correctly() -> None:
    y_valid = np.array([0, 0, 1, 1, 1])
    probabilities = {"RandomUnderSampler": np.array([0.10, 0.20, 0.40, 0.75, 0.90])}

    scenarios = build_validation_scenarios(
        validation_probabilities=probabilities,
        y_valid=y_valid,
        thresholds=np.array([0.30, 0.50, 0.70]),
        beta_scores=(2,),
        minimum_recall=0.80,
    )

    assert set(scenarios["sampling"]) == {"RandomUnderSampler"}
    assert "Maximise F2" in set(scenarios["scenario"])
