from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

METRIC_COLUMNS = ["precision", "recall", "F2", "F3", "F4", "F5", "PR_AUC", "ROC_AUC"]


def _safe_roc_auc(y_true: pd.Series | np.ndarray, y_prob: np.ndarray) -> float:
    """Return ROC-AUC when both classes exist, otherwise NaN."""

    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_prob))


def score_from_probabilities(
    *,
    model_label: str,
    sampling_label: str,
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float | int | str]:
    """Evaluate predicted probabilities at a chosen classification threshold."""

    y_prob = np.asarray(y_prob, dtype=float)
    y_hat = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_hat, labels=[0, 1]).ravel()

    return {
        "model": model_label,
        "sampling": sampling_label,
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_hat, zero_division=0)),
        "recall": float(recall_score(y_true, y_hat, zero_division=0)),
        "F2": float(fbeta_score(y_true, y_hat, beta=2, zero_division=0)),
        "F3": float(fbeta_score(y_true, y_hat, beta=3, zero_division=0)),
        "F4": float(fbeta_score(y_true, y_hat, beta=4, zero_division=0)),
        "F5": float(fbeta_score(y_true, y_hat, beta=5, zero_division=0)),
        "PR_AUC": float(average_precision_score(y_true, y_prob)),
        "ROC_AUC": _safe_roc_auc(y_true, y_prob),
        "TP": int(tp),
        "FN": int(fn),
        "FP": int(fp),
        "TN": int(tn),
    }


def threshold_sweep(
    *,
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
    model_label: str = "Tuned XGBoost",
    sampling_label: str = "",
) -> pd.DataFrame:
    """Score one model over many probability thresholds."""

    rows = [
        score_from_probabilities(
            model_label=model_label,
            sampling_label=sampling_label,
            y_true=y_true,
            y_prob=y_prob,
            threshold=float(threshold),
        )
        for threshold in thresholds
    ]
    return pd.DataFrame(rows)


def build_validation_scenarios(
    *,
    validation_probabilities: dict[str, np.ndarray],
    y_valid: pd.Series | np.ndarray,
    thresholds: np.ndarray,
    beta_scores: tuple[int, ...],
    minimum_recall: float,
) -> pd.DataFrame:
    """Choose candidate operating thresholds from validation results only."""

    scenario_rows: list[pd.Series] = []

    for sampler_label, valid_prob in validation_probabilities.items():
        table = threshold_sweep(
            y_true=y_valid,
            y_prob=valid_prob,
            thresholds=thresholds,
            sampling_label=sampler_label,
        )

        for beta in beta_scores:
            metric_name = f"F{beta}"
            chosen = table.loc[table[metric_name].idxmax()].copy()
            chosen["scenario"] = f"Maximise {metric_name}"
            scenario_rows.append(chosen)

        high_recall = table[table["recall"] >= minimum_recall]
        if not high_recall.empty:
            chosen = high_recall.sort_values(["precision", "F2"], ascending=False).iloc[0].copy()
            chosen["scenario"] = f"At least {int(minimum_recall * 100)}% recall"
            scenario_rows.append(chosen)

    if not scenario_rows:
        raise ValueError("No validation scenarios were generated. Check thresholds and probabilities.")

    return pd.DataFrame(scenario_rows).reset_index(drop=True)


def evaluate_validation_scenarios_on_test(
    *,
    validation_scenarios: pd.DataFrame,
    test_probabilities: dict[str, np.ndarray],
    y_test: pd.Series | np.ndarray,
) -> pd.DataFrame:
    """Apply validation-chosen scenarios to the untouched test split."""

    final_rows = []
    for _, scenario in validation_scenarios.iterrows():
        sampler_label = str(scenario["sampling"])
        y_prob = test_probabilities[sampler_label]
        row = score_from_probabilities(
            model_label="Tuned XGBoost",
            sampling_label=sampler_label,
            y_true=y_test,
            y_prob=y_prob,
            threshold=float(scenario["threshold"]),
        )
        row["scenario"] = scenario["scenario"]
        final_rows.append(row)

    return pd.DataFrame(final_rows)


def select_final_scenario_from_validation(
    validation_scenarios: pd.DataFrame,
    *,
    best_sampler: str,
    selection_metric: str = "F2",
) -> pd.Series:
    """Select the final operating point using validation metrics only.

    This is the key leakage-safe selection step. Test metrics are intentionally
    not accepted by this function.
    """

    if selection_metric not in validation_scenarios.columns:
        raise ValueError(f"selection_metric={selection_metric!r} is not available.")

    candidates = validation_scenarios[validation_scenarios["sampling"] == best_sampler].copy()
    if candidates.empty:
        raise ValueError(f"No validation scenarios found for sampler {best_sampler!r}.")

    return candidates.sort_values([selection_metric, "PR_AUC"], ascending=False).iloc[0]


def percent_display(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a display copy with common metrics converted to percentages."""

    shown = frame.copy()
    available = [column for column in METRIC_COLUMNS if column in shown.columns]
    shown[available] = (shown[available] * 100).round(2)
    return shown
