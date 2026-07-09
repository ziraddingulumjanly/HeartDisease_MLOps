from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def _finalize_plot(output_path: str | Path | None = None) -> None:
    plt.tight_layout()
    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def plot_class_distribution(class_view: pd.DataFrame, output_path: str | Path | None = None) -> None:
    """Plot target-class counts using Matplotlib only."""

    plt.figure(figsize=(6, 4))
    plt.bar(class_view["label"].astype(str), class_view["count"])
    plt.title("Target class distribution")
    plt.xlabel("Heart disease or attack reported")
    plt.ylabel("Respondents")
    _finalize_plot(output_path)


def plot_metric_bars(
    frame: pd.DataFrame,
    *,
    label_column: str,
    metric_column: str,
    title: str,
    output_path: str | Path | None = None,
) -> None:
    """Plot a horizontal metric comparison bar chart."""

    ordered = frame.sort_values(metric_column, ascending=True)
    plt.figure(figsize=(11, max(4, 0.45 * len(ordered))))
    plt.barh(ordered[label_column], ordered[metric_column])
    plt.title(title)
    plt.xlabel(metric_column)
    plt.ylabel("")
    _finalize_plot(output_path)


def plot_threshold_tradeoffs(
    threshold_table: pd.DataFrame,
    *,
    sampler_label: str,
    output_path: str | Path | None = None,
) -> None:
    """Plot precision, recall, and F-score trade-offs over thresholds."""

    plt.figure(figsize=(10, 5))
    for metric_name in ["precision", "recall", "F2", "F4", "F5"]:
        plt.plot(threshold_table["threshold"], threshold_table[metric_name], label=metric_name)
    plt.title(f"Validation threshold trade-offs: {sampler_label}")
    plt.xlabel("Probability threshold")
    plt.ylabel("Score")
    plt.legend()
    _finalize_plot(output_path)


def plot_precision_recall_curves(
    *,
    y_true: pd.Series | np.ndarray,
    probability_by_sampler: dict[str, np.ndarray],
    output_path: str | Path | None = None,
) -> None:
    """Plot test precision-recall curves."""

    plt.figure(figsize=(8, 6))
    for sampler_label, y_prob in probability_by_sampler.items():
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)
        plt.plot(recall, precision, label=f"{sampler_label} | PR-AUC={pr_auc:.3f}")

    prevalence = float(np.mean(y_true))
    plt.axhline(y=prevalence, linestyle="--", label=f"Prevalence baseline={prevalence:.3f}")
    plt.title("Precision-recall curves on untouched test data")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    _finalize_plot(output_path)


def plot_roc_curves(
    *,
    y_true: pd.Series | np.ndarray,
    probability_by_sampler: dict[str, np.ndarray],
    output_path: str | Path | None = None,
) -> None:
    """Plot test ROC curves."""

    plt.figure(figsize=(8, 6))
    for sampler_label, y_prob in probability_by_sampler.items():
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)
        plt.plot(fpr, tpr, label=f"{sampler_label} | ROC-AUC={auc:.3f}")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("ROC curves on untouched test data")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.legend()
    _finalize_plot(output_path)


def plot_confusion_matrix(
    *,
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    title: str,
    output_path: str | Path | None = None,
) -> None:
    """Plot a confusion matrix with Matplotlib only."""

    y_hat = (np.asarray(y_prob) >= threshold).astype(int)
    matrix = confusion_matrix(y_true, y_hat, labels=[0, 1])

    plt.figure(figsize=(5, 4))
    plt.imshow(matrix)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1], ["0", "1"])
    plt.yticks([0, 1], ["0", "1"])

    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            plt.text(col_idx, row_idx, str(matrix[row_idx, col_idx]), ha="center", va="center")

    _finalize_plot(output_path)


def plot_feature_importance(
    importance_table: pd.DataFrame,
    *,
    top_n: int = 15,
    output_path: str | Path | None = None,
) -> None:
    """Plot top feature importances from the fitted XGBoost model."""

    top_features = importance_table.head(top_n).sort_values("importance", ascending=True)
    plt.figure(figsize=(9, 7))
    plt.barh(top_features["feature"], top_features["importance"])
    plt.title(f"Top {top_n} XGBoost feature importances")
    plt.xlabel("Importance")
    plt.ylabel("")
    _finalize_plot(output_path)
