from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ProjectConfig:
    """Project-level settings shared by training and inference."""

    seed: int = 42
    target: str = "HeartDiseaseorAttack"
    data_path: Path = Path("data/heart_disease_health_indicators_BRFSS2015.csv")
    model_dir: Path = Path("models")
    reports_dir: Path = Path("reports")


@dataclass(frozen=True)
class SplitConfig:
    """Leakage-safe train/validation/test split configuration."""

    holdout_fraction_total: float = 0.10
    validation_share_of_holdout: float = 0.50


@dataclass(frozen=True)
class TrainingConfig:
    """Model-search settings."""

    fast_mode: bool = False
    cv_folds: int = 5
    n_iter: int = 12
    search_n_jobs: int = -1
    model_n_jobs: int = 1
    verbose: int = 1
    tuning_metric: str = "average_precision"


@dataclass(frozen=True)
class EvaluationConfig:
    """Threshold and reporting settings for imbalanced classification."""

    positive_label: int = 1
    threshold_grid: np.ndarray = field(
        default_factory=lambda: np.round(np.arange(0.05, 0.951, 0.01), 2)
    )
    beta_scores: tuple[int, ...] = (2, 3, 4, 5)
    minimum_recall: float = 0.90
    selection_metric: str = "F2"
