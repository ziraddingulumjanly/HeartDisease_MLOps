from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def load_brfss_data(data_path: str | Path, target: str) -> pd.DataFrame:
    """Load the BRFSS CSV and validate the required target column."""

    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Data file not found: {path}. Place the BRFSS CSV in data/ or pass --data-path."
        )

    data = pd.read_csv(path)
    if target not in data.columns:
        raise ValueError(f"Target column {target!r} was not found in {path}.")

    return data


def split_features_target(data: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    """Separate feature matrix and integer target vector."""

    if target not in data.columns:
        raise ValueError(f"Target column {target!r} is missing from the dataframe.")

    features = data.drop(columns=target)
    labels = data[target].astype(int)
    return features, labels


def make_train_valid_test_split(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    holdout_fraction_total: float,
    validation_share_of_holdout: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Create a stratified train/validation/test split.

    The default mirrors the notebook: 90% train, 5% validation, 5% test.
    """

    if not 0 < holdout_fraction_total < 1:
        raise ValueError("holdout_fraction_total must be between 0 and 1.")
    if not 0 < validation_share_of_holdout < 1:
        raise ValueError("validation_share_of_holdout must be between 0 and 1.")

    x_train, x_holdout, y_train, y_holdout = train_test_split(
        features,
        labels,
        test_size=holdout_fraction_total,
        stratify=labels,
        random_state=seed,
    )

    x_valid, x_test, y_valid, y_test = train_test_split(
        x_holdout,
        y_holdout,
        test_size=validation_share_of_holdout,
        stratify=y_holdout,
        random_state=seed,
    )

    return x_train, x_valid, x_test, y_train, y_valid, y_test


def describe_split(y_train: pd.Series, y_valid: pd.Series, y_test: pd.Series) -> pd.DataFrame:
    """Return row counts and positive-class prevalence by split."""

    rows = []
    for split_name, labels in (
        ("train", y_train),
        ("validation", y_valid),
        ("test", y_test),
    ):
        rows.append(
            {
                "split": split_name,
                "rows": int(len(labels)),
                "positive_cases": int(labels.sum()),
                "positive_rate": float(labels.mean()),
            }
        )

    return pd.DataFrame(rows)
