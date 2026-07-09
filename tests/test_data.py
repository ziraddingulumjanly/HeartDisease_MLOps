from __future__ import annotations

import numpy as np
import pandas as pd

from brfss_heart_disease.data import make_train_valid_test_split, split_features_target


def test_split_features_target() -> None:
    data = pd.DataFrame({"a": [1, 2], "HeartDiseaseorAttack": [0, 1]})
    features, labels = split_features_target(data, "HeartDiseaseorAttack")

    assert features.columns.tolist() == ["a"]
    assert labels.tolist() == [0, 1]


def test_make_train_valid_test_split_preserves_total_rows() -> None:
    rng = np.random.default_rng(42)
    features = pd.DataFrame({"x": rng.normal(size=100), "z": rng.integers(0, 2, size=100)})
    labels = pd.Series([0] * 80 + [1] * 20)

    x_train, x_valid, x_test, y_train, y_valid, y_test = make_train_valid_test_split(
        features,
        labels,
        holdout_fraction_total=0.20,
        validation_share_of_holdout=0.50,
        seed=42,
    )

    assert len(x_train) + len(x_valid) + len(x_test) == 100
    assert len(y_train) == 80
    assert len(y_valid) == 10
    assert len(y_test) == 10
    assert y_train.mean() == 0.20
