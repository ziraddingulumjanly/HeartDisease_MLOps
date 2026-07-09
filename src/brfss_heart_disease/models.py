from __future__ import annotations

from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier


def make_samplers(seed: int) -> dict[str, object]:
    """Return the imbalance-handling strategies used in the project."""

    return {
        "Original": "passthrough",
        "RandomOverSampler": RandomOverSampler(random_state=seed),
        "RandomUnderSampler": RandomUnderSampler(random_state=seed),
    }


def make_screening_models(*, seed: int, fast_mode: bool, model_n_jobs: int) -> dict[str, dict[str, object]]:
    """Return baseline model candidates for quick validation screening."""

    return {
        "Logistic Regression": {
            "estimator": LogisticRegression(max_iter=2000, random_state=seed),
            "needs_scaling": True,
        },
        "Random Forest": {
            "estimator": RandomForestClassifier(
                n_estimators=120 if fast_mode else 250,
                max_depth=12,
                min_samples_leaf=4,
                n_jobs=model_n_jobs,
                random_state=seed,
            ),
            "needs_scaling": False,
        },
        "XGBoost": {
            "estimator": XGBClassifier(
                n_estimators=100 if fast_mode else 160,
                max_depth=4,
                learning_rate=0.08,
                subsample=0.85,
                colsample_bytree=0.85,
                eval_metric="logloss",
                tree_method="hist",
                n_jobs=model_n_jobs,
                random_state=seed,
            ),
            "needs_scaling": False,
        },
    }


def assemble_pipeline(estimator: object, *, sampler: object = "passthrough", scale: bool = False) -> Pipeline:
    """Assemble a leakage-safe imbalanced-learn pipeline."""

    steps: list[tuple[str, object]] = [("sampler", sampler)]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("classifier", estimator))
    return Pipeline(steps)


def make_xgb_candidate(*, sampler: object, seed: int, model_n_jobs: int) -> Pipeline:
    """Create the tuned XGBoost search pipeline."""

    return Pipeline(
        steps=[
            ("sampler", sampler),
            (
                "classifier",
                XGBClassifier(
                    eval_metric="logloss",
                    tree_method="hist",
                    n_jobs=model_n_jobs,
                    random_state=seed,
                ),
            ),
        ]
    )


def xgb_search_space(fast_mode: bool) -> dict[str, list[float | int]]:
    """Hyperparameter distributions for RandomizedSearchCV."""

    if fast_mode:
        return {
            "classifier__n_estimators": [80, 120],
            "classifier__max_depth": [3, 4],
            "classifier__learning_rate": [0.05, 0.08],
            "classifier__min_child_weight": [1, 3],
            "classifier__subsample": [0.8, 1.0],
            "classifier__colsample_bytree": [0.8, 1.0],
        }

    return {
        "classifier__n_estimators": [80, 120, 160, 220],
        "classifier__max_depth": [3, 4, 5, 6],
        "classifier__learning_rate": [0.03, 0.05, 0.08, 0.12],
        "classifier__min_child_weight": [1, 3, 5],
        "classifier__subsample": [0.8, 0.9, 1.0],
        "classifier__colsample_bytree": [0.8, 0.9, 1.0],
    }
