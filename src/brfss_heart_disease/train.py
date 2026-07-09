from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold

from brfss_heart_disease.config import EvaluationConfig, ProjectConfig, SplitConfig, TrainingConfig
from brfss_heart_disease.data import (
    describe_split,
    load_brfss_data,
    make_train_valid_test_split,
    split_features_target,
)
from brfss_heart_disease.metrics import (
    build_validation_scenarios,
    evaluate_validation_scenarios_on_test,
    percent_display,
    score_from_probabilities,
    select_final_scenario_from_validation,
    threshold_sweep,
)
from brfss_heart_disease.models import (
    assemble_pipeline,
    make_samplers,
    make_screening_models,
    make_xgb_candidate,
    xgb_search_space,
)
from brfss_heart_disease.plots import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_metric_bars,
    plot_precision_recall_curves,
    plot_roc_curves,
    plot_threshold_tradeoffs,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train BRFSS heart disease risk models.")
    parser.add_argument("--data-path", type=Path, default=ProjectConfig().data_path)
    parser.add_argument("--model-dir", type=Path, default=ProjectConfig().model_dir)
    parser.add_argument("--reports-dir", type=Path, default=ProjectConfig().reports_dir)
    parser.add_argument("--seed", type=int, default=ProjectConfig().seed)
    parser.add_argument("--fast", action="store_true", help="Use a smaller search for quick smoke runs.")
    parser.add_argument("--no-plots", action="store_true", help="Skip saving report figures.")
    return parser.parse_args()


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    return value


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    project = ProjectConfig(seed=args.seed, data_path=args.data_path, model_dir=args.model_dir, reports_dir=args.reports_dir)
    split_config = SplitConfig()
    training = TrainingConfig(
        fast_mode=args.fast,
        cv_folds=3 if args.fast else 5,
        n_iter=4 if args.fast else 12,
    )
    evaluation = EvaluationConfig()

    project.model_dir.mkdir(parents=True, exist_ok=True)
    project.reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir = project.reports_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    data = load_brfss_data(project.data_path, project.target)
    features, labels = split_features_target(data, project.target)

    x_train, x_valid, x_test, y_train, y_valid, y_test = make_train_valid_test_split(
        features,
        labels,
        holdout_fraction_total=split_config.holdout_fraction_total,
        validation_share_of_holdout=split_config.validation_share_of_holdout,
        seed=project.seed,
    )

    split_summary = describe_split(y_train, y_valid, y_test)
    split_summary.to_csv(project.reports_dir / "split_summary.csv", index=False)

    dummy_model = DummyClassifier(strategy="most_frequent", random_state=project.seed)
    dummy_model.fit(x_train, y_train)
    dummy_prob = dummy_model.predict_proba(x_valid)[:, 1]
    dummy_metrics = score_from_probabilities(
        model_label="Dummy most-frequent",
        sampling_label="Original",
        y_true=y_valid,
        y_prob=dummy_prob,
        threshold=0.50,
    )
    dummy_metrics["accuracy_demo_only"] = float(accuracy_score(y_valid, dummy_model.predict(x_valid)))

    samplers = make_samplers(project.seed)
    screening_models = make_screening_models(
        seed=project.seed,
        fast_mode=training.fast_mode,
        model_n_jobs=training.model_n_jobs,
    )

    screen_rows = []
    for model_label, model_setup in screening_models.items():
        for sampler_label, sampler in samplers.items():
            candidate = assemble_pipeline(
                model_setup["estimator"],
                sampler=sampler,
                scale=bool(model_setup["needs_scaling"]),
            )
            start = time.perf_counter()
            candidate.fit(x_train, y_train)
            fit_seconds = round(time.perf_counter() - start, 2)
            valid_prob = candidate.predict_proba(x_valid)[:, 1]
            row = score_from_probabilities(
                model_label=model_label,
                sampling_label=sampler_label,
                y_true=y_valid,
                y_prob=valid_prob,
                threshold=0.50,
            )
            row["fit_seconds"] = fit_seconds
            screen_rows.append(row)

    screening_results = pd.DataFrame(screen_rows).sort_values("PR_AUC", ascending=False).reset_index(drop=True)
    screening_results.to_csv(project.reports_dir / "screening_results.csv", index=False)

    cv_strategy = StratifiedKFold(
        n_splits=training.cv_folds,
        shuffle=True,
        random_state=project.seed,
    )

    tuning_samplers = {
        "RandomOverSampler": samplers["RandomOverSampler"],
        "RandomUnderSampler": samplers["RandomUnderSampler"],
    }
    tuned_searches: dict[str, RandomizedSearchCV] = {}
    tuning_log = []

    for sampler_label, sampler in tuning_samplers.items():
        search = RandomizedSearchCV(
            estimator=make_xgb_candidate(
                sampler=sampler,
                seed=project.seed,
                model_n_jobs=training.model_n_jobs,
            ),
            param_distributions=xgb_search_space(training.fast_mode),
            n_iter=training.n_iter,
            scoring=training.tuning_metric,
            cv=cv_strategy,
            n_jobs=training.search_n_jobs,
            random_state=project.seed,
            verbose=training.verbose,
            refit=True,
        )
        start = time.perf_counter()
        search.fit(x_train, y_train)
        search_seconds = round(time.perf_counter() - start, 2)
        tuned_searches[sampler_label] = search
        tuning_log.append(
            {
                "sampling": sampler_label,
                "best_cv_pr_auc": float(search.best_score_),
                "search_seconds": search_seconds,
                "best_params": search.best_params_,
            }
        )

    tuning_results = pd.DataFrame(tuning_log).sort_values("best_cv_pr_auc", ascending=False).reset_index(drop=True)
    tuning_results.to_csv(project.reports_dir / "tuning_results.csv", index=False)

    valid_probabilities = {
        sampler_label: search.best_estimator_.predict_proba(x_valid)[:, 1]
        for sampler_label, search in tuned_searches.items()
    }
    test_probabilities = {
        sampler_label: search.best_estimator_.predict_proba(x_test)[:, 1]
        for sampler_label, search in tuned_searches.items()
    }

    validation_scenarios = build_validation_scenarios(
        validation_probabilities=valid_probabilities,
        y_valid=y_valid,
        thresholds=evaluation.threshold_grid,
        beta_scores=evaluation.beta_scores,
        minimum_recall=evaluation.minimum_recall,
    )
    validation_scenarios.to_csv(project.reports_dir / "validation_scenarios.csv", index=False)

    final_results = evaluate_validation_scenarios_on_test(
        validation_scenarios=validation_scenarios,
        test_probabilities=test_probabilities,
        y_test=y_test,
    )
    final_results.to_csv(project.reports_dir / "test_results_for_validation_chosen_scenarios.csv", index=False)

    best_sampler = str(tuning_results.iloc[0]["sampling"])
    selected_validation = select_final_scenario_from_validation(
        validation_scenarios,
        best_sampler=best_sampler,
        selection_metric=evaluation.selection_metric,
    )
    selected_threshold = float(selected_validation["threshold"])
    selected_scenario = str(selected_validation["scenario"])

    selected_test_result = final_results[
        (final_results["sampling"] == best_sampler) & (final_results["scenario"] == selected_scenario)
    ].iloc[0]

    best_pipeline = tuned_searches[best_sampler].best_estimator_
    best_xgb_model = best_pipeline.named_steps["classifier"]

    importance_table = pd.DataFrame(
        {
            "feature": features.columns,
            "importance": best_xgb_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False)
    importance_table.to_csv(project.reports_dir / "feature_importance.csv", index=False)

    model_bundle = {
        "pipeline": best_pipeline,
        "threshold": selected_threshold,
        "selected_scenario": selected_scenario,
        "selected_sampler": best_sampler,
        "feature_names": list(features.columns),
        "target": project.target,
        "selection_rule": "Model/sampler from CV; threshold/scenario from validation; test used only for final report.",
        "validation_selection": selected_validation.to_dict(),
        "test_metrics": selected_test_result.to_dict(),
    }

    model_path = project.model_dir / "brfss_heart_disease_best_xgboost_pipeline.joblib"
    joblib.dump(model_bundle, model_path)

    if not args.no_plots:
        plot_frame = screening_results.copy()
        plot_frame["configuration"] = plot_frame["model"] + " | " + plot_frame["sampling"]
        plot_metric_bars(
            plot_frame,
            label_column="configuration",
            metric_column="PR_AUC",
            title="Initial validation PR-AUC comparison",
            output_path=figures_dir / "validation_pr_auc_comparison.png",
        )
        plot_precision_recall_curves(
            y_true=y_test,
            probability_by_sampler=test_probabilities,
            output_path=figures_dir / "test_precision_recall_curves.png",
        )
        plot_roc_curves(
            y_true=y_test,
            probability_by_sampler=test_probabilities,
            output_path=figures_dir / "test_roc_curves.png",
        )
        plot_feature_importance(
            importance_table,
            top_n=15,
            output_path=figures_dir / "top_15_feature_importances.png",
        )
        threshold_table = threshold_sweep(
            y_true=y_valid,
            y_prob=valid_probabilities[best_sampler],
            thresholds=evaluation.threshold_grid,
            sampling_label=best_sampler,
        )
        plot_threshold_tradeoffs(
            threshold_table,
            sampler_label=best_sampler,
            output_path=figures_dir / "validation_threshold_tradeoffs_best_sampler.png",
        )
        plot_confusion_matrix(
            y_true=y_test,
            y_prob=test_probabilities[best_sampler],
            threshold=selected_threshold,
            title=f"{best_sampler} | {selected_scenario} | t={selected_threshold:.2f}",
            output_path=figures_dir / "selected_test_confusion_matrix.png",
        )

    run_summary = {
        "model_path": model_path,
        "data_path": project.data_path,
        "best_sampler": best_sampler,
        "selected_threshold": selected_threshold,
        "selected_scenario": selected_scenario,
        "dummy_metrics": dummy_metrics,
        "selected_validation_metrics": selected_validation.to_dict(),
        "selected_test_metrics": selected_test_result.to_dict(),
    }

    metrics_path = project.reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(run_summary, default=_json_safe, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Saved model bundle: {model_path}")
    print(f"Selected sampler: {best_sampler}")
    print(f"Selected scenario from validation: {selected_scenario}")
    print(f"Selected threshold from validation: {selected_threshold:.3f}")
    print("Final test metrics for the selected scenario:")
    print(percent_display(pd.DataFrame([selected_test_result])).to_string(index=False))

    return run_summary


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
