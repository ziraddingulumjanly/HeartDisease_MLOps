from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

DEFAULT_MODEL_PATH = Path("models/brfss_heart_disease_best_xgboost_pipeline.joblib")


class PredictionRequest(BaseModel):
    """Input payload for one respondent.

    The API expects all feature names used during training. Values should be numeric
    BRFSS indicator/category codes, for example 0/1 indicators and ordinal health codes.
    """

    features: dict[str, float | int] = Field(..., description="Feature-name to numeric value mapping.")


class PredictionResponse(BaseModel):
    risk_score: float
    threshold: float
    predicted_label: int
    selected_scenario: str
    selected_sampler: str


def _resolve_model_path() -> Path:
    return Path(os.getenv("MODEL_PATH", DEFAULT_MODEL_PATH))


def load_model_bundle(model_path: Path) -> dict[str, Any] | None:
    if not model_path.exists():
        return None
    loaded = joblib.load(model_path)
    if not isinstance(loaded, dict) or "pipeline" not in loaded:
        raise ValueError("Model artifact must be a joblib dictionary containing a 'pipeline' key.")
    return loaded


def create_app() -> FastAPI:
    app = FastAPI(
        title="BRFSS Heart Disease Risk API",
        version="0.1.0",
        description="FastAPI service for the BRFSS heart disease screening model.",
    )

    model_path = _resolve_model_path()
    bundle = load_model_bundle(model_path)
    app.state.model_path = str(model_path)
    app.state.model_bundle = bundle

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": app.state.model_bundle is not None,
            "model_path": app.state.model_path,
        }

    @app.get("/metadata")
    def metadata() -> dict[str, Any]:
        if app.state.model_bundle is None:
            return {
                "model_loaded": False,
                "message": "Train the model first or set MODEL_PATH to a valid joblib bundle.",
            }

        bundle = app.state.model_bundle
        return {
            "model_loaded": True,
            "feature_names": bundle.get("feature_names", []),
            "target": bundle.get("target"),
            "threshold": bundle.get("threshold"),
            "selected_scenario": bundle.get("selected_scenario"),
            "selected_sampler": bundle.get("selected_sampler"),
            "selection_rule": bundle.get("selection_rule"),
        }

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: PredictionRequest) -> PredictionResponse:
        if app.state.model_bundle is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model artifact is not loaded. Train the model first or set MODEL_PATH.",
            )

        bundle = app.state.model_bundle
        feature_names = list(bundle["feature_names"])
        missing = sorted(set(feature_names) - set(payload.features))
        extra = sorted(set(payload.features) - set(feature_names))

        if missing or extra:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail={"missing_features": missing, "extra_features": extra},
            )

        model_input = pd.DataFrame([{name: payload.features[name] for name in feature_names}])
        risk_score = float(bundle["pipeline"].predict_proba(model_input)[:, 1][0])
        threshold = float(bundle.get("threshold", 0.50))
        predicted_label = int(risk_score >= threshold)

        return PredictionResponse(
            risk_score=risk_score,
            threshold=threshold,
            predicted_label=predicted_label,
            selected_scenario=str(bundle.get("selected_scenario", "unknown")),
            selected_sampler=str(bundle.get("selected_sampler", "unknown")),
        )

    return app


app = create_app()
