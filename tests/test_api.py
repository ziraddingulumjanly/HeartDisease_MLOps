from __future__ import annotations

from fastapi.testclient import TestClient

from brfss_heart_disease.api import create_app


def test_health_endpoint_works_without_model() -> None:
    client = TestClient(create_app())
    response = client.get("/health")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert "model_loaded" in payload


def test_predict_returns_503_without_model() -> None:
    client = TestClient(create_app())
    response = client.post("/predict", json={"features": {"HighBP": 1}})

    assert response.status_code == 503
