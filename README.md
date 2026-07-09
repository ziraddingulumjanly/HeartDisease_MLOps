# BRFSS Heart Disease Risk Classification

Production-style machine-learning project built from the BRFSS 2015 heart disease notebook. The project compares imbalanced-classification strategies and serves the selected XGBoost pipeline through FastAPI.

The modelling objective is **screening-style risk prediction**, not diagnosis. Because the positive class is rare, the project prioritizes metrics such as PR-AUC, recall, and F-scores instead of plain accuracy.

[See Notebook Version](https://github.com/ziraddingulumjanly/ML-projects/blob/main/Classification/project_BRFSS_Heart_Disease.ipynb)

![Cover Image](cover.png)

## Local setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```
Use `make train-fast` for a quick pipeline smoke test and `make train` to run the full training, evaluation, reporting, and figure-generation workflow. OR go step by step as below ...

## Train

Quick run:

```bash
python -m brfss_heart_disease.train --fast
```

Full run:

```bash
python -m brfss_heart_disease.train
```

## Serve with FastAPI

After training:

```bash
uvicorn brfss_heart_disease.api:app --host 0.0.0.0 --port 8000
```

Health check:

```bash
curl http://localhost:8000/health
```

Predict:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d @examples/sample_request.json
```

## Docker

Build:

```bash
docker build -t brfss-heart-api .
```

Run after a model artifact exists locally:

```bash
docker run --rm -p 8000:8000 \
  -v "$(pwd)/models:/app/models" \
  brfss-heart-api
```

## Tests

```bash
pytest
```

## Code style

```bash
ruff check src tests
```

## Important modelling notes

- Accuracy alone is misleading for this imbalanced target.
- Sampling is done inside `imblearn.Pipeline`, so cross-validation does not leak resampled observations across folds.
- Hyperparameters are selected with cross-validation on the training split.
- Thresholds are selected using validation predictions only.
- Test metrics are reserved for the final report.
- The API returns a screening risk score. It should not be interpreted as a medical diagnosis.

Ziraddin Gulumjanli 2026 July.