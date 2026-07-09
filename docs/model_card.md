# Model Card: BRFSS Heart Disease Risk Classifier

## Intended use

This model estimates whether a BRFSS respondent reports heart disease or heart attack based on survey-style health indicators. It is designed as a portfolio machine-learning project and as a screening-risk demonstration.

It is **not** a diagnostic medical system.

## Target

`HeartDiseaseorAttack`

## Main modelling approach

- Stratified train/validation/test split
- Imbalance handling with random over-sampling and random under-sampling
- XGBoost classifier tuned with cross-validation
- PR-AUC used as the main tuning metric
- Validation-based threshold selection
- Untouched test-set reporting

## Why PR-AUC and recall matter

The positive class is rare. A model can achieve high accuracy by predicting the majority class too often. PR-AUC, recall, and F-scores are more informative for rare positive outcomes.

## Leakage control

Sampling is inside the pipeline and therefore happens only inside each training fold during cross-validation. The final threshold is selected from validation results, not test results.

## Limitations

- The target is self-reported and may contain reporting bias.
- BRFSS is observational survey data, so this model does not imply causality.
- The model should be recalibrated and validated before any real-world deployment.
- The project does not replace clinical judgement or medical screening protocols.
