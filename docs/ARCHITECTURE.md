# Architecture & Design Decisions

## Why compare 3 models instead of just picking XGBoost

A common shortcut in portfolio projects is "jump straight to XGBoost because
it usually wins." This project tests that assumption instead of asserting
it — and in this dataset, Logistic Regression actually won on held-out
ROC-AUC. That's a legitimate, reportable finding: with a moderate sample
size (8,000 rows) and well-engineered features, a regularized linear model
can match tree ensembles while being cheaper to train, faster to serve, and
far easier to explain to a non-technical stakeholder than a 400-tree forest.
The lesson generalizes — always compare, don't assume.

## Why ROC-AUC as the primary selection metric (not accuracy or F1)

The target is imbalanced (14.1% churn). A model that predicts "not churned"
for every customer would already score ~86% accuracy while being useless.
ROC-AUC measures ranking quality — how well the model separates churners
from non-churners across all thresholds — which is what a CS team actually
needs (a prioritized outreach list), not a single hard yes/no cutoff.

## Why the risk_tier thresholds (0.25 / 0.5) are placeholders

`api.py:_risk_tier()` uses round-number cutoffs for demonstration. In a real
deployment, these would be tuned against the actual cost of a false
positive (an unnecessary retention discount) versus a false negative (a
churned customer worth $X in lifetime value) — that's a business decision,
not a modeling one, and it's called out explicitly in Future Work rather
than silently hard-coded as if it were validated.

## Why SHAP instead of built-in feature_importances_

`RandomForestClassifier.feature_importances_` and XGBoost's built-in
importance scores are biased toward high-cardinality features and don't
show *direction* (does a high value push toward or away from churn?). SHAP
values are per-prediction, signed, and consistent across model types
(`TreeExplainer` for tree models, `LinearExplainer` for the winning logistic
regression), which is why `explain.py` uses SHAP uniformly rather than each
model's own importance metric.

## Why the model is baked into the Docker image rather than loaded at runtime

For a portfolio/demo deployment, baking `churn_model.joblib` into the image
keeps the container fully self-contained and reproducible — `docker run`
just works, no external dependency. In a real production setup, the image
would instead pull the current model version from a model registry (MLflow
Model Registry, S3, or similar) at container startup, so a new model can be
deployed without rebuilding the image. That tradeoff is noted directly in
the Dockerfile comments.

## Known limitations (intentionally out of scope for this repo)

- No drift monitoring — a real deployment needs to detect when the live
  customer population starts looking different from the training
  distribution (see Future Work in the main README)
- No probability calibration — the Brier score (0.184) indicates room to
  improve probability calibration via `CalibratedClassifierCV`, not just
  ranking quality
- Single point-in-time snapshot per customer — no sequence/time-series
  modeling of behavior trends over time (e.g., "declining engagement over
  the last 3 months" vs. a static snapshot)
