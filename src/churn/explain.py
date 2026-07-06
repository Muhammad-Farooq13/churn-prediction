"""Generate SHAP explainability artifacts for the trained churn model.

Run: python -m src.churn.explain
"""
from __future__ import annotations

import joblib
import matplotlib

matplotlib.use("Agg")  # headless rendering, no display needed
import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.model_selection import train_test_split

from .config import BEST_MODEL_PATH, RANDOM_STATE, RAW_DATA_PATH, SHAP_SUMMARY_PATH, TEST_SIZE
from .features import load_raw, prepare


def _get_feature_names(preprocessor) -> list[str]:
    return list(preprocessor.get_feature_names_out())


def generate_shap_summary(sample_size: int = 500) -> dict:
    pipeline = joblib.load(BEST_MODEL_PATH)
    preprocessor = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]

    df = load_raw(RAW_DATA_PATH)
    X, y = prepare(df)
    _, X_test, _, _ = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    X_sample = X_test.sample(n=min(sample_size, len(X_test)), random_state=RANDOM_STATE)

    X_transformed = preprocessor.transform(X_sample)
    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()
    feature_names = _get_feature_names(preprocessor)

    model_type = type(model).__name__
    if model_type in ("RandomForestClassifier", "XGBClassifier"):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_transformed)
        if isinstance(shap_values, list):  # older SHAP API for binary classifiers
            shap_values = shap_values[1]
    else:
        # LinearExplainer is fast and exact for logistic regression
        explainer = shap.LinearExplainer(model, X_transformed)
        shap_values = explainer.shap_values(X_transformed)

    plt.figure()
    shap.summary_plot(shap_values, X_transformed, feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig(SHAP_SUMMARY_PATH, dpi=150, bbox_inches="tight")
    plt.close()

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_features = sorted(
        zip(feature_names, mean_abs_shap.tolist()), key=lambda t: t[1], reverse=True
    )[:10]

    print(f"SHAP summary plot saved -> {SHAP_SUMMARY_PATH}")
    print("\nTop 10 features by mean |SHAP value|:")
    for name, val in top_features:
        print(f"  {name}: {val:.4f}")

    return {"top_features": top_features}


if __name__ == "__main__":
    generate_shap_summary()
