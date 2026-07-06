"""Train, tune, and compare churn prediction models.

Builds three candidate models behind an identical preprocessing pipeline
(median imputation + scaling for numeric, one-hot encoding for categorical),
tunes each with cross-validated randomized search, compares them on held-out
test data, and persists the best one.

Run: python -m src.churn.train
"""
from __future__ import annotations

import json
import time

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from .config import (
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    METRICS_PATH,
    MODEL_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    RAW_DATA_PATH,
    TEST_SIZE,
)
from .features import get_feature_columns, load_raw, prepare


def build_preprocessor() -> ColumnTransformer:
    all_numeric = NUMERIC_FEATURES + ["charge_per_seat", "engagement_score", "is_new_customer"]
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, all_numeric),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])


def _candidate_models() -> dict:
    return {
        "logistic_regression": (
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
            {
                "model__C": [0.01, 0.1, 0.5, 1.0, 3.0, 10.0],
            },
        ),
        "random_forest": (
            RandomForestClassifier(class_weight="balanced", random_state=RANDOM_STATE),
            {
                "model__n_estimators": [200, 400, 600],
                "model__max_depth": [4, 6, 8, 12, None],
                "model__min_samples_leaf": [1, 2, 4, 8],
            },
        ),
        "xgboost": (
            XGBClassifier(eval_metric="logloss", random_state=RANDOM_STATE),
            {
                "model__n_estimators": [150, 300, 500],
                "model__max_depth": [3, 4, 5, 6],
                "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
                "model__subsample": [0.7, 0.85, 1.0],
                "model__scale_pos_weight": [1, 3, 6],  # handles class imbalance
            },
        ),
    }


def train_and_compare(
    n_iter: int = 15,
    model_names: list[str] | None = None,
    data_path=None,
    save_artifacts: bool = True,
) -> dict:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    df = load_raw(data_path or RAW_DATA_PATH)
    X, y = prepare(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    preprocessor = build_preprocessor()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    all_candidates = _candidate_models()
    selected = {k: v for k, v in all_candidates.items() if model_names is None or k in model_names}

    results = {}
    fitted_pipelines = {}

    for name, (estimator, param_grid) in selected.items():
        pipe = Pipeline([("preprocess", preprocessor), ("model", estimator)])
        search = RandomizedSearchCV(
            pipe, param_distributions=param_grid, n_iter=min(n_iter, _grid_size(param_grid)),
            cv=cv, scoring="roc_auc", random_state=RANDOM_STATE, n_jobs=-1, refit=True,
        )
        start = time.time()
        search.fit(X_train, y_train)
        elapsed = time.time() - start

        best_pipe = search.best_estimator_
        y_pred = best_pipe.predict(X_test)
        y_proba = best_pipe.predict_proba(X_test)[:, 1]

        results[name] = {
            "best_params": search.best_params_,
            "cv_best_roc_auc": round(float(search.best_score_), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_brier": round(float(brier_score_loss(y_test, y_proba)), 4),
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
            "classification_report": classification_report(y_test, y_pred, output_dict=True),
            "tuning_seconds": round(elapsed, 1),
        }
        fitted_pipelines[name] = best_pipe
        print(f"[{name}] test ROC-AUC={results[name]['test_roc_auc']} "
              f"F1={results[name]['test_f1']} ({elapsed:.1f}s tuning)")

    best_model_name = max(results, key=lambda k: results[k]["test_roc_auc"])
    best_pipeline = fitted_pipelines[best_model_name]

    summary = {
        "best_model": best_model_name,
        "feature_columns": get_feature_columns(),
        "n_train": len(X_train),
        "n_test": len(X_test),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "models": results,
    }

    if save_artifacts:
        joblib.dump(best_pipeline, BEST_MODEL_PATH)
        with open(METRICS_PATH, "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"\nBest model: {best_model_name} "
              f"(test ROC-AUC={results[best_model_name]['test_roc_auc']})")
        print(f"Saved model -> {BEST_MODEL_PATH}")
        print(f"Saved metrics -> {METRICS_PATH}")

    summary["_fitted_pipeline"] = best_pipeline
    return summary


def _grid_size(param_grid: dict) -> int:
    size = 1
    for values in param_grid.values():
        size *= len(values)
    return size


if __name__ == "__main__":
    train_and_compare()
