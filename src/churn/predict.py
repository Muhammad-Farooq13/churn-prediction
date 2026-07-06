"""Inference module: loads the trained pipeline and scores new customers."""
from __future__ import annotations

import joblib
import pandas as pd

from .config import BEST_MODEL_PATH
from .features import engineer_features, get_feature_columns

_pipeline = None


def _get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = joblib.load(BEST_MODEL_PATH)
    return _pipeline


def predict_churn_probability(customer: dict) -> float:
    """Score a single customer (as a dict of raw feature values) for churn risk."""
    df = pd.DataFrame([customer])
    engineered = engineer_features(df)
    X = engineered[get_feature_columns()]
    pipeline = _get_pipeline()
    proba = pipeline.predict_proba(X)[0, 1]
    return float(proba)


def predict_batch(df: pd.DataFrame) -> pd.Series:
    """Score a DataFrame of customers at once (more efficient than looping)."""
    engineered = engineer_features(df)
    X = engineered[get_feature_columns()]
    pipeline = _get_pipeline()
    return pd.Series(pipeline.predict_proba(X)[:, 1], index=df.index)
