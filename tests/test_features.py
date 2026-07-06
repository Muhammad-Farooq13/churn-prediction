import numpy as np
import pytest

from src.churn.config import RAW_DATA_PATH
from src.churn.features import engineer_features, get_feature_columns, load_raw, prepare


def test_load_raw_reads_generated_data():
    df = load_raw(RAW_DATA_PATH)
    assert len(df) > 0
    assert "churned" in df.columns


def test_load_raw_raises_on_missing_columns(tmp_path):
    bad_path = tmp_path / "bad.csv"
    bad_path.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        load_raw(bad_path)


def test_engineer_features_adds_derived_columns(sample_raw_df):
    out = engineer_features(sample_raw_df)
    assert "charge_per_seat" in out.columns
    assert "engagement_score" in out.columns
    assert "is_new_customer" in out.columns
    # original columns untouched (no mutation of the caller's df)
    assert "charge_per_seat" not in sample_raw_df.columns


def test_charge_per_seat_never_divides_by_zero(sample_raw_df):
    df = sample_raw_df.copy()
    df.loc[0, "seats_purchased"] = 0
    out = engineer_features(df)
    assert np.isfinite(out.loc[0, "charge_per_seat"])


def test_is_new_customer_flag_correct(sample_raw_df):
    out = engineer_features(sample_raw_df)
    short_tenure = out[out["tenure_months"] <= 3]
    long_tenure = out[out["tenure_months"] > 3]
    assert (short_tenure["is_new_customer"] == 1).all()
    assert (long_tenure["is_new_customer"] == 0).all()


def test_prepare_returns_expected_feature_columns(sample_raw_df):
    X, y = prepare(sample_raw_df)
    assert list(X.columns) == get_feature_columns()
    assert len(X) == len(y)
    assert set(y.unique()).issubset({0, 1})
