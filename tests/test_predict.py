import pytest

from src.churn.config import BEST_MODEL_PATH
from src.churn.predict import predict_churn_probability

pytestmark = pytest.mark.skipif(
    not BEST_MODEL_PATH.exists(),
    reason="Trained model artifact not found -- run `python -m src.churn.train` first",
)


def test_predict_returns_probability_in_valid_range(sample_customer_dict):
    proba = predict_churn_probability(sample_customer_dict)
    assert 0.0 <= proba <= 1.0


def test_predict_high_risk_customer_scores_higher_than_low_risk(sample_customer_dict):
    high_risk = predict_churn_probability(sample_customer_dict)

    low_risk = dict(
        sample_customer_dict,
        tenure_months=48,
        contract_type="Two-Year",
        support_tickets_last_90d=0,
        nps_score=70,
        feature_adoption_score=85,
        monthly_active_users_pct=0.9,
        days_since_last_login=1,
        had_price_increase_last_year=0,
    )
    low_risk_proba = predict_churn_probability(low_risk)

    assert high_risk > low_risk_proba
