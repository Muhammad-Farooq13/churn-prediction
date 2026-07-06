import pytest
from fastapi.testclient import TestClient

from src.churn.api import app
from src.churn.config import BEST_MODEL_PATH

pytestmark = pytest.mark.skipif(
    not BEST_MODEL_PATH.exists(),
    reason="Trained model artifact not found -- run `python -m src.churn.train` first",
)

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_predict_endpoint_valid_payload(sample_customer_dict):
    response = client.post("/predict", json=sample_customer_dict)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["risk_tier"] in {"low", "medium", "high"}


def test_predict_endpoint_rejects_invalid_plan_type(sample_customer_dict):
    bad_payload = dict(sample_customer_dict, plan_type="Ultra-Premium")
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422  # pydantic validation error


def test_predict_endpoint_rejects_out_of_range_values(sample_customer_dict):
    bad_payload = dict(sample_customer_dict, monthly_active_users_pct=5.0)  # must be 0-1
    response = client.post("/predict", json=bad_payload)
    assert response.status_code == 422
