"""Configuration constants for the churn prediction pipeline."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "saas_churn.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "churn_features.parquet"
MODEL_DIR = PROJECT_ROOT / "models"
BEST_MODEL_PATH = MODEL_DIR / "churn_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
SHAP_SUMMARY_PATH = MODEL_DIR / "shap_summary.png"

TARGET_COL = "churned"
ID_COL = "customer_id"

NUMERIC_FEATURES = [
    "tenure_months", "monthly_charges", "seats_purchased",
    "monthly_active_users_pct", "feature_adoption_score",
    "support_tickets_last_90d", "nps_score", "days_since_last_login",
    "had_price_increase_last_year",
]
CATEGORICAL_FEATURES = ["plan_type", "contract_type", "payment_method", "acquisition_channel"]

RANDOM_STATE = 42
TEST_SIZE = 0.2
