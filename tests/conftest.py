import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

sys.path.insert(0, str(ROOT / "scripts"))
from generate_churn_data import generate  # noqa: E402


@pytest.fixture
def sample_raw_df() -> pd.DataFrame:
    return generate(n=400, seed=1)


@pytest.fixture
def sample_customer_dict() -> dict:
    return {
        "tenure_months": 4,
        "plan_type": "Pro",
        "contract_type": "Month-to-Month",
        "payment_method": "Invoice",
        "acquisition_channel": "Paid Ads",
        "monthly_charges": 79.0,
        "seats_purchased": 3,
        "monthly_active_users_pct": 0.22,
        "feature_adoption_score": 18.5,
        "support_tickets_last_90d": 5,
        "nps_score": -20,
        "days_since_last_login": 22,
        "had_price_increase_last_year": 1,
    }
