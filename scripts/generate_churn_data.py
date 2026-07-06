#!/usr/bin/env python3
"""Generate a realistic synthetic SaaS subscription churn dataset.

No single public dataset matches "a specific mid-size SaaS company's churn
data" (real churn data is proprietary for obvious reasons), so this
generates synthetic data with a designed underlying churn-probability
function -- built from patterns consistently reported in subscription-
business churn research (month-to-month contracts churn far more than
annual, low product engagement predicts churn, support-ticket volume
correlates with dissatisfaction, price sensitivity increases with tenure
for month-to-month customers). Noise is added so the problem is realistically
hard (~80-85% accuracy ceiling), not trivially separable.

Usage:
    python scripts/generate_churn_data.py --rows 8000 --seed 42
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

PLAN_TYPES = ["Basic", "Pro", "Enterprise"]
CONTRACT_TYPES = ["Month-to-Month", "One-Year", "Two-Year"]
PAYMENT_METHODS = ["Credit Card", "Bank Transfer", "PayPal", "Invoice"]
ACQUISITION_CHANNELS = ["Organic", "Paid Ads", "Referral", "Partner", "Outbound Sales"]


def generate(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    tenure_months = rng.gamma(shape=2.2, scale=10, size=n).clip(1, 72).round().astype(int)
    plan_type = rng.choice(PLAN_TYPES, size=n, p=[0.45, 0.40, 0.15])
    contract_type = rng.choice(CONTRACT_TYPES, size=n, p=[0.55, 0.30, 0.15])
    payment_method = rng.choice(PAYMENT_METHODS, size=n, p=[0.45, 0.25, 0.20, 0.10])
    acquisition_channel = rng.choice(ACQUISITION_CHANNELS, size=n, p=[0.30, 0.25, 0.20, 0.15, 0.10])

    base_price = {"Basic": 29, "Pro": 79, "Enterprise": 199}
    monthly_charges = np.array([base_price[p] for p in plan_type]) * rng.normal(1.0, 0.08, size=n)
    monthly_charges = monthly_charges.clip(15, 500).round(2)

    # Product engagement: heavier users of Enterprise/Pro tend to use more features,
    # longer-tenured customers show regression-to-mean engagement.
    seats_purchased = np.where(
        plan_type == "Enterprise", rng.integers(5, 50, size=n),
        np.where(plan_type == "Pro", rng.integers(2, 15, size=n), rng.integers(1, 5, size=n)),
    )
    monthly_active_users_pct = rng.beta(2.5, 2.0, size=n).clip(0.05, 1.0)
    feature_adoption_score = rng.beta(2.0, 2.5, size=n) * 100  # 0-100 scale
    support_tickets_last_90d = rng.poisson(lam=np.where(feature_adoption_score < 30, 3.2, 0.8), size=n)
    nps_score = (rng.normal(40, 30, size=n) - support_tickets_last_90d * 4).clip(-100, 100).round().astype(int)
    days_since_last_login = rng.exponential(scale=np.where(monthly_active_users_pct > 0.4, 3, 15), size=n).clip(0, 180).round().astype(int)
    had_price_increase_last_year = rng.choice([0, 1], size=n, p=[0.75, 0.25])

    # --- Designed churn-probability function (logit scale) ---
    logit = (
        -1.8
        + 1.6 * (contract_type == "Month-to-Month")
        - 0.9 * (contract_type == "Two-Year")
        - 0.020 * tenure_months
        + 0.018 * days_since_last_login
        - 0.014 * nps_score
        + 0.22 * support_tickets_last_90d
        - 0.016 * feature_adoption_score
        + 0.55 * had_price_increase_last_year * (contract_type == "Month-to-Month")
        - 0.006 * monthly_active_users_pct * 100
        + 0.15 * (payment_method == "Invoice")  # slower payment friction correlates with disengagement
        + rng.normal(0, 0.65, size=n)  # irreducible noise -> realistic, non-trivial problem
    )
    churn_prob = 1 / (1 + np.exp(-logit))
    churned = (rng.uniform(size=n) < churn_prob).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"CUST-{i:06d}" for i in range(1, n + 1)],
        "tenure_months": tenure_months,
        "plan_type": plan_type,
        "contract_type": contract_type,
        "payment_method": payment_method,
        "acquisition_channel": acquisition_channel,
        "monthly_charges": monthly_charges,
        "seats_purchased": seats_purchased,
        "monthly_active_users_pct": monthly_active_users_pct.round(3),
        "feature_adoption_score": feature_adoption_score.round(1),
        "support_tickets_last_90d": support_tickets_last_90d,
        "nps_score": nps_score,
        "days_since_last_login": days_since_last_login,
        "had_price_increase_last_year": had_price_increase_last_year,
        "churned": churned,
    })

    # Inject a small amount of realistic missingness (NPS surveys are often skipped)
    missing_mask = rng.uniform(size=n) < 0.08
    df.loc[missing_mask, "nps_score"] = np.nan

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic SaaS churn dataset")
    parser.add_argument("--rows", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = generate(args.rows, args.seed)
    out_path = OUT_DIR / "saas_churn.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows -> {out_path}")
    print(f"Churn rate: {df['churned'].mean():.2%}")


if __name__ == "__main__":
    main()
