#!/usr/bin/env python3
"""Generate exploratory data analysis charts from the raw churn dataset.

Run: python scripts/run_eda.py
Outputs PNGs to assets/ for use in the README / portfolio writeups.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.churn.config import RAW_DATA_PATH  # noqa: E402

ASSETS_DIR = ROOT / "assets"


def main() -> None:
    df = pd.read_csv(RAW_DATA_PATH)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    churn_by_contract = df.groupby("contract_type")["churned"].mean().sort_values(ascending=False)
    churn_by_contract.plot(kind="bar", ax=axes[0], color="#c0392b")
    axes[0].set_title("Churn Rate by Contract Type")
    axes[0].set_ylabel("Churn rate")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)

    df.boxplot(column="tenure_months", by="churned", ax=axes[1])
    axes[1].set_title("Tenure Distribution: Churned vs Retained")
    axes[1].set_xlabel("Churned (0=No, 1=Yes)")
    axes[1].set_ylabel("Tenure (months)")
    plt.suptitle("")

    plt.tight_layout()
    plt.savefig(ASSETS_DIR / "eda_overview.png", dpi=150)
    plt.close()

    print(f"Churn rate by contract type:\n{churn_by_contract.round(3)}\n")
    print(f"Overall churn rate: {df['churned'].mean():.2%}")
    print(f"Saved chart -> {ASSETS_DIR / 'eda_overview.png'}")


if __name__ == "__main__":
    main()
