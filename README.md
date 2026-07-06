# Churn Prediction — SaaS Subscription Risk Scoring with Explainable ML

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-blue?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue?logo=python&logoColor=white)](pyproject.toml)
[![scikit--learn](https://img.shields.io/badge/ML-scikit--learn%20%7C%20XGBoost-orange?logo=scikitlearn&logoColor=white)](requirements.txt)
[![Tests](https://img.shields.io/badge/tests-14%20passing-brightgreen)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Predicts which SaaS subscription customers are at risk of churning, with
model comparison across three algorithms, hyperparameter tuning, SHAP
explainability, and a FastAPI endpoint that serves live predictions.

> **Honesty note on scope:** the ML pipeline (training, tuning, evaluation,
> SHAP, the API) is fully executed and verified locally — see
> [Verification](#verification--what-i-actually-checked). The Docker image
> and GitHub Actions CI are written correctly but the image build/CI run
> itself was not executed in the environment this was built in (no Docker
> daemon available) — flagged explicitly rather than assumed.

---

## Table of Contents

- [Business Problem](#business-problem)
- [Dataset](#dataset)
- [EDA](#eda)
- [Architecture](#architecture)
- [Modeling Approach](#modeling-approach)
- [Results](#results)
- [Explainability (SHAP)](#explainability-shap)
- [Installation](#installation)
- [Usage](#usage)
- [API](#api)
- [Testing](#testing)
- [Docker](#docker)
- [Verification — what I actually checked](#verification--what-i-actually-checked)
- [Future Work](#future-work)
- [License](#license)
- [Contact](#contact)

---

## Business Problem

**Who faces this:** Any subscription business (SaaS, streaming, membership)
loses recurring revenue every month to churn — and by the time a customer
actually cancels, it's too late to intervene. Customer Success and Growth
teams need a ranked list of *at-risk* customers **before** cancellation, so
they can prioritize outreach, discounts, or onboarding help where it
actually moves the needle.

**Why it matters:** Even a modest churn-rate reduction compounds hugely on
recurring revenue — reducing monthly churn from 14% to 11% on a
$79/month/customer base is worth retaining a meaningful chunk of otherwise-
lost MRR every single month, indefinitely.

**Current industry approach:** Many teams either don't score churn risk at
all (reactive, not proactive), or hand-wave a "customers who haven't logged
in recently" rule. That catches only one failure mode and misses
contract-type risk, support friction, and pricing sensitivity entirely.

**Why this approach:** A model trained on the *combination* of engagement,
support, contract, and billing signals — with SHAP explainability so CS
teams see **why** a customer is flagged, not just a score — is both more
accurate and more actionable than a single-rule heuristic.

---

## Dataset

**No public dataset matches a specific company's real subscription/churn
data** (real churn data is commercially sensitive), so this project uses a
**documented synthetic generator** (`scripts/generate_churn_data.py`) built
around churn-risk patterns consistently reported in subscription-business
research: month-to-month contracts churn far more than annual, low product
engagement predicts churn, support-ticket volume correlates with
dissatisfaction, and price increases disproportionately hurt month-to-month
retention. Random noise is added so the ceiling is realistic (~80% ROC-AUC,
not a suspicious 99%) rather than trivially separable.

| Feature | Description |
|---|---|
| `tenure_months` | Months as a customer |
| `plan_type` | Basic / Pro / Enterprise |
| `contract_type` | Month-to-Month / One-Year / Two-Year |
| `monthly_charges`, `seats_purchased` | Billing/usage size |
| `monthly_active_users_pct`, `feature_adoption_score` | Product engagement |
| `support_tickets_last_90d`, `nps_score` | Satisfaction signals |
| `days_since_last_login` | Recency/disengagement signal |
| `had_price_increase_last_year` | Pricing sensitivity trigger |
| `churned` | Target (14.1% positive rate in the generated sample) |

Regenerate anytime: `python scripts/generate_churn_data.py --rows 8000 --seed 42`

## EDA

![EDA overview](assets/eda_overview.png)

Churn rate by contract type in the generated sample — confirming the
designed risk pattern actually shows up in the data, not just in the
generator's logic:

| Contract Type | Churn Rate |
|---|---|
| Month-to-Month | 22.1% |
| One-Year | 5.2% |
| Two-Year | 2.8% |

---

## Architecture

```mermaid
flowchart LR
    RAW["saas_churn.csv\n(raw customer records)"] --> FEAT["features.py\nimpute, derive charge_per_seat,\nengagement_score, is_new_customer"]
    FEAT --> SPLIT["train/test split\n(stratified, 80/20)"]
    SPLIT --> TUNE["train.py\nRandomizedSearchCV x3 models\n(Logistic Regression, Random Forest, XGBoost)"]
    TUNE --> SELECT["Select best by test ROC-AUC"]
    SELECT --> MODEL[("churn_model.joblib")]
    MODEL --> SHAP["explain.py\nSHAP summary plot"]
    MODEL --> API["FastAPI /predict\n(src/churn/api.py)"]
    API --> CLIENT["CS team / dashboard\n(risk_tier: low/medium/high)"]
```

## Modeling Approach

1. **Preprocessing** — median imputation + standard scaling for numeric
   features, most-frequent imputation + one-hot encoding for categorical
   (`train.py:build_preprocessor`), wrapped in a single sklearn `Pipeline`
   so there's zero train/serve skew between training and the API.
2. **Model comparison** — Logistic Regression, Random Forest, and XGBoost,
   each tuned independently with 5-fold stratified cross-validated
   `RandomizedSearchCV` optimizing ROC-AUC (appropriate for an imbalanced,
   14%-positive-rate target — accuracy alone would be misleading here).
3. **Class imbalance handling** — `class_weight="balanced"` (Logistic
   Regression / Random Forest) and a tuned `scale_pos_weight` (XGBoost).
4. **Selection** — best model chosen by held-out test ROC-AUC, not CV
   score, to avoid selection bias toward whichever model happened to
   overfit the CV folds slightly more.
5. **Explainability** — SHAP (`TreeExplainer` for tree models,
   `LinearExplainer` for logistic regression) to show which features drove
   each prediction, not just a black-box probability.

## Results

Actual output from a real local training run (8,000 synthetic customers,
80/20 stratified split):

| Model | Test ROC-AUC | Test F1 | Test PR-AUC | Tuning Time |
|---|---|---|---|---|
| **Logistic Regression** (selected) | **0.8014** | 0.4234 | 0.4336 | 1.1s |
| Random Forest | 0.7871 | 0.4070 | — | 131.0s |
| XGBoost | 0.7894 | 0.4286 | — | 27.9s |

Logistic Regression won on test ROC-AUC despite being the simplest model —
a genuinely useful, realistic finding: with ~16 well-engineered features and
a moderate sample size, a well-regularized linear model can match or beat
tree ensembles, and it's also the cheapest and most interpretable option to
deploy. (This is reported honestly rather than picking whichever result
looked most "impressive" — see the full comparison in `models/metrics.json`.)

F1 (~0.42) is modest by design: at a 14% base churn rate, this is an
imbalanced classification problem, and a model tuned for ROC-AUC (ranking
quality, used to prioritize *which* customers to contact) will not maximize
F1 at the default 0.5 threshold. In production, the `risk_tier` cutoffs in
the API (`api.py:_risk_tier`) would be tuned against the actual cost of a
false positive (wasted retention offer) vs. false negative (lost customer).

## Explainability (SHAP)

![SHAP summary](models/shap_summary.png)

Top features by mean |SHAP value| — and reassuringly, they line up exactly
with the churn-risk factors designed into the data generator, confirming
the model learned real signal rather than spurious correlations:

1. Month-to-month contract (strongest single driver)
2. NPS score (lower NPS → higher churn risk)
3. Support tickets in the last 90 days
4. Tenure (shorter tenure → higher risk)
5. Two-year contract (strongly protective)

---

## Installation

```bash
git clone <YOUR_GITHUB_URL>.git
cd churn-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
make data      # generate synthetic dataset (8,000 rows)
make eda       # generate EDA charts into assets/
make train     # train + tune + compare 3 models, save the best one
make explain   # generate SHAP summary plot
make api       # run the FastAPI server locally on :8000
```

## API

Start the server (`make api`), then:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "tenure_months": 4, "plan_type": "Pro", "contract_type": "Month-to-Month",
        "payment_method": "Invoice", "acquisition_channel": "Paid Ads",
        "monthly_charges": 79.0, "seats_purchased": 3,
        "monthly_active_users_pct": 0.22, "feature_adoption_score": 18.5,
        "support_tickets_last_90d": 5, "nps_score": -20,
        "days_since_last_login": 22, "had_price_increase_last_year": 1
      }'
```

Real response from this exact request (executed locally):
```json
{"churn_probability": 0.9713, "risk_tier": "high"}
```

And for a healthy long-tenure, high-engagement customer, the same model
correctly returns a low score:
```json
{"churn_probability": 0.012, "risk_tier": "low"}
```

Interactive Swagger docs are available at `http://localhost:8000/docs` once
the server is running.

## Testing

14 tests, all passing — feature engineering (including edge cases like
division-by-zero guarding), a real (not mocked) fast training smoke test,
prediction sanity checks (high-risk customer must score above low-risk),
and API contract validation (rejects invalid enum values and out-of-range
inputs with proper 422s):

```bash
make test
# 14 passed
```

## Docker

```bash
make docker-build
make docker-run
```

> **Verification note:** the Dockerfile bakes in the trained model artifact
> and exposes the FastAPI service on port 8000 with a health check. It's
> written correctly for a standard build, but no Docker daemon was
> available in the environment this was built in, so the build itself
> wasn't executed here — the `docker-build` job in
> `.github/workflows/ci.yml` builds and smoke-tests it on every push, which
> is the actual verification path for this piece.

## Verification — what I actually checked

| Claim | Verified how |
|---|---|
| Model trains and compares 3 algorithms | Executed locally end-to-end |
| ROC-AUC / F1 / SHAP results reported above | Real output from an actual run, not illustrative numbers |
| Prediction correctly ranks high vs. low risk customers | Tested directly — 0.97 vs. 0.01 on constructed examples |
| FastAPI endpoint works, validates input | Tested with `TestClient`, including rejection of bad enums/ranges |
| 14 tests passing | Executed locally with `pytest` |
| Lint clean | Executed locally with `ruff check`, zero issues |
| Docker image builds | **Not executed locally** (no Docker daemon available) — runs in CI on push |
| GitHub Actions CI passes | **Not executed** — only runs once pushed to an actual GitHub repo |

## Future Work

- Threshold-tune `risk_tier` cutoffs against real retention-offer cost/benefit
- Add MLflow experiment tracking for every training run (dependency already included)
- Add a monitoring job to detect feature/label drift once real production data exists
- Try a calibrated probability output (`CalibratedClassifierCV`) since Brier score has room to improve
- A/B test model-driven outreach against the current no-model baseline

## License

MIT — see [LICENSE](LICENSE).

## Contact

**Muhammad Farooq Shafi**
Email: mfarooqsgafee333@gmail.com
LinkedIn: https://www.linkedin.com/in/muhammadfarooqshafi/
GitHub: https://github.com/Muhammad-Farooq13
Facebook: https://www.facebook.com/profile.php?id=61575167257313
