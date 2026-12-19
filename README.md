# Customer Lifetime Value Prediction

Predicts customer lifetime value (CLV) from RFM-style features using
**linear regression implemented from scratch** (gradient descent on
standardised features). Standard library only — no installation needed.

> Learning project with synthetic data generated from a known formula plus
> noise, so the model's quality can be checked honestly on a held-out test
> set. Metrics printed by the demo come from that synthetic data.

## Run it

```bash
python3 demo.py
python3 -m unittest discover -s tests -v
```

Requires Python 3.10+. No dependencies.

## Structure

```
src/clv.py     synthetic data generation, LinearRegressionGD, MAE / R2 evaluation
demo.py        trains the model, prints metrics, feature weights, top customers
tests/         unit tests (determinism, R2, weight signs)
```

## Features

| Feature | Expected effect on CLV |
|---|---|
| recency_days (days since last order) | negative |
| frequency (number of orders) | positive |
| avg_order_value | positive |
| tenure_months | positive |
| support_tickets | negative |

## Learning notes

- **Standardisation matters**: gradient descent converges poorly when
  features live on very different scales (days vs. euros).
- **Train/test split**: metrics on training data flatter the model; the
  demo reports MAE and R² on customers the model never saw.
- **Reading weights**: because features are standardised, weight size shows
  relative importance — check the demo output against the table above.
- Natural next steps: gradient-boosted trees (XGBoost), SHAP explanations,
  survival/churn modelling, and serving predictions with FastAPI.
