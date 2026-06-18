# Telco Customer Churn and Retention Analytics

Marketing analytics case study using Kaggle's popular **Telco Customer Churn** dataset structure to identify churn drivers, quantify revenue at risk, prioritise economically viable retention offers, and design a measurable activation strategy.

Dataset: [Telco Customer Churn on Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

## Business Question

Which customers should receive a retention intervention, and where will the expected retained revenue justify the cost of the offer?

## Executive Approach

The project moves beyond a churn prediction score. It combines customer risk with annual revenue, an assumed 25% save rate, and a GBP 50 intervention cost. Customers enter the activation queue only when expected net retention value is positive.

## Demonstration Results

| KPI | Result |
| --- | ---: |
| Customers analysed | 7,043 |
| Portfolio churn rate | 23.2% |
| Holdout model AUC | 0.739 |
| Highest-risk decile lift | 2.40x |
| Economically viable targets | 2,378 |
| Expected 12-month revenue at risk | GBP 1.22m |
| Expected net retention value | GBP 95.6k |

> These results use the included synthetic fallback and demonstrate the decision workflow. Running the pipeline with the Kaggle CSV replaces them with real dataset results.

![Retention analytics overview](dashboard/screenshots/retention_analytics_overview.png)

## What This Demonstrates

- Churn driver and lifecycle segmentation
- Interpretable logistic propensity modelling
- Holdout AUC and risk-decile lift validation
- Customer lifetime value and revenue-at-risk analysis
- Expected-value-based campaign targeting
- SQL, Python, data validation and dashboard-ready outputs
- Experiment design for measuring incremental retention

## Repository Structure

```text
data/processed/            Scored customers, summaries and activation queue
dashboard/screenshots/     Recruiter-facing retention visual
docs/                      Dataset, dictionary and recommendation
sql/                       Segment and activation queries
src/                       Synthetic fallback and analysis pipeline
tests/                     Data-quality tests
```

## Run Locally

```powershell
pip install -r requirements.txt
python src/generate_demo_data.py
python src/analyse_retention.py
pytest -q
```

For the Kaggle file, follow `docs/kaggle_setup.md`. The raw dataset is deliberately excluded from GitHub; derived demo outputs are included so recruiters can inspect results immediately.

## Key Outputs

- `customers_retention_scored.csv`: customer-level probabilities and actions
- `retention_targeting_queue.csv`: commercially viable campaign audience
- `risk_decile_performance.csv`: model lift evidence
- `model_drivers.csv`: interpretable churn factors
- `retention_recommendation.md`: decision, activation plan and guardrails

## Suggested GitHub Topics

`marketing-analytics`, `customer-churn`, `retention-analytics`, `customer-lifetime-value`, `python`, `sql`, `kaggle`, `predictive-analytics`, `campaign-targeting`
