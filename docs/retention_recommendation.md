# Retention Recommendation

## Decision

Prioritise **2,378 customers** whose expected retained value exceeds the GBP 50 offer cost. The model achieved a holdout AUC of **0.739**, while the highest-risk decile produced **2.40x** the portfolio churn rate.

## Commercial Opportunity

- Portfolio churn rate: **23.2%**
- Expected 12-month revenue at risk: **GBP 1,218,489**
- Expected net value from the prioritised queue: **GBP 95,573**

## Activation Plan

Run a randomised holdout campaign within the prioritised queue. Offer assisted onboarding or service support before discounting. Measure incremental retention, cost per saved customer, 90-day survival and realised net revenue.

## Guardrail

The targeting economics assume a 25% save rate and GBP 50 contact-and-offer cost. Recalculate the queue when either assumption changes. Demo outputs are synthetic unless `source_file` identifies the Kaggle CSV.
