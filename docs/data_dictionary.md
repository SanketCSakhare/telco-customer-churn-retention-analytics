# Data Dictionary

The source follows Kaggle's **Telco Customer Churn** schema. Each row represents one customer.

| Group | Main fields | Marketing use |
| --- | --- | --- |
| Customer | `customerID`, `SeniorCitizen`, `Partner`, `Dependents` | Audience profile |
| Relationship | `tenure`, `Contract` | Lifecycle and commitment |
| Services | `InternetService`, `OnlineSecurity`, `TechSupport` | Product and service experience |
| Billing | `PaymentMethod`, `PaperlessBilling`, `MonthlyCharges`, `TotalCharges` | Value and payment friction |
| Outcome | `Churn` | Customer left in the previous month |

Derived fields include churn probability, risk decile, annual revenue, expected revenue at risk, expected net retention value, reason, and recommended action.

