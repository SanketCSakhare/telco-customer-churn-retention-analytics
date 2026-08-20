"""Build churn, targeting, customer-value and retention decision outputs."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
CHARTS = ROOT / "dashboard" / "screenshots"

REQUIRED = {
    "customerID", "SeniorCitizen", "tenure", "InternetService", "OnlineSecurity",
    "TechSupport", "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges",
    "TotalCharges", "Churn",
}
FEATURES = [
    "SeniorCitizen", "tenure", "MonthlyCharges", "InternetService", "OnlineSecurity",
    "TechSupport", "Contract", "PaperlessBilling", "PaymentMethod",
]


def locate_input() -> Path:
    candidates = sorted(RAW.glob("*.csv"))
    if not candidates:
        raise FileNotFoundError("No CSV found. Run src/generate_demo_data.py or add the Kaggle file.")
    real = [path for path in candidates if "demo" not in path.name.lower()]
    return real[0] if real else candidates[0]


def clean_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    missing = REQUIRED - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    result = df.copy()
    result["TotalCharges"] = pd.to_numeric(result["TotalCharges"], errors="coerce")
    result["TotalCharges"] = result["TotalCharges"].fillna(result["MonthlyCharges"] * result["tenure"])
    if result["customerID"].duplicated().any():
        raise ValueError("customerID must be unique")
    if not result["Churn"].isin(["Yes", "No"]).all():
        raise ValueError("Churn must contain only Yes or No")
    if (result[["tenure", "MonthlyCharges", "TotalCharges"]] < 0).any().any():
        raise ValueError("Customer value fields cannot be negative")
    return result


def prepare_matrix(df: pd.DataFrame, columns=None, means=None, scales=None):
    matrix = pd.get_dummies(df[FEATURES], drop_first=True, dtype=float)
    numeric = ["SeniorCitizen", "tenure", "MonthlyCharges"]
    if columns is None:
        columns = matrix.columns
    matrix = matrix.reindex(columns=columns, fill_value=0.0)
    if means is None:
        means = matrix[numeric].mean()
    if scales is None:
        scales = matrix[numeric].std().replace(0, 1).fillna(1)
    matrix[numeric] = (matrix[numeric] - means) / scales
    return matrix, columns, means, scales


def sigmoid(values):
    return 1 / (1 + np.exp(-np.clip(values, -30, 30)))


def fit_logistic(x, y, penalty=0.25):
    x_bias = np.column_stack([np.ones(len(x)), x])

    def objective(beta):
        probabilities = sigmoid(x_bias @ beta)
        loss = -np.mean(y * np.log(probabilities + 1e-10) + (1 - y) * np.log(1 - probabilities + 1e-10))
        return loss + penalty * np.sum(beta[1:] ** 2) / (2 * len(y))

    result = minimize(objective, np.zeros(x_bias.shape[1]), method="L-BFGS-B")
    if not result.success:
        raise RuntimeError(f"Model optimisation failed: {result.message}")
    return result.x


def predict(beta, x):
    return sigmoid(np.column_stack([np.ones(len(x)), x]) @ beta)


def auc_score(y, probabilities):
    positives = y == 1
    n_pos, n_neg = positives.sum(), (~positives).sum()
    ranks = rankdata(probabilities)
    return (ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def reason(row):
    reasons = []
    if row["Contract"] == "Month-to-month": reasons.append("month-to-month contract")
    if row["tenure"] < 12: reasons.append("new customer")
    if row["TechSupport"] == "No": reasons.append("no tech support")
    if row["PaymentMethod"] == "Electronic check": reasons.append("electronic check")
    if row["InternetService"] == "Fiber optic": reasons.append("fiber optic service")
    return ", ".join(reasons[:3]) or "modelled behavioural risk"


def segment_table(df, field):
    return (
        df.groupby(field, dropna=False)
        .agg(customers=("customerID", "count"), churned=("churn_flag", "sum"),
             monthly_revenue=("MonthlyCharges", "sum"), avg_monthly_charge=("MonthlyCharges", "mean"))
        .assign(churn_rate=lambda x: x["churned"] / x["customers"])
        .reset_index()
        .sort_values("churn_rate", ascending=False)
    )


def charts(df, deciles):
    CHARTS.mkdir(parents=True, exist_ok=True)
    colors = ["#D1495B", "#00798C", "#2E7D32"]
    contract = segment_table(df, "Contract")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    axes[0].bar(contract["Contract"], contract["churn_rate"] * 100, color=colors)
    axes[0].set_title("Churn rate by contract")
    axes[0].set_ylabel("Churn rate (%)")
    axes[0].tick_params(axis="x", rotation=15)
    axes[1].bar(deciles["risk_decile"].astype(str), deciles["actual_churn_rate"] * 100, color="#D1495B")
    axes[1].set_title("Actual churn by predicted-risk decile")
    axes[1].set_xlabel("Risk decile (10 = highest risk)")
    axes[1].set_ylabel("Churn rate (%)")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Retention opportunity and model lift", fontsize=15, fontweight="bold")
    fig.tight_layout()
    fig.savefig(CHARTS / "retention_analytics_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    source = locate_input()
    df = clean_and_validate(pd.read_csv(source))
    df["churn_flag"] = (df["Churn"] == "Yes").astype(int)
    y = df["churn_flag"].to_numpy()

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(df))
    split = int(len(df) * 0.70)
    train, test = indices[:split], indices[split:]
    train_matrix, model_columns, means, scales = prepare_matrix(df.iloc[train])
    test_matrix, _, _, _ = prepare_matrix(
        df.iloc[test], columns=model_columns, means=means, scales=scales
    )
    full_matrix, _, _, _ = prepare_matrix(
        df, columns=model_columns, means=means, scales=scales
    )
    beta = fit_logistic(train_matrix.to_numpy(), y[train])
    test_probability = predict(beta, test_matrix.to_numpy())
    model_auc = auc_score(y[test], test_probability)
    df["churn_probability"] = predict(beta, full_matrix.to_numpy())

    df["annual_revenue_gbp"] = df["MonthlyCharges"] * 12
    df["expected_revenue_at_risk_gbp"] = df["churn_probability"] * df["annual_revenue_gbp"]
    offer_cost, save_rate = 50.0, 0.25
    df["expected_net_retention_value_gbp"] = (
        df["expected_revenue_at_risk_gbp"] * save_rate - offer_cost
    )
    df["recommended_action"] = np.where(
        df["expected_net_retention_value_gbp"] > 0, "Target with retention offer", "Do not target"
    )
    df["risk_reason"] = df.apply(reason, axis=1)
    df["risk_decile"] = pd.qcut(df["churn_probability"], 10, labels=False, duplicates="drop") + 1

    deciles = (
        df.groupby("risk_decile")
        .agg(customers=("customerID", "count"), predicted_churn=("churn_probability", "mean"),
             actual_churn_rate=("churn_flag", "mean"), revenue_at_risk_gbp=("expected_revenue_at_risk_gbp", "sum"))
        .reset_index()
    )
    baseline = df["churn_flag"].mean()
    deciles["lift_vs_average"] = deciles["actual_churn_rate"] / baseline

    drivers = pd.DataFrame({"feature": ["intercept"] + model_columns.tolist(), "coefficient": beta})
    drivers["absolute_importance"] = drivers["coefficient"].abs()
    drivers = drivers.sort_values("absolute_importance", ascending=False)
    queue = df[df["recommended_action"] == "Target with retention offer"].sort_values(
        "expected_net_retention_value_gbp", ascending=False
    )[["customerID", "churn_probability", "MonthlyCharges", "annual_revenue_gbp",
       "expected_revenue_at_risk_gbp", "expected_net_retention_value_gbp", "risk_reason"]]

    PROCESSED.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED / "customers_retention_scored.csv", index=False)
    queue.to_csv(PROCESSED / "retention_targeting_queue.csv", index=False)
    deciles.to_csv(PROCESSED / "risk_decile_performance.csv", index=False)
    drivers.to_csv(PROCESSED / "model_drivers.csv", index=False)
    for field, filename in [("Contract", "contract_summary.csv"), ("InternetService", "internet_summary.csv"), ("PaymentMethod", "payment_summary.csv")]:
        segment_table(df, field).to_csv(PROCESSED / filename, index=False)

    top_decile = deciles.loc[deciles["risk_decile"].idxmax()]
    metrics = {
        "customers": int(len(df)), "churn_rate": float(baseline), "test_auc": float(model_auc),
        "target_customers": int(len(queue)), "total_revenue_at_risk_gbp": float(df["expected_revenue_at_risk_gbp"].sum()),
        "target_net_value_gbp": float(queue["expected_net_retention_value_gbp"].sum()),
        "top_decile_lift": float(top_decile["lift_vs_average"]), "source_file": source.name,
    }
    (PROCESSED / "executive_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    recommendation = f"""# Retention Recommendation

## Decision

Prioritise **{len(queue):,} customers** whose expected retained value exceeds the GBP {offer_cost:.0f} offer cost. The model achieved a holdout AUC of **{model_auc:.3f}**, while the highest-risk decile produced **{top_decile['lift_vs_average']:.2f}x** the portfolio churn rate.

## Commercial Opportunity

- Portfolio churn rate: **{baseline:.1%}**
- Expected 12-month revenue at risk: **GBP {metrics['total_revenue_at_risk_gbp']:,.0f}**
- Expected net value from the prioritised queue: **GBP {metrics['target_net_value_gbp']:,.0f}**

## Activation Plan

Run a randomised holdout campaign within the prioritised queue. Offer assisted onboarding or service support before discounting. Measure incremental retention, cost per saved customer, 90-day survival and realised net revenue.

## Guardrail

The targeting economics assume a 25% save rate and GBP 50 contact-and-offer cost. Recalculate the queue when either assumption changes. Demo outputs are synthetic unless `source_file` identifies the Kaggle CSV.
"""
    (ROOT / "docs" / "retention_recommendation.md").parent.mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "retention_recommendation.md").write_text(recommendation, encoding="utf-8")
    charts(df, deciles)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
