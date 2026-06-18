"""Generate schema-compatible synthetic data for reproducible portfolio review."""

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "raw" / "telco_churn_demo.csv"


def choice(rng, values, probabilities, size):
    return rng.choice(values, size=size, p=probabilities)


def main(rows: int = 7043, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    tenure = np.clip(rng.gamma(2.0, 16.0, rows).astype(int), 0, 72)
    contract = choice(rng, ["Month-to-month", "One year", "Two year"], [0.55, 0.21, 0.24], rows)
    internet = choice(rng, ["DSL", "Fiber optic", "No"], [0.34, 0.44, 0.22], rows)
    payment = choice(
        rng,
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        [0.34, 0.23, 0.22, 0.21],
        rows,
    )
    tech_support = np.where(internet == "No", "No internet service", choice(rng, ["Yes", "No"], [0.31, 0.69], rows))
    online_security = np.where(internet == "No", "No internet service", choice(rng, ["Yes", "No"], [0.29, 0.71], rows))
    paperless = choice(rng, ["Yes", "No"], [0.59, 0.41], rows)
    senior = rng.binomial(1, 0.16, rows)
    partner = choice(rng, ["Yes", "No"], [0.48, 0.52], rows)
    dependents = choice(rng, ["Yes", "No"], [0.30, 0.70], rows)

    monthly = 20 + (internet == "DSL") * 25 + (internet == "Fiber optic") * 50
    monthly = monthly + (tech_support == "Yes") * 8 + (online_security == "Yes") * 7
    monthly = np.clip(monthly + rng.normal(0, 8, rows), 18, 120).round(2)
    total = (monthly * np.maximum(tenure, 1) * rng.uniform(0.94, 1.04, rows)).round(2)

    logit = (
        -2.0
        + 1.15 * (contract == "Month-to-month")
        + 0.65 * (internet == "Fiber optic")
        + 0.48 * (payment == "Electronic check")
        + 0.45 * (tech_support == "No")
        + 0.35 * senior
        + 0.25 * (paperless == "Yes")
        - 0.032 * tenure
        + 0.008 * (monthly - 65)
    )
    probability = 1 / (1 + np.exp(-logit))
    churn = np.where(rng.random(rows) < probability, "Yes", "No")

    data = pd.DataFrame(
        {
            "customerID": [f"DEMO-{i:05d}" for i in range(1, rows + 1)],
            "gender": choice(rng, ["Female", "Male"], [0.5, 0.5], rows),
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": choice(rng, ["Yes", "No"], [0.90, 0.10], rows),
            "MultipleLines": choice(rng, ["Yes", "No", "No phone service"], [0.42, 0.48, 0.10], rows),
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": np.where(internet == "No", "No internet service", choice(rng, ["Yes", "No"], [0.35, 0.65], rows)),
            "DeviceProtection": np.where(internet == "No", "No internet service", choice(rng, ["Yes", "No"], [0.34, 0.66], rows)),
            "TechSupport": tech_support,
            "StreamingTV": np.where(internet == "No", "No internet service", choice(rng, ["Yes", "No"], [0.38, 0.62], rows)),
            "StreamingMovies": np.where(internet == "No", "No internet service", choice(rng, ["Yes", "No"], [0.39, 0.61], rows)),
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
            "Churn": churn,
        }
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(OUTPUT, index=False)
    print(f"Created {OUTPUT.relative_to(ROOT)} with {len(data):,} synthetic customers.")


if __name__ == "__main__":
    main()

