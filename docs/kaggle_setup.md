# Kaggle Setup

Dataset: [Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Kaggle's API metadata reported about 561,000 downloads, 3,713 votes, and 2.99 million views when this project was created in June 2026.

1. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle.
2. Place it in `data/raw/`.
3. Run `python src/analyse_retention.py`.

The analysis automatically prefers a non-demo CSV when one is present. Raw Kaggle files are excluded from Git because their licence remains with the original authors. Run `python src/generate_demo_data.py` for a schema-compatible synthetic fallback.

