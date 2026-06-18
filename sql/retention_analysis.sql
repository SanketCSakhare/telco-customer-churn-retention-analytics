-- Segment churn and revenue exposure.
SELECT
    Contract,
    COUNT(*) AS customers,
    AVG(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0.0 END) AS churn_rate,
    SUM(MonthlyCharges) AS monthly_revenue
FROM telco_customers
GROUP BY Contract
ORDER BY churn_rate DESC;

-- Marketing activation queue based on expected value, not risk alone.
SELECT
    customerID,
    churn_probability,
    expected_revenue_at_risk_gbp,
    expected_net_retention_value_gbp,
    risk_reason
FROM customers_retention_scored
WHERE expected_net_retention_value_gbp > 0
ORDER BY expected_net_retention_value_gbp DESC;

