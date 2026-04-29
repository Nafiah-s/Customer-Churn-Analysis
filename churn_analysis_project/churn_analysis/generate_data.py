import numpy as np
import pandas as pd

np.random.seed(42)
N = 7043

tenure = np.random.exponential(scale=28, size=N).clip(1, 72).astype(int)

contract_probs = [0.55, 0.24, 0.21]
contract = np.random.choice(
    ["Month-to-month", "One year", "Two year"],
    p=contract_probs, size=N
)

base_charge = np.where(contract == "Month-to-month", 70,
              np.where(contract == "One year",        55, 45))
monthly_charges = (base_charge + np.random.normal(0, 15, N)).clip(18, 118).round(2)

total_charges = (monthly_charges * tenure + np.random.normal(0, 50, N)).clip(0).round(2)

internet = np.random.choice(
    ["DSL", "Fiber optic", "No"],
    p=[0.34, 0.44, 0.22], size=N
)

payment = np.random.choice(
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
    p=[0.34, 0.23, 0.22, 0.21], size=N
)

paperless = np.random.choice(["Yes", "No"], p=[0.59, 0.41], size=N)

senior = np.random.choice([0, 1], p=[0.84, 0.16], size=N)

partner     = np.random.choice(["Yes", "No"], p=[0.48, 0.52], size=N)
dependents  = np.random.choice(["Yes", "No"], p=[0.30, 0.70], size=N)

tech_support    = np.random.choice(["Yes", "No", "No internet service"], p=[0.29, 0.49, 0.22], size=N)
online_security = np.random.choice(["Yes", "No", "No internet service"], p=[0.28, 0.50, 0.22], size=N)

churn_prob = (
    0.05
    + 0.35 * (contract == "Month-to-month")
    + 0.10 * (contract == "One year")
    + 0.25 * (tenure <= 3)
    + 0.10 * (monthly_charges > 75)
    + 0.08 * (internet == "Fiber optic")
    + 0.07 * (payment == "Electronic check")
    - 0.10 * (tech_support == "Yes")
    - 0.08 * (online_security == "Yes")
    - 0.15 * (tenure > 36)
)
churn_prob = churn_prob.clip(0.02, 0.92)
churn = np.random.binomial(1, churn_prob)

df = pd.DataFrame({
    "customerID":       [f"T-{str(i).zfill(5)}" for i in range(1, N + 1)],
    "SeniorCitizen":    senior,
    "Partner":          partner,
    "Dependents":       dependents,
    "tenure":           tenure,
    "InternetService":  internet,
    "OnlineSecurity":   online_security,
    "TechSupport":      tech_support,
    "PaperlessBilling": paperless,
    "PaymentMethod":    payment,
    "Contract":         contract,
    "MonthlyCharges":   monthly_charges,
    "TotalCharges":     total_charges,
    "Churn":            np.where(churn == 1, "Yes", "No"),
})

out = "data/telco_churn.csv"
df.to_csv(out, index=False)
print(f"Dataset saved → {out}  ({len(df):,} rows)")
print(df["Churn"].value_counts())
