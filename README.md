

# Customer Churn Analysis
Built a customer churn analysis pipeline using Python to analyze 7,043 telecom records, applying feature engineering and visualization techniques to detect churn patterns and segment high-risk customers.

---

## Project Structure

```
churn_analysis/
├── data/
│   └── telco_churn.csv
├── outputs/
│   ├── 01_tenure_histogram.png
│   ├── 02_charges_histogram.png
│   ├── 03_tenure_boxplot.png
│   ├── 04_charges_boxplot.png
│   ├── 05_churn_by_contract.png
│   ├── 06_churn_by_tenure_band.png
│   ├── 07_churn_by_charge_tier.png
│   ├── 08_correlation_heatmap.png
│   ├── 09_churn_by_internet.png
│   ├── 10_tenure_contract_heatmap.png
│   ├── 11_churn_by_payment.png
│   └── key_findings.txt
├── churn_analysis.py
├── requirements.txt
└── README.md
```

---

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run analysis
python churn_analysis.py
```

All visual outputs will be generated inside the `outputs/` folder.

---

## Dataset Overview

* Total Customers: **7,043**
* Domain: **Telecom**
* Key Features:

  * Customer tenure
  * Contract type
  * Monthly charges
  * Internet service type
  * Payment method
  * Churn status

---

## Feature Engineering

| Feature Name     | Description                                                              |
| ---------------- | ------------------------------------------------------------------------ |
| `TenureBand`     | Categorized tenure into segments (0–3, 4–12, 13–24, 25–48, 49–72 months) |
| `ContractBucket` | Encoded contract types (Month-to-month, One year, Two year)              |
| `ChargeTier`     | Segmented customers into Low / Medium / High / Premium based on charges  |
| `ChurnBinary`    | Converted churn status into numerical format (0 = No, 1 = Yes)           |

---

## Visualizations (11 Insights)

| #  | Visualization     | Purpose                           |
| -- | ----------------- | --------------------------------- |
| 01 | Tenure Histogram  | Distribution of customer tenure   |
| 02 | Charges Histogram | Monthly charges distribution      |
| 03 | Tenure Boxplot    | Churn vs tenure comparison        |
| 04 | Charges Boxplot   | Churn vs charges comparison       |
| 05 | Bar Chart         | Churn rate by contract type       |
| 06 | Bar Chart         | Churn by tenure band              |
| 07 | Bar Chart         | Churn by charge tier              |
| 08 | Heatmap           | Correlation between features      |
| 09 | Stacked Bar       | Churn by internet service         |
| 10 | Heatmap           | Tenure vs contract churn analysis |
| 11 | Bar Chart         | Churn by payment method           |

---

## Key Insights

* **Contract type is the strongest churn driver**
  Customers with **monthly contracts show significantly higher churn** compared to long-term contracts.

* **Early-stage customers are high-risk**
  Users within the **first 3 months of tenure** are most likely to churn.

* **Critical Finding:**
 **38% of churned customers** belong to:

  * Month-to-month contracts
  * Less than 3 months tenure

  → Indicates need for **early engagement strategies**.

* **Higher monthly charges increase churn probability**
  Premium users churn more due to perceived value mismatch.

* **Payment behavior impacts churn**
  Certain payment methods show higher churn rates, suggesting trust or convenience issues.

---

## Business Recommendations

* Implement **onboarding engagement programs** within first 90 days
* Offer **discounts or incentives for long-term contracts**
* Introduce **value-added services** for high-paying customers
* Encourage **auto-payment methods** to reduce churn risk

---

## Skills Demonstrated

* Exploratory Data Analysis (EDA)
* Data Cleaning & Transformation
* Feature Engineering (Binning, Encoding)
* Data Visualization (Matplotlib, Seaborn)
* Business Insight Generation
* Customer Segmentation Analysis

---

## Tech Stack

* Python
* Pandas
* NumPy
* Matplotlib
* Seaborn

---

## How This Project Adds Value

This project demonstrates the ability to:

* Translate raw data into **actionable business insights**
* Identify **customer risk patterns**
* Support **data-driven decision making** in telecom/customer retention strategies

---
## Author

**Nafiah S**  
B.Tech Information Technology  
Data Analytics | Python | Power BI | SQL  


