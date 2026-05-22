# Project Dataset Sources

This document provides a registry of all datasets used across the five parts of the capstone project. 

| Part | Dataset Name | Purpose | Data Integrity Notes |
| :--- | :--- | :--- | :--- |
| **1** | `part_1_ecommerce_customer_segmentation.csv` | Customer Clustering (RFM) | Contains clean transactional data for K-Means analysis. |
| **2** | `part_2_market_basket_analysis.csv` | Association Rule Mining | Transactional product data requiring basket transformation. |
| **3** | `part_3_customer_churn_prediction.csv` | Churn Classification | Contains missing/blank values in `TotalCharges` requiring imputation. |
| **4** | `part_4_marketing_budget_optimization.csv` | Multiple Linear Regression | Includes campaign spend metrics and revenue targets. |
| **5** | `part_5_customer_ltv_prediction.csv` | LTV Spending Prediction | Contains diverse behavioral features; requires categorical encoding. |

## Origin Statement
All datasets utilized in this project are **synthetic** and provided for educational and evaluation purposes within the Masai School data science curriculum. 

## Data Handling Protocol
To ensure the reproducibility of our models, the following cleaning steps were applied universally:
- **Null Value Handling:** Median imputation was utilized for continuous numeric variables.
- **Data Encoding:** Categorical variables were processed via One-Hot Encoding (`pd.get_dummies`).
- **Feature Scaling:** `StandardScaler` was applied to numeric features prior to training models (Regression/K-Means) to ensure feature parity.