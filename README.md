E-Commerce Customer Segmentation

1. Project Overview

This project focuses on leveraging data-driven decision-making to solve critical business problems. By applying machine learning and statistical analysis, we aim to extract actionable insights that improve business efficiency and customer experience.
2. Business Problem

The company faces challenges in [e.g., segmenting customers for personalized marketing / predicting churn / optimizing ad spend]. This project aims to identify high-value patterns in the data to drive growth and retention.
3. Dataset Source

Synthetic dataset provided as part of the project assignment for academic use.
4. Dataset Description

The dataset contains [Number] transactions and [Number] features, including:

    [Feature 1]: [Description]

    [Feature 2]: [Description]

    [Target Variable]: [Description]

5. Tools and Libraries Used

    Python

    Pandas & NumPy (Data manipulation)

    Scikit-Learn (Machine learning algorithms)

    Matplotlib & Seaborn (Data visualization)

    [Add library like 'mlxtend' if doing Market Basket Analysis]

6. Steps Performed

    Data Cleaning (Handling nulls, duplicates, and invalid values).

    Exploratory Data Analysis (EDA) to understand distributions.

    Feature Engineering (RFM calculation, Encoding, Scaling).

    Model Training ([Specify Model, e.g., K-Means / Random Forest / Linear Regression]).

    Evaluation & Visualization.

7. Data Cleaning Summary

[e.g., Missing CustomerIDs were dropped, 'TotalCharges' was coerced to numeric, and negative quantities were filtered out to maintain data integrity.]
8. Key EDA Insights

    [Insight 1: e.g., Most sales originate from the UK market.]

    [Insight 2: e.g., There is a strong correlation between tenure and churn.]

9. Model/Analysis Summary

[e.g., We implemented a K-Means algorithm with K=4 to segment customers. Our model achieved an R-squared score of 0.85, indicating high predictive power.]
10. Final Business Recommendations

    Recommendation 1: [e.g., Focus retention budget on 'At-Risk' customers identified in Cluster 2.]

    Recommendation 2: [e.g., Implement bundle deals for items with high Lift scores.]

11. How to Run the Project

    Clone this repository.

    Install dependencies: pip install -r requirements.txt

    Run the notebook/script: [e.g., jupyter notebook main.ipynb]


# Market Basket Analysis - Product Association Mining

## 1. Project Overview
This project performs association rule mining on transactional data to identify products that are frequently purchased together. The goal is to provide actionable insights for cross-selling strategies and store/website layout optimization.

## 2. Business Problem
The business needs to increase average order value (AOV) by identifying product pairings that customers naturally purchase in the same transaction, which can be leveraged for bundling and recommendations.

## 3. Dataset Source
Synthetic dataset provided as part of the project assignment for academic use.

## 4. Dataset Description
The dataset consists of transaction-level records, including:
- **TransactionID**: Unique identifier for each order.
- **ProductName**: The item purchased.
- **Quantity**: The volume per transaction.
- **UnitPrice**: The cost per item.

## 5. Tools and Libraries Used
- Python, Pandas, NumPy
- MLxtend (Apriori Algorithm, Association Rules)
- Matplotlib & Seaborn

## 6. Steps Performed
1. Data cleaning and aggregation into a basket-style matrix.
2. Encoding of data into binary format (1 for present, 0 for absent).
3. Application of the Apriori algorithm to identify frequent itemsets.
4. Generation of association rules based on Support, Confidence, and Lift.

## 7. Data Cleaning Summary
Transactions were grouped by `TransactionID` and `ProductName`. Any missing values were filled, and quantities were converted to binary boolean values required for the Apriori algorithm.

## 8. Key EDA Insights
- The algorithm identified distinct product pairs with a Lift > 1, indicating a strong positive association.
- Customers frequently pair grocery items with specific household necessities.

## 9. Model Summary
We used the Apriori algorithm with a `min_support` of 0.01. The strongest associations were ranked by **Lift**, providing a high-confidence cross-selling framework.

## 10. Final Business Recommendations
- **Dynamic Bundling:** Offer a "Complete the Set" discount when a customer adds the primary item from a high-lift pair to their cart.
- **Aisle Optimization:** In physical retail, place associated products (e.g., Coffee and Coffee Filters) in proximity to reduce friction.

## 11. How to Run the Project
1. Clone this repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Run the notebook: `market_basket_analysis.ipynb`

# Telecom Customer Churn Prediction

## 1. Project Overview
A machine learning classification project aimed at predicting customer churn based on historical telecom usage, billing, and demographic data.

## 2. Business Problem
High churn rates directly impact revenue. We need to identify "at-risk" customers before they cancel their subscriptions.

## 3. Dataset Description
Contains customer demographics, services (DSL/Fiber), billing information, and the target variable `Churn` (Yes/No).

## 4. Tools Used
Python, Pandas, Scikit-Learn (Random Forest Classifier, StandardScaler), Seaborn.

## 5. Data Cleaning Summary
Fixed blank spaces in `TotalCharges` by coercing to numeric and filling with the median. Converted `Churn` into a binary format (1=Yes, 0=No).

## 6. Model Summary
We trained a **Random Forest Classifier** with `class_weight='balanced'` to handle the inherent imbalance in churn datasets.

## 7. Final Business Recommendations
- **Retention Strategy:** Focus on customers on "Month-to-month" contracts, as this was identified as a top churn driver.
- **Early-Tenure Loyalty:** Customers with low `Tenure` are leaving early; introduce a "Welcome Discount" or premium onboarding experience for the first 90 days.

# Marketing Budget Optimization

## 1. Project Overview
This project uses Multiple Linear Regression to analyze the impact of different marketing spend channels on `Sales_Revenue`.

## 2. Business Problem
The marketing team is unsure which channels provide the best ROI. We aim to identify the most effective budget allocation to maximize revenue.

## 3. Tools Used
Python, Pandas, Scikit-Learn (LinearRegression), Seaborn (Correlation Heatmap).

## 4. Key EDA Insights
- TV and Social Media show the highest correlation with `Sales_Revenue`.
- Outliers were identified and treated to ensure the regression model is not skewed.

## 5. Final Business Recommendations
- **Budget Reallocation:** Based on the model coefficients, we recommend shifting funds away from `{Lowest Coefficient Channel}` and moving them into `{Highest Coefficient Channel}` to see immediate growth in revenue.

1. Deep Dive into the Features

Your dataset for Part 5 is rich. Before you train your model, perform these checks during your Exploratory Data Analysis (EDA) phase to ensure the model is robust:

    LoyaltyTier (Categorical): This is likely your most important predictor. If you have "Gold", "Silver", and "Bronze", ensure you encode these correctly. pd.get_dummies is fine, but you could also use Label Encoding (1 for Bronze, 2 for Silver, 3 for Gold) because there is an inherent ordinal order to these tiers.

    ReturnRate & CancellationRate (Continuous): These are "negative predictors." In your business recommendation section, you should hypothesize that higher rates of these will lead to lower FutureSpending.

    Year1Spending vs FutureSpending: This is your "Leakage Check." In real-world data science, Year1Spending is often highly correlated with FutureSpending. If your model has 99% accuracy, check if you accidentally included a feature that is too similar to the target variable.

2. Advanced Modeling Strategy

Since you are using RandomForestRegressor, you have the ability to go beyond simple predictions.

    Residual Analysis: After you run your model, plot the "Actual vs. Predicted" values (as I included in the code). If you see a "fan shape" in the residuals (where the error grows as the spending amount grows), it means your model is less accurate for high-spending VIPs.

    Hyperparameter Tuning: To impress your evaluators, try adding n_estimators=200, max_depth=10 to your RandomForestRegressor initialization. This prevents the model from "overfitting" (memorizing the training data).

3. Strategic Business Recommendations (The "Why")

The Masai graders are looking for "Business Acumen." Don't just say "The model works." Link your findings to company strategy:

    If the model shows high AnnualIncome leads to FutureSpending: Recommend that the marketing team uses Facebook/LinkedIn "Lookalike Audiences" targeting high-income demographics.

    If DiscountUsedLastCampaign has a negative coefficient: This suggests that customers who only buy during discounts have lower long-term value. Recommendation: Shift marketing spend away from aggressive discounting and toward value-based branding to attract higher-quality, full-price customers.

    Identifying "Dormant" High-Value Customers: If your model predicts high FutureSpending but DaysSinceLastPurchase is high, recommend an automated "We Miss You" re-engagement email sequence to these specific individuals.

4. Checklist for your Submission

    Preprocessing: Did you drop CustomerID? (It's an identifier, not a feature, so it will break the math if left in).

    Visualization: Include the Actual vs Predicted scatter plot. The closer the dots are to a perfect diagonal line, the better your model is.

    Metrics: Always report MAE (Mean Absolute Error). In business terms, this means: "On average, our model's predictions are off by only $[MAE] in either direction." This is much easier for a non-technical manager to understand than R-squared.