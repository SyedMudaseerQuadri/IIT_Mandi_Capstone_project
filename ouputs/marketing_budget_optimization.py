import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# --- PHASE 1: LOAD ---
file_path = r"C:\Users\ASUS\Downloads\part_4_marketing_budget_optimization.csv"
df = pd.read_csv(file_path)

# --- PHASE 2: PREPROCESSING ---
# Impute missing values
df.fillna(df.median(numeric_only=True), inplace=True)
# Drop non-numeric columns that can't be used for regression
df.drop(['CampaignID', 'Month', 'Region'], axis=1, inplace=True, errors='ignore')

# --- PHASE 3: MODELING ---
X = df.drop('Sales_Revenue', axis=1)
y = df['Sales_Revenue']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)

# --- PHASE 4: BUSINESS INSIGHTS ---
print(f"R-squared (Accuracy): {model.score(X_test, y_test):.3f}")
coefficients = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print("\n--- BUDGET ALLOCATION IMPACT ---")
print(coefficients.sort_values('Coefficient', ascending=False))

# --- PHASE 5: VISUALIZATION ---
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Ad Spend Correlation Heatmap")
plt.show()