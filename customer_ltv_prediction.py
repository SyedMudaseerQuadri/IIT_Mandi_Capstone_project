import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# --- PHASE 1: LOAD ---
file_path = r"C:\Users\ASUS\Downloads\part_5_customer_ltv_prediction.csv"
df = pd.read_csv(file_path)

# --- PHASE 2: PREPROCESSING ---
df.fillna(df.median(numeric_only=True), inplace=True)
df.drop('CustomerID', axis=1, inplace=True, errors='ignore')
df_encoded = pd.get_dummies(df, drop_first=True)

# --- PHASE 3: MODELING ---
X = df_encoded.drop('FutureSpending', axis=1)
y = df_encoded['FutureSpending']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# --- PHASE 4: RESULTS ---
y_pred = model.predict(X_test_scaled)
print(f"Model R-squared: {r2_score(y_test, y_pred):.3f}")
print(f"Mean Absolute Error: {mean_absolute_error(y_test, y_pred):.2f}")

# --- PHASE 5: VISUALIZATION ---
plt.figure(figsize=(8, 5))
sns.regplot(x=y_test, y=y_pred, scatter_kws={'alpha':0.3}, line_kws={'color':'red'})
plt.title("Actual vs Predicted Future Spending")
plt.xlabel("Actual Spending")
plt.ylabel("Predicted Spending")
plt.show()