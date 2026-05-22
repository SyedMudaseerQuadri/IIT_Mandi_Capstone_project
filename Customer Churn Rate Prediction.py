# --- WARNING SUPPRESSION ---
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import os

# ---------------------------------------------------------
# PHASE 1: LOCAL DATA LOADING
# ---------------------------------------------------------
# Set your local file path here
file_path = r"C:\Users\ASUS\Downloads\part_3_customer_churn_prediction.csv"

if not os.path.exists(file_path):
    print(f"Error: File not found at {file_path}. Please check your path.")
else:
    df = pd.read_csv(file_path, encoding='unicode_escape')
    print("Dataset loaded successfully!")
    
    print("\n--- DATA OVERVIEW ---")
    print(df.head())

    # ---------------------------------------------------------
    # PHASE 2: DATA CLEANING & PREPROCESSING
    # ---------------------------------------------------------
    print("\n--- PREPROCESSING DATA ---")
    
    # 1. Handle TotalCharges hidden missing values
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    missing_count = df['TotalCharges'].isnull().sum()
    df['TotalCharges'] = df['TotalCharges'].fillna(df['TotalCharges'].median())
    print(f"Fixed {missing_count} missing values in 'TotalCharges'.")

    # 2. Drop CustomerID
    df.drop('CustomerID', axis=1, inplace=True, errors='ignore')

    # 3. Convert target variable 'Churn' to 1 and 0
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

    # 4. One-Hot Encode all categorical variables
    df_encoded = pd.get_dummies(df, drop_first=True)
    
    print(f"Data successfully encoded. Final shape: {df_encoded.shape}")

    # ---------------------------------------------------------
    # PHASE 3: MODEL TRAINING
    # ---------------------------------------------------------
    print("\n--- TRAINING THE MACHINE LEARNING MODEL ---")
    
    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler()
    cols_to_scale = ['Tenure', 'MonthlyCharges', 'TotalCharges']
    X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])
    X_test[cols_to_scale] = scaler.transform(X_test[cols_to_scale])

    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    rf_model.fit(X_train, y_train)

    # ---------------------------------------------------------
    # PHASE 4: EVALUATION & RESULTS
    # ---------------------------------------------------------
    y_pred = rf_model.predict(X_test)
    
    print("\n--- CLASSIFICATION REPORT ---")
    print(classification_report(y_test, y_pred, target_names=['Retained (0)', 'Churned (1)']))

    # ---------------------------------------------------------
    # PHASE 5: BUSINESS INSIGHTS
    # ---------------------------------------------------------
    importances = rf_model.feature_importances_
    feature_names = X.columns
    feature_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
    feature_df = feature_df.sort_values(by='Importance', ascending=False).head(10)

    print("\n--- KEY BUSINESS INSIGHT ---")
    print(f"Primary churn drivers: {feature_df.iloc[0]['Feature']} and {feature_df.iloc[1]['Feature']}.")

    # ---------------------------------------------------------
    # PHASE 6: DATA VISUALIZATION
    # ---------------------------------------------------------
    sns.set_theme(style="whitegrid")

    # Heatmap
    plt.figure(figsize=(6, 4))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap='Blues')
    plt.title('Churn Prediction Confusion Matrix')
    plt.show()

    # Bar chart
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Importance', y='Feature', data=feature_df, palette='Reds_r')
    plt.title('Top 10 Drivers of Customer Churn')
    plt.show()