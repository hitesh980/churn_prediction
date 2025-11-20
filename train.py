import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib


DATA_PATH = 'data/raw/Telco_Customer_Churn.csv'
MODEL_FILE = 'final_best_model.bin'
FEATURES_FILE = 'model_features.pkl'

def preprocess(df):
    df = df.copy()
    df = df.drop('customerID', axis=1)
    
    # Handle TotalCharges (must match notebook steps)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0.0)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # One-Hot Encoding
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)
    
    return df_encoded

def train_and_save_model():
    df = pd.read_csv(DATA_PATH)
    df_encoded = preprocess(df)

    X = df_encoded.drop('Churn', axis=1)
    y = df_encoded['Churn']

    X_train_full, _, y_train_full, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
   
    best_params = {
        'max_depth': 9,
        'n_estimators': 200,
        'min_samples_leaf': 5,
        'class_weight': 'balanced',
        'random_state': 42
    }
    
    final_model = RandomForestClassifier(**best_params)
    final_model.fit(X_train_full, y_train_full)
    
    # 5. Save Model and Feature List
    joblib.dump(final_model, MODEL_FILE)
    joblib.dump(X_train_full.columns.tolist(), FEATURES_FILE)
    
    print(f"Training completed. Model saved to {MODEL_FILE}")

if __name__ == '__main__':
    train_and_save_model()