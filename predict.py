
import joblib
import pandas as pd
from flask import Flask, request, jsonify

MODEL_FILE = 'final_best_model.bin'
FEATURES_FILE = 'model_features.pkl'

# --- Load Model and Features ---
try:
    MODEL = joblib.load(MODEL_FILE)
    MODEL_FEATURES = joblib.load(FEATURES_FILE)
except FileNotFoundError:
    print("Error: Model or feature file not found. Run train.py first.")
    exit()

app = Flask('churn-prediction')


def predict_single_customer(customer):
   
    df = pd.DataFrame([customer])

   
    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0.0)
    
    if 'Churn' in df.columns:
         df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
         
  
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)

    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)
    
    current_features = df_encoded.columns.tolist()
    
    for feature in MODEL_FEATURES:
        if feature not in current_features:
            df_encoded[feature] = 0
            
    df_final = df_encoded[MODEL_FEATURES]
    
    y_pred_proba = MODEL.predict_proba(df_final)[0, 1]
    
    return y_pred_proba


@app.route('/predict', methods=['POST'])
def predict_endpoint():
    customer = request.get_json() 
    
    prediction_prob = predict_single_customer(customer)
    
    churn_status = 'Yes' if prediction_prob >= 0.5 else 'No' # Example threshold
    
    result = {
        'churn_probability': float(prediction_prob),
        'churn_status': churn_status,
        'model_used': 'RandomForest-Tuned'
    }

    return jsonify(result)

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=9696)