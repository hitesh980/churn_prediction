#  churn-prediction-project 📞📊

A machine learning project to predict customer churn for a telecommunications company using the Telco Customer Churn dataset.

## 1. Project Goal and Problem Description

The core problem is **customer churn**, which is the phenomenon of customers leaving a service provider. For a telecom company, retaining existing customers is often much cheaper than acquiring new ones.

Our goal is to build a classification model to predict which customers are **most likely to churn (target variable = 'Yes' or 1)**. This predictive model can be used by the marketing and retention teams to:

* **Proactively identify** high-risk customers.
* **Target** those customers with special offers or interventions (e.g., discounts, personalized support) *before* they leave.

## 2. Dataset and Data Source

This project uses the **Telco Customer Churn** dataset.

* **Location:** The raw data is assumed to be stored in: `data/raw/Telco_Customer_Churn.csv`.
* **Target Variable:** `Churn` (Categorical: 'Yes' or 'No', mapped to 1 or 0 for modeling).
* **Key Preprocessing:** Customer ID column was dropped, string 'TotalCharges' was converted to numeric with null values imputed with 0.0, and all other categorical columns were one-hot encoded (`pd.get_dummies`).

## 3. Model and Performance Summary

Multiple models (Logistic Regression, Random Forest, XGBoost) were evaluated in the notebook. The **Tuned Random Forest Classifier** was selected as the final model due to its optimal performance in cross-validation.

| Metric (on Test Set) | Value |
| :--- | :--- |
| **Model Type** | Tuned Random Forest Classifier |
| **Area Under ROC Curve (AUC)** | [INSERT FINAL AUC SCORE HERE - e.g., 0.8542] |
| **F1-Score** | [INSERT FINAL F1-SCORE HERE - e.g., 0.6870] |

---

## 4. How to Run the Project (Reproducibility)

The entire project is designed to be fully reproducible using Python and Docker.

### 4.1. Local Environment Setup (Dependencies)

To run the training script locally, you must install the required dependencies:

```bash
# 1. Ensure your virtual environment is activated
# 2. Install all dependencies listed in requirements.txt
pip install -r requirements.txt