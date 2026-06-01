# 💳 Credit Risk Scorecard — Loan Default Prediction

> An end-to-end credit risk modeling pipeline that processes 255,347 loan records, engineers 24 financial and demographic features, benchmarks 3 classification models, and deploys the best-performing model as a serialized scoring artifact — the type of output used in bank credit risk and lending advisory engagements.

---

## 🔍 Project Overview

This project builds a **loan default prediction system** on a large-scale consumer lending dataset. The goal is to identify which borrowers are likely to default before loan disbursement — enabling risk-tiered lending decisions. The pipeline covers data preprocessing, feature engineering, class imbalance handling, multi-model benchmarking, and model serialization.

**Dataset:** Loan Default Dataset — [Kaggle](https://www.kaggle.com/datasets/nikhil1e9/loan-default)
**Total Records:** 255,347 loan applications
**Features (raw → engineered):** 17 → 24
**Class Imbalance:** 88.4% Non-Default / 11.6% Default

---

## 📊 Model Benchmarking Results

| Model | Accuracy | F1 Score | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 67.66% | 0.334 | 0.753 |
| Random Forest | 88.49% | 0.036 | 0.744 |
| **Gradient Boosting** ✅ | **88.63%** | **0.093** | **0.758** |

> **Selected Model:** Gradient Boosting — highest ROC-AUC (0.758) and accuracy (88.63%)
> **Evaluation Split:** 80/20 train-test, stratified by default label

---

## 🧮 Feature Engineering

**Raw Input Features (17):**

| Feature | Type | Description |
|---|---|---|
| Age | Numeric | Borrower age |
| Income | Numeric | Annual income |
| LoanAmount | Numeric | Requested loan size |
| CreditScore | Numeric | Credit bureau score |
| MonthsEmployed | Numeric | Employment duration |
| NumCreditLines | Numeric | Number of active credit lines |
| InterestRate | Numeric | Loan interest rate |
| LoanTerm | Numeric | Loan duration (months) |
| DTIRatio | Numeric | Debt-to-Income ratio |
| Education | Categorical | High School / Bachelor's / Master's / PhD |
| EmploymentType | Categorical | Full-time / Part-time / Self-employed / Unemployed |
| MaritalStatus | Categorical | Single / Married / Divorced |
| HasMortgage | Binary (Yes/No) | Active mortgage flag |
| HasDependents | Binary (Yes/No) | Dependents flag |
| LoanPurpose | Categorical | Auto / Business / Education / Home / Other |
| HasCoSigner | Binary (Yes/No) | Co-signer flag |
| Default | Target (0/1) | Loan default label |

**Encoding Applied:**
- `Education` → One-hot encoded (4 dummies)
- `EmploymentType` → One-hot encoded (drop_first=True)
- `MaritalStatus` → One-hot encoded (drop_first=True)
- `LoanPurpose` → One-hot encoded (drop_first=True)
- `HasMortgage`, `HasDependents`, `HasCoSigner` → Binary mapped (Yes=1, No=0)
- `LoanID` → Dropped (non-predictive identifier)
- Logistic Regression inputs → StandardScaler normalized

**Final Feature Matrix: 24 columns**

---

## ⚖️ Class Imbalance Handling

| Class | Count | Share |
|---|---|---|
| Non-Default (0) | 225,694 | 88.4% |
| Default (1) | 29,653 | 11.6% |

Strategy applied: `class_weight='balanced'` for Logistic Regression and Random Forest, ensuring the minority default class receives proportionally higher training weight to reduce bias toward the majority class.

> **Known limitation:** Gradient Boosting (selected model) does not natively use class_weight. Next improvement: apply SMOTE oversampling or tune the classification threshold to maximize recall on defaulters — the higher-priority error in credit risk.

---

## 🛠️ Tech Stack

| Tool | Usage |
|---|---|
| **Python 3** | Core language |
| **Pandas** | Data loading, preprocessing, encoding |
| **NumPy** | Numerical operations |
| **Scikit-learn** | Model training, evaluation, scaling |
| **Joblib** | Model serialization (.pkl) |

---

## 📁 Project Structure

```
credit-risk-scorecard/
│
├── credit_risk_modeling.ipynb     # Full analysis notebook
├── Loan_default.csv               # Input dataset (download from Kaggle)
├── best_loan_model.pkl            # Serialized Gradient Boosting model (output)
└── README.md
```

---

## 🚀 Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/your-username/credit-risk-scorecard.git
cd credit-risk-scorecard

# 2. Install dependencies
pip install pandas numpy scikit-learn joblib

# 3. Download the dataset from Kaggle and place in root directory
# https://www.kaggle.com/datasets/nikhil1e9/loan-default
# File name: Loan_default.csv

# 4. Run the notebook
jupyter notebook credit_risk_modeling.ipynb
```

---

## 🔮 Loading the Saved Model for Scoring

```python
import joblib
import pandas as pd

# Load model
model = joblib.load('best_loan_model.pkl')

# Prepare new borrower data (must match 24-feature engineered schema)
new_borrower = pd.DataFrame([{
    'Age': 35, 'Income': 60000, 'LoanAmount': 15000,
    'CreditScore': 650, 'MonthsEmployed': 36,
    'NumCreditLines': 3, 'InterestRate': 8.5,
    'LoanTerm': 36, 'DTIRatio': 0.3,
    'HasMortgage': 0, 'HasDependents': 1, 'HasCoSigner': 0,
    # ... all 24 engineered features
}])

# Predict default probability
default_prob = model.predict_proba(new_borrower)[:, 1]
print(f"Default Probability: {default_prob[0]:.2%}")
```

---

## 📦 Dataset

**Loan Default Dataset — nikhil1e9**
- Source: [Kaggle](https://www.kaggle.com/datasets/nikhil1e9/loan-default)
- Records: 255,347 loan applications
- Key columns: Age, Income, LoanAmount, CreditScore, MonthsEmployed, DTIRatio, EmploymentType, LoanPurpose, Default

---

## ⚠️ Limitations & Next Steps

| Limitation | Recommended Improvement |
|---|---|
| Class imbalance not addressed for GBM | Apply SMOTE or class_weight via `scale_pos_weight` in XGBoost |
| No threshold tuning | Tune decision threshold (e.g. 0.3 instead of 0.5) to improve recall on defaulters |
| No feature importance analysis | Add SHAP values to explain which features drive default risk per borrower |
| No hyperparameter tuning | Apply GridSearchCV or Optuna on GBM for better AUC |
| Single dataset | Validate on out-of-time or out-of-sample data for generalizability |
