# Sales Effectiveness Optimization using Machine Learning
## Lead Quality Prediction — FicZon Inc

---

## Project Details

| Field | Detail |
|---|---|
| Project Ref | PM-PR-0019 |
| Client | FicZon Inc |
| Category | Product Sales |
| Task Type | Binary Classification |
| Best Model | Logistic Regression |
| Primary Metric | Recall — High Potential Leads |

---

## Problem Statement

FicZon Inc, an IT solutions provider, was relying entirely on manual lead classification where sales agents decided which leads to pursue based on personal experience and judgment. This approach was reactive, inconsistent across the team, and was directly causing missed revenue as high-potential leads were either ignored or engaged too late.

The objective was to build a real-time, automated lead quality prediction system that classifies every incoming lead as **High Potential** or **Low Potential** before any agent engagement — shifting the process from reactive to proactive.

---

## Dataset

| Field | Detail |
|---|---|
| Total Records | 7,422 |
| Records After Cleaning | 7,364 |
| Original Features | 9 |
| Engineered Features | 16 |
| Target Classes | High Potential (38.4%) / Low Potential (61.6%) |
| Date Range | April 2018 — November 2018 |

---

## Key EDA Findings

| Factor | Insight |
|---|---|
| Location | Metro city leads convert at 50% vs 19.8% for non-metro — 2.5x higher |
| Delivery Mode | Mode-4 achieves 66.9% conversion, highest across all modes |
| Business Hours | Business-hour leads convert at 39.5% vs 35.6% after hours |
| Sales Agent | Top agent (Sales-Agent-9) converts at 63.4% vs team average of ~38% |
| Contact Info | Leads with mobile numbers have higher follow-up and conversion rate |

---

## Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Logistic Regression** | **69.8%** | **58.9%** | **71.9%** | **64.8%** | **76.7%** |
| SVM | 68.1% | 56.9% | 72.1% | 63.6% | 75.0% |
| Random Forest | 71.3% | 62.4% | 64.7% | 63.5% | 77.8% |
| Gradient Boosting | 73.0% | 67.8% | 57.5% | 62.2% | 80.1% |
| Naive Bayes | 64.1% | 52.4% | 76.1% | 62.1% | 72.9% |
| KNN | 69.9% | 61.6% | 58.3% | 59.9% | 72.8% |
| Decision Tree | 64.6% | 53.2% | 68.2% | 59.8% | 70.4% |

> **Logistic Regression** was selected as the final model based on the best F1-Score (64.8%) with strong Recall of 71.9% on High Potential leads, making it the most balanced and reliable choice for this business problem.

---

## Best Model Performance — Logistic Regression

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| Low Potential | 0.79 | 0.68 | 0.74 | 904 |
| High Potential | 0.59 | 0.72 | 0.65 | 569 |
| **Overall Accuracy** | | | **0.70** | **1473** |

---

## Business Impact

| Impact Area | Monthly | Annual |
|---|---|---|
| True Positives (Correct High Potential) | 409 leads | — |
| False Negatives (Missed Opportunities) | 160 leads | — |
| Time Saved | 924 hours | — |
| Cost Saved | $46,200 | — |
| Additional Revenue | $470,000 | — |
| **Total Impact** | **$516,200** | **$6,194,400** |

---

## Project Structure

```
PM-PR-0019/
├── data.csv                        # Raw lead data
├── PM-PR-0019.ipynb                # Main notebook
├── ficzon_best_model.pkl           # Trained Logistic Regression model
├── ficzon_scaler.pkl               # StandardScaler
├── ficzon_label_encoders.pkl       # Label encoders for categorical features
├── ficzon_feature_metadata.pkl     # Feature config and performance metadata
└── README.md
```

---

## How to Run

```python
import joblib

# Load artifacts
model    = joblib.load('ficzon_best_model.pkl')
scaler   = joblib.load('ficzon_scaler.pkl')
encoders = joblib.load('ficzon_label_encoders.pkl')
meta     = joblib.load('ficzon_feature_metadata.pkl')

# Predict a new lead
from predict import predict_lead_quality

result = predict_lead_quality({
    'Created':       '15-11-2018 10:30',
    'Product_ID':    '18',
    'Source':        'Website',
    'Mobile':        '9876543210',
    'EMAIL':         'customer@example.com',
    'Sales_Agent':   'Sales-Agent-9',
    'Location':      'Bangalore',
    'Delivery_Mode': 'Mode-1'
})

print(result)
# Output: {'Prediction': 'High Potential', 'Confidence (%)': 82.98}
```

---

## Requirements

```
pandas
numpy
scikit-learn
matplotlib
seaborn
joblib
mysql-connector-python
```

---

*Project PM-PR-0019 | FicZon Inc | Data Science Team*
