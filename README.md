# Bank Marketing Campaign Prediction

## 1. Project Overview

This project develops a machine learning system that predicts whether a bank customer is likely to subscribe to a term deposit.

The goal is to help a bank's marketing team prioritize customers for phone campaigns by ranking customers according to their predicted subscription probability.

The project uses the UCI Bank Marketing dataset and compares multiple machine learning approaches.

**Selected model:** Random Forest Classifier

**Model version:** 1.0.0

## 2. Business Problem

Banks spend time and resources contacting customers who may not subscribe to a term deposit.

This project aims to help the marketing team prioritize its limited calling capacity.

The proposed approach is to rank customers by predicted subscription probability and prioritize the top 20%.

The model supports marketing decisions; it does not guarantee that a customer will subscribe.

## 3. Dataset

**Source:** UCI Machine Learning Repository – Bank Marketing

https://archive.ics.uci.edu/dataset/222/bank+marketing

- Dataset file: `bank-full.csv`
- Records: 45,211
- Original columns: 17
- Target variable: `y`
- Classes: `yes` and `no`
- License: CC BY 4.0

The target distribution is approximately:
- No subscription: 88.30%
- Subscription: 11.70%

See `data/README.md` for dataset documentation and audit details.

## 4. Data Preparation and Feature Engineering

The dataset was inspected for missing values, duplicates, unusual values, and class imbalance.

The following eight features were selected:

- Age
- Account balance
- Job
- Marital status
- Education
- Credit default
- Housing loan
- Personal loan

The following preprocessing steps are used:

- Median imputation for numeric features.
- Standard scaling for numeric features.
- Most-frequent imputation for categorical features.
- One-hot encoding for categorical features.
- Unknown categories are handled without breaking prediction.

The feature selection follows a conservative point-in-time approach. Call-related and campaign-related fields were excluded because their availability at the prediction decision point could not be established.

## 5. Model Development

The dataset was split into training and testing sets using an 80/20 stratified split.

The project compares:

1. Majority-class baseline.
2. Account-balance rule baseline.
3. Logistic Regression.
4. Random Forest.

Five-fold stratified cross-validation was used for model selection. Hyperparameter tuning was performed within cross-validation.

Average Precision was used as the primary model-selection metric because the target classes are imbalanced.

The held-out test set was used for final evaluation after model selection.

## 6. Final Model Results

The selected model is Random Forest.

| Metric | Result |
|---|---:|
| Average Precision | 0.2739 |
| Accuracy | 0.7652 |
| Precision | 0.2536 |
| Recall | 0.5180 |
| F1-score | 0.3405 |
| Precision@20% | 0.2775 |
| Recall@20% | 0.4745 |

At a calling capacity of 20%, the model identifies approximately 47.45% of all actual subscribers, with a subscription rate of approximately 27.75% among prioritized customers.

These results meet the project's initial Precision@20% target of 0.234 and Recall@20% target of 0.400.

## 7. Project Structure

```text
AppliedML_Project/
│
├── app/
│   ├── __init__.py
│   └── api.py
│
├── data/
│   ├── raw/
│   │   └── bank_data/
│   │       ├── bank-full.csv
│   │       └── bank-names.txt
│   ├── processed/
│   └── README.md
│
├── models/
│   ├── bank_marketing_model.joblib
│   └── metadata.json
│
├── notebooks/
├── reports/
├── tests/
│
├── src/
│   ├── config.py
│   ├── data.py
│   ├── data_audit.py
│   ├── features.py
│   ├── train.py
│   └── validate_model.py
│
├── CHARTER.md
├── Dockerfile
├── MONITORING.md
├── README.md
└── requirements.txt
```

## 8. Installation

Python 3.10 is recommended.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install the required packages:

```powershell
pip install -r requirements.txt
```

## 9. Run the Project

Run the data audit:

```powershell
python src/data_audit.py
```

Train the machine learning models:

```powershell
python src/train.py
```

Validate the saved model:

```powershell
python src/validate_model.py
```

The trained model and metadata are saved in the `models/` folder.

## 10. Run the Prediction API

Start the FastAPI application:

```powershell
python -m uvicorn app.api:app --reload
```

Open the API documentation:

http://127.0.0.1:8000/docs

Available endpoints:

- `GET /` – API information.
- `GET /health` – Health check.
- `POST /predict` – Customer subscription prediction.

The prediction endpoint returns a subscription probability, predicted class, decision threshold, recommendation, and model version.

## 11. Experiment Tracking

MLflow is used to track experiments, model parameters, metrics, and artifacts.

The project records baseline and model experiments.

To view the MLflow interface:

```powershell
mlflow ui
```

Then open:

http://127.0.0.1:5000

## 12. Deployment

A Dockerfile is included to describe how to package and run the API in a Docker container.

Docker execution has not yet been verified in the current development environment.

## 13. Monitoring

`MONITORING.md` contains the proposed monitoring runbook.

It describes data quality checks, data drift, model performance, API reliability, alert conditions, and retraining considerations.

## 14. Limitations and Ethical Considerations

- The dataset is historical and may not represent current customer behaviour.
- The project does not establish causal relationships between customer characteristics and subscription decisions.
- The dataset does not provide sufficient information for a complete temporal validation.
- The model may perform differently across customer groups.
- Fairness and privacy assessments are required before real-world use.
- Predictions should support human decision-making, not automatically exclude customers from campaigns.

This is an educational prototype and is not ready for production deployment.

## 15. Recommendation

The Random Forest model performs better than the tested baselines on the selected ranking metrics.

It is a promising prototype for prioritizing customers under a limited calling capacity. However, further validation using recent campaign data, temporal testing, and fairness assessment is required before practical deployment.

## 16. Author

Applied Machine Learning Project – Bank Marketing Campaign Prediction