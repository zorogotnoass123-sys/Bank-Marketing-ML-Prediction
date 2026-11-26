
# Model Monitoring Runbook

## 1. Purpose

This document explains how to monitor the Bank Marketing Prediction model after deployment. The purpose is to detect changes in customer data, model performance, and API reliability.

## 2. What to Monitor

### Data Quality
- Check for missing customer values.
- Check that age and balance are within reasonable ranges.
- Check for unexpected job, education, and marital categories.
- Check that all required prediction fields are provided.

### Data Drift
- Monitor changes in age and account balance distributions.
- Monitor changes in job, education, housing, and loan categories.
- Compare incoming customer data with the original training dataset.

### Model Performance
- Monitor Average Precision (PR-AUC).
- Monitor Precision@20% and Recall@20%.
- Compare actual subscription rates with predicted probabilities.
- Evaluate performance when verified campaign outcomes become available.

### API Monitoring
- Monitor API availability and response time.
- Track HTTP 4xx and 5xx errors.
- Check that model predictions are returned successfully.
- Monitor server resource usage.

## 3. Monitoring Schedule

| Frequency | Activity |
|---|---|
| Daily | Check API availability and errors |
| Weekly | Review incoming data quality and drift |
| Monthly | Evaluate model performance when outcomes are available |
| Quarterly | Review model suitability and retraining needs |

## 4. Alert Conditions

Investigate the model when:
- Required input fields are frequently missing or invalid.
- New categorical values appear unexpectedly.
- Data distributions change substantially.
- Precision@20% falls below 0.234.
- Recall@20% falls below 0.400.
- API errors or downtime increase.

These are proposed monitoring thresholds, not validated production service-level objectives.

## 5. Response Actions

1. Investigate the cause of the alert.
2. Check whether incoming data has changed.
3. Verify that the prediction service is operating correctly.
4. Evaluate model performance using newly available labelled outcomes.
5. Retrain and validate the model if performance has degraded.
6. Compare the replacement model against the existing model before deployment.
7. Keep the previous model available for rollback.

## 6. Retraining Policy

Retraining should be considered when:
- Customer behaviour changes significantly.
- Model performance falls below agreed business targets.
- New reliable campaign data becomes available.
- Important changes occur in the bank's marketing process.

A new model must pass data quality checks, cross-validation, and held-out evaluation before replacement.

## 7. Limitations

The original dataset is historical and does not provide a complete production monitoring environment. Real deployment would require current customer data, verified outcomes, privacy controls, fairness assessments, and ongoing validation.

The model is intended as a decision-support tool. It should not automatically reject or exclude customers.
