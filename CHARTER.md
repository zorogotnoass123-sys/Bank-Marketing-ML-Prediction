# Project Charter: Bank Marketing Prediction

## 1. Business Problem
Banks spend resources contacting customers to promote term deposits.
Many customers do not subscribe. The objective is to prioritise
customers who are more likely to subscribe.

## 2. Decision Changed
Before an outbound marketing campaign, the marketing team decides
which customers should receive priority for contact.

## 3. Decision Owner
Bank marketing manager.

## 4. Action
Rank eligible customers by predicted subscription probability.
The team can prioritise the highest-ranked 20% of customers,
assuming a limited calling capacity.

## 5. ML Task
Supervised binary classification.

## 6. Target
Dataset column: y.
yes = customer subscribed.
no = customer did not subscribe.

## 7. Unit of Prediction
One historical customer record, scored before a proposed
marketing contact. This is a retrospective prototype.

## 8. Prediction-Time Features
age, job, marital, education, default, balance, housing, loan.

Post-contact and campaign-related fields are excluded because
their availability at the proposed decision point cannot be
established reliably from this dataset.

## 9. Baselines
- Constant: predict no for every customer.
- Rule: rank customers by bank balance.
- Random selection: expected recall of approximately 20%
  when selecting 20% of customers.
- Simple model: Logistic Regression.

## 10. Success Criteria
At a calling capacity of 20% of eligible customers:
- Target recall@20% >= 0.40 on held-out test data.
- Target precision@20% >= 0.234.
- Compare against the balance-ranking rule.
- Report PR-AUC and cross-validation fold variation.

These are pre-modelling project targets, not guaranteed results.

## 11. Business Criterion
At least 40% of all subscribers should be found within
the top 20% of customers selected for contact.

## 12. Guardrails
- No features written after the decision point.
- Report performance across meaningful customer groups.
- Do not use predictions as an automatic rejection of customers.
- Check model errors and data quality before any real deployment.

## 13. Kill Criteria
Do not recommend deployment if:
- The model does not outperform the measured rule baseline.
- The success criterion is not achieved.
- Leakage is discovered.
- Performance is materially unreliable across customer groups.

## 14. Known Risks
- Historical data may not represent current customers.
- Unknown categorical values exist.
- The dataset does not establish complete feature timestamps.
- Campaign outcomes may be affected by historical marketing policies.
- A retrospective association does not prove that targeting
  customers will cause more subscriptions.

## 15. Recommendation
This is an educational decision-support prototype.
Real-world deployment would require current point-in-time data,
prospective validation, fairness checks and a controlled pilot.
