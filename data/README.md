# Dataset Documentation

## Dataset
Bank Marketing - bank-full.csv

## Source
UCI Machine Learning Repository:
https://archive.ics.uci.edu/dataset/222/bank+marketing

## Licence
CC BY 4.0

## Download Date
2026-11-26

## Original Dataset
File: bank-full.csv
Location: data/raw/bank_data/bank-full.csv
Size: 4,610,348 bytes
Rows: 45,211
Columns: 17
Delimiter: semicolon (;)

## MD5 Hash
E6B0CA77F3F200EC5428E04DD104DA53

## Target
y:
- yes: subscribed
- no: did not subscribe

## Class Distribution
- no: 39,922 (88.30%)
- yes: 5,289 (11.70%)

## Initial Data Audit
- Missing cells: 0
- Exact duplicate rows: 0
- Unknown categorical values are present.
- Negative bank balances are present.
- Extreme numerical values require investigation.

## Point-in-Time Feature Selection
Selected:
age, job, marital, education, default, balance, housing, loan

Excluded:
contact, day, month, duration, campaign, pdays,
previous, poutcome

The excluded fields contain contact, campaign or outcome
information that cannot safely be assumed available at the
proposed pre-campaign prediction point.

## Reproducibility
The original ZIP archive and extracted CSV are retained.
The MD5 hash identifies the exact CSV used for this project.
