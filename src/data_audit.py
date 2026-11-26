import pandas as pd

df = pd.read_csv("data/raw/bank_data/bank-full.csv", sep=";")

print("=" * 50)
print("BANK MARKETING DATA AUDIT")
print("=" * 50)

print("\n1. DATASET SHAPE")
print(df.shape)

print("\n2. COLUMN NAMES")
print(df.columns.tolist())

print("\n3. DATA TYPES")
print(df.dtypes)

print("\n4. MISSING VALUES")
print(df.isnull().sum())

print("\n5. DUPLICATE ROWS")
print(df.duplicated().sum())

print("\n6. TARGET DISTRIBUTION")
print(df["y"].value_counts(normalize=True) * 100)

print("\n7. NUMERICAL SUMMARY")
print(df.describe())

print("\n8. CATEGORICAL SUMMARY")
print(df.describe(include="object"))

print("\n9. UNIQUE VALUES")
for col in df.columns:
    print(col, ":", df[col].nunique())

print("\n10. POSSIBLE DATA LEAKAGE")
print("duration:", df["duration"].describe())

print("\nAUDIT COMPLETED")
