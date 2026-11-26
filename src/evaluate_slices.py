
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    precision_score,
    recall_score,
)

try:
    from .config import MODEL_DIR, RANDOM_STATE, TEST_SIZE
    from .data import load_data, split_data
except ImportError:
    from config import MODEL_DIR, RANDOM_STATE, TEST_SIZE
    from data import load_data, split_data


def calculate_slice_metrics(y_true, probabilities):
    """Calculate evaluation metrics for one customer group."""

    predictions = (probabilities >= 0.50).astype(int)

    # Select the highest-scoring 20% within this group.
    top_count = max(1, int(len(y_true) * 0.20))
    top_indices = probabilities.nlargest(top_count).index

    actual_top = y_true.loc[top_indices]

    precision_at_20 = actual_top.mean()
    recall_at_20 = actual_top.sum() / y_true.sum() if y_true.sum() > 0 else 0

    return {
        "customers": len(y_true),
        "actual_subscribers": int(y_true.sum()),
        "subscription_rate": y_true.mean(),
        "average_precision": (
            average_precision_score(y_true, probabilities)
            if y_true.nunique() == 2 else None
        ),
        "accuracy": accuracy_score(y_true, predictions),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "precision_at_20": precision_at_20,
        "recall_at_20": recall_at_20,
    }


def main():
    print("Loading dataset and recreating the test split...")

    df = load_data()
    _, X_test, _, y_test = split_data(df)

    model_path = MODEL_DIR / "bank_marketing_model.joblib"
    model = joblib.load(model_path)

    print("Generating predictions...")
    probabilities = pd.Series(
        model.predict_proba(X_test)[:, 1],
        index=X_test.index,
    )

    # Prepare customer groups.
    age_groups = pd.cut(
        X_test["age"],
        bins=[0, 30, 45, 60, float("inf")],
        labels=["18-30", "31-45", "46-60", "Over 60"],
    )

    slices = {
        "Age": age_groups,
        "Housing Loan": X_test["housing"],
    }

    results = []

    for feature_name, groups in slices.items():
        for group_name in groups.dropna().unique():
            mask = groups == group_name

            group_y = y_test.loc[mask]
            group_probabilities = probabilities.loc[mask]

            metrics = calculate_slice_metrics(
                group_y,
                group_probabilities,
            )

            results.append({
                "feature": feature_name,
                "group": str(group_name),
                **metrics,
            })

    results_df = pd.DataFrame(results)

    reports_dir = Path(__file__).resolve().parent.parent / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    output_path = reports_dir / "slice_analysis.csv"
    results_df.to_csv(output_path, index=False)

    print("\nSLICE ERROR ANALYSIS")
    print("====================")
    print(results_df.round(4).to_string(index=False))

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
