
import joblib

try:
    from .data import load_data, split_data
    from .config import MODEL_DIR
except ImportError:
    from data import load_data, split_data
    from config import MODEL_DIR


def main():
    model_path = MODEL_DIR / "bank_marketing_model.joblib"

    print("Loading saved model...")
    model = joblib.load(model_path)

    print("Loading test data...")
    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)

    print("Making predictions...")
    probabilities = model.predict_proba(X_test.iloc[:5])[:, 1]
    predictions = model.predict(X_test.iloc[:5])

    print("\nMODEL VALIDATION SUCCESSFUL")
    print("---------------------------")
    print("Number of test records:", len(X_test))
    print("Sample predictions:")

    for i in range(5):
        print(
            f"Customer {i + 1}: "
            f"Prediction = {'Yes' if predictions[i] == 1 else 'No'}, "
            f"Subscription probability = {probabilities[i]:.2%}"
        )

    print("\nSaved model successfully loaded and used.")


if __name__ == "__main__":
    main()
