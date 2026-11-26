
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

try:
    from .config import (
        DATA_PATH,
        FEATURES,
        TARGET,
        RANDOM_STATE,
        CV_FOLDS,
        CALLING_CAPACITY,
        MODEL_DIR,
        EXPERIMENT_NAME,
        MODEL_VERSION
    )
    from .data import load_data, split_data
    from .features import create_preprocessor
except ImportError:
    from config import (
        DATA_PATH,
        FEATURES,
        TARGET,
        RANDOM_STATE,
        CV_FOLDS,
        CALLING_CAPACITY,
        MODEL_DIR,
        EXPERIMENT_NAME,
        MODEL_VERSION
    )
    from data import load_data, split_data
    from features import create_preprocessor


def get_git_commit():
    """Return the current Git commit, if Git is initialized."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True
        ).strip()
    except Exception:
        return "not_initialized"


def calculate_metrics(y_true, scores, threshold=0.5):
    """Calculate classification and top-capacity ranking metrics."""
    predictions = (scores >= threshold).astype(int)

    total = len(y_true)
    top_count = max(1, math.ceil(CALLING_CAPACITY * total))

    top_indices = np.argsort(-scores)[:top_count]
    actual_positive = int(np.sum(np.asarray(y_true)[top_indices]))
    total_positive = int(np.sum(y_true))

    return {
        "average_precision": float(average_precision_score(y_true, scores)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "precision_at_20": float(actual_positive / top_count),
        "recall_at_20": float(actual_positive / total_positive)
    }


def log_common_information():
    """Log dataset and reproducibility information to MLflow."""
    data_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()

    mlflow.log_param("dataset_file", DATA_PATH.name)
    mlflow.log_param("dataset_sha256", data_hash)
    mlflow.log_param("feature_count", len(FEATURES))
    mlflow.log_param("random_state", RANDOM_STATE)
    mlflow.log_param("test_size", 0.20)
    mlflow.log_param("cv_folds", CV_FOLDS)
    mlflow.log_param("calling_capacity", CALLING_CAPACITY)
    mlflow.log_param("git_commit", get_git_commit())

    return data_hash


def main():
    print("\nLoading dataset...")
    df = load_data()

    X_train, X_test, y_train, y_test = split_data(df)

    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Training subscription rate:", round(y_train.mean() * 100, 2), "%")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT_NAME)

    cv = StratifiedKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # --------------------------------------------------
    # 1. CONSTANT BASELINE
    # --------------------------------------------------
    print("\nRecording constant baseline...")

    majority_score = float(y_train.mean())
    constant_scores = np.full(len(y_test), majority_score)

    with mlflow.start_run(run_name="Baseline_Majority_Class") as run:
        constant_run_id = run.info.run_id

        mlflow.set_tag("model_type", "baseline")
        mlflow.set_tag("baseline_type", "majority_class")
        log_common_information()

        mlflow.log_param("prediction", "always_no")
        mlflow.log_metric("training_positive_rate", majority_score)

    # --------------------------------------------------
    # 2. SIMPLE RULE BASELINE
    # --------------------------------------------------
    print("Recording balance rule baseline...")

    rule_scores = X_test["balance"].to_numpy(dtype=float)

    with mlflow.start_run(run_name="Baseline_Balance_Rule") as run:
        rule_run_id = run.info.run_id

        mlflow.set_tag("model_type", "baseline")
        mlflow.set_tag("baseline_type", "higher_balance_ranked_first")
        log_common_information()

        mlflow.log_param("rule", "rank_customers_by_balance_descending")

    # --------------------------------------------------
    # 3. LOGISTIC REGRESSION
    # --------------------------------------------------
    print("\nTraining Logistic Regression with cross-validation...")

    logistic_pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE
        ))
    ])

    logistic_search = GridSearchCV(
        estimator=logistic_pipeline,
        param_grid={
            "classifier__C": [0.1, 1.0, 10.0]
        },
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
        return_train_score=True
    )

    with mlflow.start_run(run_name="Logistic_Regression_Tuning") as run:
        logistic_run_id = run.info.run_id

        mlflow.set_tag("model_type", "LogisticRegression")
        log_common_information()

        logistic_search.fit(X_train, y_train)

        mlflow.log_params({
            "best_C": logistic_search.best_params_["classifier__C"],
            "class_weight": "balanced",
            "max_iter": 1000
        })

        mlflow.log_metric("best_cv_average_precision", logistic_search.best_score_)

        best_index = logistic_search.best_index_
        logistic_fold_scores = [
            logistic_search.cv_results_[f"split{i}_test_score"][best_index]
            for i in range(CV_FOLDS)
        ]

        mlflow.log_metric("cv_fold_mean", float(np.mean(logistic_fold_scores)))
        mlflow.log_metric("cv_fold_std", float(np.std(logistic_fold_scores)))

        for fold_number, fold_score in enumerate(logistic_fold_scores, start=1):
            mlflow.log_metric(f"cv_fold_{fold_number}_average_precision", float(fold_score))

    # --------------------------------------------------
    # 4. RANDOM FOREST
    # --------------------------------------------------
    print("\nTraining Random Forest with cross-validation...")

    forest_pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

    forest_search = GridSearchCV(
        estimator=forest_pipeline,
        param_grid={
            "classifier__max_depth": [10, 16],
            "classifier__min_samples_leaf": [5, 10]
        },
        scoring="average_precision",
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=True
    )

    with mlflow.start_run(run_name="Random_Forest_Tuning") as run:
        forest_run_id = run.info.run_id

        mlflow.set_tag("model_type", "RandomForest")
        log_common_information()

        forest_search.fit(X_train, y_train)

        mlflow.log_params({
            "best_max_depth": forest_search.best_params_["classifier__max_depth"],
            "best_min_samples_leaf": forest_search.best_params_["classifier__min_samples_leaf"],
            "n_estimators": 100,
            "class_weight": "balanced_subsample"
        })

        mlflow.log_metric("best_cv_average_precision", forest_search.best_score_)

        best_index = forest_search.best_index_
        forest_fold_scores = [
            forest_search.cv_results_[f"split{i}_test_score"][best_index]
            for i in range(CV_FOLDS)
        ]

        mlflow.log_metric("cv_fold_mean", float(np.mean(forest_fold_scores)))
        mlflow.log_metric("cv_fold_std", float(np.std(forest_fold_scores)))

        for fold_number, fold_score in enumerate(forest_fold_scores, start=1):
            mlflow.log_metric(f"cv_fold_{fold_number}_average_precision", float(fold_score))

    # --------------------------------------------------
    # 5. SELECT MODEL USING TRAINING CROSS-VALIDATION
    # --------------------------------------------------
    print("\nSelecting the model using cross-validation results...")

    candidates = [
        ("Logistic Regression", logistic_search, logistic_run_id),
        ("Random Forest", forest_search, forest_run_id)
    ]

    selected_name, selected_search, selected_run_id = max(
        candidates,
        key=lambda item: item[1].best_score_
    )

    final_model = selected_search.best_estimator_

    print("Selected model:", selected_name)
    print("Selected CV average precision:", round(selected_search.best_score_, 4))

    # --------------------------------------------------
    # 6. FINAL HELD-OUT TEST EVALUATION
    # Test set is used only here, after model selection.
    # --------------------------------------------------
    print("\nPerforming final held-out test evaluation...")

    selected_scores = final_model.predict_proba(X_test)[:, 1]

    final_metrics = calculate_metrics(y_test, selected_scores)

    # Evaluate both simple baselines in this same final
    # evaluation stage for a fair comparison.
    constant_metrics = calculate_metrics(y_test, constant_scores)
    rule_metrics = calculate_metrics(y_test, rule_scores)

    print("\nFINAL TEST RESULTS")
    print("------------------------------")

    results = {
        "Majority baseline": constant_metrics,
        "Balance rule baseline": rule_metrics,
        selected_name: final_metrics
    }

    for model_name, metrics in results.items():
        print("\n" + model_name)
        for metric_name, value in metrics.items():
            print(f"{metric_name}: {value:.4f}")

    # --------------------------------------------------
    # 7. LOG FINAL EVALUATION TO MLFLOW
    # --------------------------------------------------
    baseline_runs = [
        (constant_run_id, constant_metrics),
        (rule_run_id, rule_metrics)
    ]

    for run_id, metrics in baseline_runs:
        with mlflow.start_run(run_id=run_id):
            for metric_name, value in metrics.items():
                mlflow.log_metric(f"test_{metric_name}", value)

    with mlflow.start_run(run_id=selected_run_id):
        mlflow.set_tag("final_model", "true")
        mlflow.set_tag("selected_model", selected_name)

        for metric_name, value in final_metrics.items():
            mlflow.log_metric(f"test_{metric_name}", value)

        mlflow.log_metric("selected_cv_average_precision", selected_search.best_score_)

        mlflow.sklearn.log_model(
    final_model,
    artifact_path="final_model",
    serialization_format="pickle"

        )

    # --------------------------------------------------
    # 8. SAVE MODEL AND METADATA
    # --------------------------------------------------
    model_path = MODEL_DIR / "bank_marketing_model.joblib"
    metadata_path = MODEL_DIR / "metadata.json"

    joblib.dump(final_model, model_path)

    data_hash = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()

    metadata = {
        "model_name": selected_name,
        "model_version": MODEL_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": DATA_PATH.name,
        "dataset_sha256": data_hash,
        "features": FEATURES,
        "target": TARGET,
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "calling_capacity": CALLING_CAPACITY,
        "decision_threshold": 0.5,
        "selected_cv_average_precision": float(selected_search.best_score_),
        "test_metrics": final_metrics,
        "mlflow_run_id": selected_run_id,
        "git_commit": get_git_commit(),
        "scikit_learn_version": sklearn.__version__,
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__
    }

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nSaved model:", model_path)
    print("Saved metadata:", metadata_path)

    print("\nTraining completed successfully.")
    print("To view experiment results, run: mlflow ui")


if __name__ == "__main__":
    main()
