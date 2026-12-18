import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    root_mean_squared_error,
    average_precision_score
)


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_PATH = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_PATH / "data"
MODELS_DIR = BASE_PATH / "models"

EXPECTED_ETA_FEATURES = 16
EXPECTED_CANCEL_FEATURES = 16

MIN_MINORITY_SHARE = 0.05
MIN_ETA_IMPROVEMENT = 0.30
MIN_PR_AUC_MULTIPLIER = 2.0

INPUT_FEATURES = [
    "customer_id",
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
    "is_value_outlier"
]


# --------------------------------------------------
# Helper function - Print validation result
# --------------------------------------------------

def check_condition(condition, message, failures):

    if condition:
        print(f"PASS: {message}")
    else:
        print(f"FAIL: {message}")
        failures.append(message)


# --------------------------------------------------
# Gate 1 - Data Quality
# --------------------------------------------------

def data_quality_gate(
    train,
    eta_pipeline,
    cancel_pipeline,
    min_minority_share=MIN_MINORITY_SHARE
):

    print("\n" + "=" * 60)
    print("GATE 1 - DATA QUALITY")
    print("=" * 60)

    failures = []

    X_train = train[INPUT_FEATURES].copy()
    y_train = train["cancelled"]

    # Check target contains exactly two valid classes
    valid_target = (
        not y_train.isna().any()
        and set(y_train.unique()) == {0, 1}
    )

    check_condition(
        valid_target,
        "Cancellation target contains both binary classes",
        failures
    )

    # Check minority class proportion
    class_distribution = y_train.value_counts(
        normalize=True
    )

    minority_share = (
        float(class_distribution.min())
        if valid_target else 0.0
    )

    print(f"Minority class share: {minority_share:.4%}")
    print(f"Minimum required: {min_minority_share:.2%}")

    check_condition(
        minority_share >= min_minority_share,
        "Minority class share meets minimum requirement",
        failures
    )

    # Check constant input features
    constant_columns = [
        col for col in X_train.columns
        if X_train[col].nunique(dropna=True) <= 1
    ]

    check_condition(
        len(constant_columns) == 0,
        f"No constant input features: {constant_columns}",
        failures
    )

    # Check both saved preprocessing pipelines
    pipelines = [
        ("ETA", eta_pipeline, EXPECTED_ETA_FEATURES),
        (
            "Cancellation",
            cancel_pipeline,
            EXPECTED_CANCEL_FEATURES
        )
    ]

    for name, pipeline, expected_count in pipelines:

        print(f"\n{name} pipeline preprocessing")

        # Execute feature engineering and preprocessing,
        # without executing the final model.
        transformed = pipeline[:-1].transform(X_train)

        # Convert sparse matrix if necessary
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()

        transformed = np.asarray(
            transformed,
            dtype=float
        )

        missing_count = int(
            np.isnan(transformed).sum()
        )

        actual_count = transformed.shape[1]

        print(f"Transformed shape: {transformed.shape}")
        print(f"Missing values: {missing_count}")
        print(f"Expected feature count: {expected_count}")
        print(f"Actual feature count: {actual_count}")

        check_condition(
            np.isfinite(transformed).all(),
            f"{name}: No missing or infinite values "
            "after preprocessing",
            failures
        )

        check_condition(
            actual_count == expected_count,
            f"{name}: Exact expected feature count",
            failures
        )

        # Retrieve transformed feature names
        feature_names = pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()

        # Identify constant transformed features
        constant_transformed = [
            str(feature_names[i])
            for i in range(actual_count)
            if np.unique(transformed[:, i]).size <= 1
        ]

        check_condition(
            len(constant_transformed) == 0,
            f"{name}: No constant transformed features: "
            f"{constant_transformed}",
            failures
        )

    passed = len(failures) == 0

    print(
        "\nDATA QUALITY GATE:",
        "PASS" if passed else "FAIL"
    )

    return passed, failures


# --------------------------------------------------
# Gate 2 - Model Performance
# --------------------------------------------------

def model_gate(
    train,
    test,
    eta_predictions,
    cancel_probabilities
):

    print("\n" + "=" * 60)
    print("GATE 2 - MODEL PERFORMANCE")
    print("=" * 60)

    failures = []

    y_eta_test = test["delivery_time_min"]
    y_cancel_test = test["cancelled"]

    # Training mean baseline
    baseline_mean = train["delivery_time_min"].mean()

    baseline_predictions = np.full(
        len(y_eta_test),
        baseline_mean
    )

    baseline_rmse = root_mean_squared_error(
        y_eta_test,
        baseline_predictions
    )

    eta_valid = np.isfinite(eta_predictions).all()

    check_condition(
        eta_valid,
        "ETA predictions contain finite values",
        failures
    )

    if eta_valid and baseline_rmse > 0:

        eta_rmse = root_mean_squared_error(
            y_eta_test,
            eta_predictions
        )

        improvement = (
            baseline_rmse - eta_rmse
        ) / baseline_rmse

        print("\nETA Model")
        print(f"Baseline RMSE: {baseline_rmse:.6f}")
        print(f"Model RMSE: {eta_rmse:.6f}")
        print(f"RMSE improvement: {improvement:.4%}")
        print(f"Required improvement: {MIN_ETA_IMPROVEMENT:.0%}")

        check_condition(
            improvement >= MIN_ETA_IMPROVEMENT,
            "ETA RMSE improvement is at least 30%",
            failures
        )

    else:
        failures.append("ETA improvement cannot be evaluated")

    # Cancellation probability validation
    valid_probabilities = (
        np.isfinite(cancel_probabilities).all()
        and np.all(cancel_probabilities >= 0)
        and np.all(cancel_probabilities <= 1)
    )

    check_condition(
        valid_probabilities,
        "Cancellation probabilities are finite "
        "and within [0, 1]",
        failures
    )

    # Cancellation PR-AUC
    if (
        valid_probabilities
        and not y_cancel_test.isna().any()
        and set(y_cancel_test.unique()) == {0, 1}
    ):

        positive_rate = float(y_cancel_test.mean())

        pr_auc = average_precision_score(
            y_cancel_test,
            cancel_probabilities
        )

        required_pr_auc = (
            MIN_PR_AUC_MULTIPLIER * positive_rate
        )

        print("\nCancellation Model")
        print(f"Positive rate: {positive_rate:.6f}")
        print(f"Model PR-AUC (AP): {pr_auc:.6f}")
        print(f"Minimum PR-AUC: {required_pr_auc:.6f}")
        print(f"Baseline multiplier: {pr_auc / positive_rate:.4f}")

        check_condition(
            pr_auc >= required_pr_auc,
            "Cancellation PR-AUC is at least "
            "twice the positive rate",
            failures
        )

    else:
        failures.append(
            "Cancellation PR-AUC cannot be evaluated"
        )

    passed = len(failures) == 0

    print(
        "\nMODEL PERFORMANCE GATE:",
        "PASS" if passed else "FAIL"
    )

    return passed, failures


# --------------------------------------------------
# Gate 3 - Output Validation
# --------------------------------------------------

def output_gate(
    eta_predictions,
    cancel_labels,
    cancel_probabilities,
    threshold
):

    print("\n" + "=" * 60)
    print("GATE 3 - OUTPUT VALIDATION")
    print("=" * 60)

    failures = []

    # ETA must be finite and strictly positive
    valid_eta = (
        np.isfinite(eta_predictions).all()
        and np.all(eta_predictions > 0)
    )

    print(f"Minimum ETA: {eta_predictions.min():.4f}")
    print(f"Maximum ETA: {eta_predictions.max():.4f}")

    check_condition(
        valid_eta,
        "All ETA predictions are positive and finite",
        failures
    )

    # Cancellation labels must be binary
    unique_labels = np.unique(cancel_labels)

    print(f"Cancellation labels: {unique_labels}")
    print(f"Cancellation threshold: {threshold}")

    check_condition(
        np.isin(cancel_labels, [0, 1]).all(),
        "Cancellation labels contain only 0 or 1",
        failures
    )

    # Verify saved threshold is correctly applied
    expected_labels = (
        cancel_probabilities >= threshold
    ).astype(int)

    check_condition(
        np.array_equal(cancel_labels, expected_labels),
        "Cancellation labels follow saved threshold",
        failures
    )

    passed = len(failures) == 0

    print(
        "\nOUTPUT VALIDATION GATE:",
        "PASS" if passed else "FAIL"
    )

    return passed, failures


# --------------------------------------------------
# Main Release Gate Execution
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="ML model release gates"
    )

    parser.add_argument(
        "--simulate-failure",
        action="store_true",
        help="Introduce a constant feature for testing"
    )

    parser.add_argument(
        "--min-minority-share",
        type=float,
        default=MIN_MINORITY_SHARE
    )

    args = parser.parse_args()

    if not 0 < args.min_minority_share <= 0.5:
        parser.error(
            "Minority share must be greater than 0 "
            "and at most 0.5"
        )

    print("=" * 60)
    print("ZOMATO ORDER INTELLIGENCE PLATFORM")
    print("ML MODEL RELEASE GATES")
    print("=" * 60)

    # Load original Part A datasets
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    print(f"Training rows: {len(train)}")
    print(f"Test rows: {len(test)}")

    # Load saved models
    eta_pipeline = joblib.load(
        MODELS_DIR / "eta_pipeline.joblib"
    )

    cancel_pipeline = joblib.load(
        MODELS_DIR / "cancel_pipeline.joblib"
    )

    # Load optimised cancellation threshold
    with open(
        MODELS_DIR / "cancel_threshold.json",
        "r",
        encoding="utf-8"
    ) as f:

        threshold = float(json.load(f)["threshold"])

    if not 0 <= threshold <= 1:
        raise ValueError("Invalid cancellation threshold")

    # Create a copy to avoid modifying original data
    gate_train = train.copy()

    # Deliberately introduce a data quality failure
    if args.simulate_failure:

        print("\nFAILURE SIMULATION ENABLED")
        print("Setting distance_km to a constant value")

        gate_train["distance_km"] = 5.0

    # Gate 1
    quality_passed, quality_failures = data_quality_gate(
        gate_train,
        eta_pipeline,
        cancel_pipeline,
        args.min_minority_share
    )

    # Stop release if data quality fails
    if not quality_passed:

        print("\nRELEASE BLOCKED")

        for reason in quality_failures:
            print(f"Reason: {reason}")

        print("Exit status: 1")

        return 1

    # Generate predictions on untouched test data
    X_test = test[INPUT_FEATURES].copy()

    eta_predictions = np.asarray(
        eta_pipeline.predict(X_test)
    )

    positive_index = list(
        cancel_pipeline.classes_
    ).index(1)

    cancel_probabilities = cancel_pipeline.predict_proba(
        X_test
    )[:, positive_index]

    cancel_labels = (
        cancel_probabilities >= threshold
    ).astype(int)

    # Gate 2
    model_passed, model_failures = model_gate(
        train,
        test,
        eta_predictions,
        cancel_probabilities
    )

    # Gate 3
    output_passed, output_failures = output_gate(
        eta_predictions,
        cancel_labels,
        cancel_probabilities,
        threshold
    )

    # Final release decision
    print("\n" + "=" * 60)
    print("FINAL RELEASE DECISION")
    print("=" * 60)

    results = {
        "Data Quality Gate": quality_passed,
        "Model Performance Gate": model_passed,
        "Output Validation Gate": output_passed
    }

    for gate_name, passed in results.items():

        print(
            f"{gate_name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    if all(results.values()):

        print("\nRELEASE APPROVED")
        print("Exit status: 0")

        return 0

    print("\nRELEASE BLOCKED")

    for reason in model_failures + output_failures:
        print(f"Reason: {reason}")

    print("Exit status: 1")

    return 1


if __name__ == "__main__":

    try:
        sys.exit(main())

    except Exception as exc:
        print(f"\nRELEASE BLOCKED: {exc}")
        sys.exit(1)


        