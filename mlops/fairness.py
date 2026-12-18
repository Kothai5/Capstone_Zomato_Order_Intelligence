import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
TEST_PATH = ROOT/"data"/"test.csv"
MODEL_PATH = ROOT/"models"/"cancel_pipeline.joblib" 
THRESHOLD_PATH = ROOT/"models"/"cancel_threshold.json"


# --------------------------------------------------
# 2. Load model, threshold and test data
# --------------------------------------------------

def load_resources():

    test = pd.read_csv(TEST_PATH)

    pipeline = joblib.load(MODEL_PATH)

    with open(THRESHOLD_PATH, "r") as file:
        threshold_config = json.load(file)

    threshold = float(threshold_config["threshold"])

    assert 0 <= threshold <= 1

    assert test["cancelled"].notna().all()

    assert set(test["cancelled"].unique()) == {0, 1}

    return test, pipeline, threshold


# --------------------------------------------------
# 3. Generate cancellation predictions
# --------------------------------------------------

def generate_predictions(test, pipeline, threshold):

    # Retrieve original input columns expected
    # by the fitted cancellation pipeline

    feature_columns = list(pipeline.feature_names_in_)

    missing_columns = set(feature_columns) - set(test.columns)

    assert not missing_columns, (
        f"Missing input columns: {missing_columns}"
    )

    X_test = test[feature_columns].copy()

    y_test = test["cancelled"].astype(int)

    # Identify probability column for positive class

    positive_index = list(pipeline.classes_).index(1)

    probabilities = pipeline.predict_proba(
        X_test
    )[:, positive_index]

    # Apply the selected business threshold

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Validate prediction outputs

    assert len(predictions) == len(test)

    assert np.isfinite(probabilities).all()

    assert ((probabilities >= 0) &
            (probabilities <= 1)).all()

    # Create fairness evaluation dataset

    results = pd.DataFrame({
        "city": test["city"],
        "actual": y_test,
        "probability": probabilities,
        "predicted": predictions
    })

    return results


# --------------------------------------------------
# 4. Safe division
# --------------------------------------------------

def safe_divide(numerator, denominator):

    if denominator == 0:
        return np.nan

    return numerator / denominator


# --------------------------------------------------
# 5. Calculate classification metrics
# --------------------------------------------------

def calculate_metrics(group):

    tn, fp, fn, tp = confusion_matrix(
        group["actual"],
        group["predicted"],
        labels=[0, 1]
    ).ravel()

    total = len(group)

    positives = tp + fn

    negatives = tn + fp

    selected = tp + fp

    selection_rate = safe_divide(
        selected, total
    )

    tpr = safe_divide(
        tp, positives
    )

    fpr = safe_divide(
        fp, negatives
    )

    precision = safe_divide(
        tp, selected
    )

    return {
        "orders": total,
        "actual_positives": positives,
        "actual_negatives": negatives,
        "actual_cancel_rate": safe_divide(
            positives, total
        ),
        "flagged_orders": selected,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "selection_rate": selection_rate,
        "TPR": tpr,
        "FPR": fpr,
        "precision": precision
    }


# --------------------------------------------------
# 6. Calculate city-wise fairness metrics
# --------------------------------------------------

def calculate_city_metrics(results):

    city_metrics = []

    for city, group in results.groupby("city"):

        metrics = calculate_metrics(group)

        metrics["city"] = city

        city_metrics.append(metrics)

    fairness_table = pd.DataFrame(city_metrics)

    fairness_table = fairness_table[
        [
            "city",
            "orders",
            "actual_positives",
            "actual_negatives",
            "actual_cancel_rate",
            "flagged_orders",
            "TP",
            "FP",
            "TN",
            "FN",
            "selection_rate",
            "TPR",
            "FPR",
            "precision"
        ]
    ]

    return fairness_table


# --------------------------------------------------
# 7. Calculate group fairness measures
# --------------------------------------------------

def calculate_fairness_measures(fairness_table):

    selection_rates = fairness_table["selection_rate"]

    tpr_values = fairness_table["TPR"]

    # Demographic parity difference

    dp_difference = (
        selection_rates.max() -
        selection_rates.min()
    )

    # Equal opportunity difference
    # Undefined if any city has no actual positives

    if tpr_values.isna().any():

        eo_difference = np.nan

    else:

        eo_difference = (
            tpr_values.max() -
            tpr_values.min()
        )

    # Selection ratio

    selection_ratio = safe_divide(
        selection_rates.min(),
        selection_rates.max()
    )

    return {
        "demographic_parity_difference": dp_difference,
        "equal_opportunity_difference": eo_difference,
        "selection_ratio": selection_ratio
    }


# --------------------------------------------------
# 8. Verify fairness calculations
# --------------------------------------------------

def verify_results(results, fairness_table, measures):

    expected_cities = {
        "Bengaluru",
        "Delhi",
        "Hyderabad",
        "Mumbai",
        "Pune"
    }

    assert set(fairness_table["city"]) == expected_cities

    assert fairness_table["orders"].sum() == len(results)

    assert (
        fairness_table["actual_positives"].sum()
        == results["actual"].sum()
    )

    assert (
        fairness_table["flagged_orders"].sum()
        == results["predicted"].sum()
    )

    # Verify confusion matrix counts

    confusion_totals = (
        fairness_table["TP"] +
        fairness_table["FP"] +
        fairness_table["TN"] +
        fairness_table["FN"]
    )

    assert (
        confusion_totals == fairness_table["orders"]
    ).all()

    # Verify that defined rates are between 0 and 1

    rate_columns = [
        "selection_rate",
        "TPR",
        "FPR",
        "precision"
    ]

    for column in rate_columns:

        values = fairness_table[column].dropna()

        assert values.between(0, 1).all()

    for value in measures.values():

        if not np.isnan(value):
            assert 0 <= value <= 1

    print("\nAll fairness verification checks PASSED.")


# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

def main():

    test, pipeline, threshold = load_resources()

    results = generate_predictions(
        test, pipeline, threshold
    )

    fairness_table = calculate_city_metrics(results)

    measures = calculate_fairness_measures(
        fairness_table
    )

    print("=" * 70)
    print("TASK 6(i) - RESPONSIBLE AI: FAIRNESS ANALYSIS")
    print("=" * 70)

    print(f"\nModel: {type(pipeline.named_steps['model']).__name__}")

    print(f"Classification threshold: {threshold:.2f}")

    print(f"Total test orders: {len(results)}")

    print(f"Actual cancellations: {results['actual'].sum()}")

    print(f"Flagged orders: {results['predicted'].sum()}")

    # City-wise confusion matrix counts

    print("\nCITY-WISE SUPPORT AND CONFUSION COUNTS")

    count_columns = [
        "city",
        "orders",
        "actual_positives",
        "actual_negatives",
        "flagged_orders",
        "TP",
        "FP",
        "TN",
        "FN"
    ]

    print(
        fairness_table[count_columns].to_markdown(
            index=False
        )
    )

    # City-wise fairness metrics

    print("\nCITY-WISE FAIRNESS METRICS")

    metric_columns = [
        "city",
        "actual_cancel_rate",
        "selection_rate",
        "TPR",
        "FPR",
        "precision"
    ]

    print(
        fairness_table[metric_columns].to_markdown(
            index=False,
            floatfmt=".4f"
        )
    )

    # Overall classification metrics

    print("\nOVERALL TEST METRICS")

    overall = calculate_metrics(results)

    for metric in [
        "selection_rate",
        "TPR",
        "FPR",
        "precision"
    ]:

        print(f"{metric}: {overall[metric]:.4f}")

    # Group fairness measures

    print("\nGROUP FAIRNESS MEASURES")

    print(
        "Demographic parity difference: "
        f"{measures['demographic_parity_difference']:.4f}"
    )

    print(
        "Equal opportunity difference: "
        f"{measures['equal_opportunity_difference']:.4f}"
    )

    print(
        "Selection ratio: "
        f"{measures['selection_ratio']:.4f}"
    )

    # Selection ratio screening

    ratio = measures["selection_ratio"]

    if np.isnan(ratio):

        print("Selection ratio status: UNDEFINED")

    elif ratio < 0.80:

        print(
            "Selection ratio status: FLAGGED "
            "(below 0.80)"
        )

    else:

        print(
            "Selection ratio status: NOT FLAGGED "
            "(at least 0.80)"
        )

    # Identify cities with highest and lowest selection rates

    highest = fairness_table.loc[
        fairness_table["selection_rate"].idxmax()
    ]

    lowest = fairness_table.loc[
        fairness_table["selection_rate"].idxmin()
    ]

    print("\nSELECTION RATE COMPARISON")

    print(
        f"Highest: {highest['city']} - "
        f"{highest['selection_rate']:.4f}"
    )

    print(
        f"Lowest: {lowest['city']} - "
        f"{lowest['selection_rate']:.4f}"
    )

    # Small positive sample analysis

    print("\nPOSITIVE SAMPLE SIZE ANALYSIS")

    for _, row in fairness_table.iterrows():

        positives = row["actual_positives"]

        impact = safe_divide(1, positives) * 100

        print(
            f"{row['city']}: "
            f"{positives} actual cancellations; "
            f"one additional true positive changes "
            f"TPR by {impact:.2f} percentage points."
        )

    # Final verification

    verify_results(
        results,
        fairness_table,
        measures
    )

    print("\nTASK 6(i) FAIRNESS CALCULATIONS COMPLETED")


if __name__ == "__main__":

    main()
