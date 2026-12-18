import pandas as pd 
import numpy as np
from pathlib import Path
import joblib
import json

from sklearn.metrics import (precision_score,recall_score,f1_score,accuracy_score,
                             r2_score,roc_auc_score,root_mean_squared_error,
                             mean_absolute_error,average_precision_score,confusion_matrix)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT/"data"
MODEL_DIR = ROOT/"models"


train = pd.read_csv(DATA_DIR/"train.csv")
test = pd.read_csv(DATA_DIR/"test.csv")

eta_pipeline = joblib.load(MODEL_DIR/"eta_pipeline.joblib")
cancel_pipeline = joblib.load(MODEL_DIR/"cancel_pipeline.joblib")

with open(MODEL_DIR/"cancel_threshold.json","r") as file:
    threshold_config = json.load(file)

threshold = float(threshold_config["threshold"])


fn_cost = float(threshold_config["false_negative_cost_inr"])

fp_cost = float(threshold_config["false_positive_cost_inr"])

eta_columns = list(eta_pipeline.feature_names_in_)

cancel_columns = list(eta_pipeline.feature_names_in_)

X_eta = test[eta_columns].copy()

X_cancel = test[cancel_columns].copy()

y_eta = test["delivery_time_min"].to_numpy()

y_cancel = test["cancelled"].astype(int).to_numpy()

eta_predictions = eta_pipeline.predict(X_eta)

positive_index = list(
    cancel_pipeline.classes_
).index(1)

cancel_probabilities = (
    cancel_pipeline.predict_proba(X_cancel)
    [:, positive_index]
)

cancel_predictions = (
    cancel_probabilities >= threshold
).astype(int)

assert len(eta_predictions) == len(test)

assert len(cancel_predictions) == len(test)

assert np.isfinite(eta_predictions).all()

assert np.isfinite(cancel_probabilities).all()


# --------------------------------------------------
# 5. Display model metadata
# --------------------------------------------------

print("=" * 70)

print("TASK 6(iii) - MODEL CARD EVALUATION")

print("=" * 70)

print(f"\nTraining orders: {len(train)}")

print(f"Test orders: {len(test)}")

print(
    f"ETA model: "
    f"{type(eta_pipeline.named_steps['model']).__name__}"
)

print(
    f"Cancellation model: "
    f"{type(cancel_pipeline.named_steps['model']).__name__}"
)

print(f"Cancellation threshold: {threshold}")

print(
    f"Training cancellation rate: "
    f"{train['cancelled'].mean():.6f}"
)

print(
    f"Test cancellation rate: "
    f"{test['cancelled'].mean():.6f}"
)


# --------------------------------------------------
# 6. ETA overall evaluation
# --------------------------------------------------

baseline_mean = train[
    "delivery_time_min"
].mean()

baseline_predictions = np.full(
    len(test),
    baseline_mean
)

baseline_rmse = root_mean_squared_error(
    y_eta,
    baseline_predictions
)

eta_rmse = root_mean_squared_error(
    y_eta,
    eta_predictions
)

eta_mae = mean_absolute_error(
    y_eta,
    eta_predictions
)

eta_r2 = r2_score(
    y_eta,
    eta_predictions
)

mean_error = np.mean(
    eta_predictions - y_eta
)

improvement = (
    (baseline_rmse - eta_rmse)
    / baseline_rmse
) * 100

print("\nETA MODEL - OVERALL TEST METRICS")

print(f"Baseline mean: {baseline_mean:.6f}")

print(f"Baseline RMSE: {baseline_rmse:.6f}")

print(f"Model RMSE: {eta_rmse:.6f}")

print(f"Model MAE: {eta_mae:.6f}")

print(f"Model R2: {eta_r2:.6f}")

print(f"Mean prediction error: {mean_error:.6f}")

print(f"RMSE improvement: {improvement:.4f}%")


# --------------------------------------------------
# 7. ETA segment evaluation dataset
# --------------------------------------------------

eta_results = pd.DataFrame({

    "city": test["city"],

    "weather": test["weather"].fillna("missing"),

    "actual": y_eta,

    "predicted": eta_predictions

})

# Use the fitted feature engineering step
# to obtain the original distance-band definition.

engineered_eta = (
    eta_pipeline.named_steps["features"]
    .transform(X_eta.copy())
)

eta_results["distance_band"] = (
    engineered_eta["distance_band"]
    .astype("object")
    .fillna("missing")
    .to_numpy()
)


# --------------------------------------------------
# 8. Calculate ETA metrics by segment
# --------------------------------------------------

def eta_segment_metrics(results, segment_column):

    rows = []

    for segment, group in results.groupby(
        segment_column
    ):

        actual = group["actual"]

        predicted = group["predicted"]

        rows.append({

            segment_column: segment,

            "orders": len(group),

            "RMSE": root_mean_squared_error(
                actual,
                predicted
            ),

            "MAE": mean_absolute_error(
                actual,
                predicted
            ),

            "mean_error": (
                predicted - actual
            ).mean()

        })

    table = pd.DataFrame(rows)

    assert table["orders"].sum() == len(results)

    return table


for segment in [
    "city",
    "weather",
    "distance_band"
]:

    print(f"\nETA MODEL - METRICS BY {segment.upper()}")

    table = eta_segment_metrics(
        eta_results,
        segment
    )

    print(
        table.to_markdown(
            index=False,
            floatfmt=".4f"
        )
    )


# --------------------------------------------------
# 9. Cancellation overall metrics
# --------------------------------------------------

tn, fp, fn, tp = confusion_matrix(
    y_cancel,
    cancel_predictions,
    labels=[0, 1]
).ravel()

pr_auc = average_precision_score(
    y_cancel,
    cancel_probabilities
)

roc_auc = roc_auc_score(
    y_cancel,
    cancel_probabilities
)

precision = precision_score(
    y_cancel,
    cancel_predictions,
    zero_division=0
)

recall = recall_score(
    y_cancel,
    cancel_predictions,
    zero_division=0
)

f1 = f1_score(
    y_cancel,
    cancel_predictions,
    zero_division=0
)

total_cost = (
    fn * fn_cost +
    fp * fp_cost
)

cost_per_1000 = (
    total_cost / len(test)
) * 1000

print("\nCANCELLATION MODEL - OVERALL TEST METRICS")
print(f"PR-AUC (Average Precision): {pr_auc:.6f}")
print(f"ROC-AUC: {roc_auc:.6f}")
print(f"Precision: {precision:.6f}")
print(f"Recall: {recall:.6f}")
print(f"F1-score: {f1:.6f}")
print(f"True positives: {tp}")
print(f"False positives: {fp}")
print(f"True negatives: {tn}")
print(f"False negatives: {fn}")
print(f"False-negative cost: INR {fn_cost:.2f}")
print(f"False-positive cost: INR {fp_cost:.2f}")
print(f"Total classification cost: INR {total_cost:.2f}")

print(
    f"Cost per 1000 orders: "
    f"INR {cost_per_1000:.2f}"
)


# --------------------------------------------------
# 10. Cancellation metrics by city
# --------------------------------------------------

cancel_results = pd.DataFrame({

    "city": test["city"],
    "actual": y_cancel,
    "probability": cancel_probabilities,
    "predicted": cancel_predictions

})

city_rows = []

for city, group in cancel_results.groupby("city"):

    actual = group["actual"]

    predicted = group["predicted"]

    probabilities = group["probability"]

    if actual.nunique() == 2:

        city_ap = average_precision_score(
            actual,
            probabilities
        )

        city_roc = roc_auc_score(
            actual,
            probabilities
        )

    else:

        city_ap = np.nan

        city_roc = np.nan

    city_rows.append({

        "city": city,
        "orders": len(group),
        "positives": actual.sum(),
        "PR_AUC": city_ap,
        "ROC_AUC": city_roc,
        "precision": precision_score(
            actual,
            predicted,
            zero_division=np.nan
        ),
        "recall": recall_score(
            actual,
            predicted,
            zero_division=np.nan
        ),

        "F1": f1_score(
            actual,
            predicted,
            zero_division=np.nan
        )

    })

city_table = pd.DataFrame(city_rows)

assert city_table["orders"].sum() == len(test)

print("\nCANCELLATION MODEL - METRICS BY CITY")

print(
    city_table.to_markdown(
        index=False,
        floatfmt=".4f"
    )
)


# --------------------------------------------------
# 11. Final verification
# --------------------------------------------------

assert len(train) == 9568

assert len(test) == 2392

assert tp + fp + tn + fn == len(test)

assert set(city_table["city"]) == {
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai",
    "Pune"
}

print("\nAll model card evaluation checks PASSED.")
print("\nMODEL CARD METRICS EXTRACTION COMPLETED")
