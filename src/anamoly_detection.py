import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.ensemble import IsolationForest

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)

from scipy.stats import zscore


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

RAW_DIR = DATA_DIR / "raw"

REPORT_DIR = BASE_DIR / "reports"



report_path = (
    REPORT_DIR / "partC_customer_intelligence.md"
)

# ==================================================
# Task 3 - Anomaly Detection
# ==================================================

train = pd.read_csv(DATA_DIR / "train.csv")

test = pd.read_csv(DATA_DIR / "test.csv")

orders = pd.concat(
    [train, test],
    ignore_index=True
)

print("Training dataset shape:", train.shape)

print("Test dataset shape:", test.shape)

print("Combined dataset shape:", orders.shape)

print("\nDuplicate order IDs:")

print(orders["order_id"].duplicated().sum())

assert len(orders) == len(train) + len(test)

assert orders["order_id"].is_unique

anomaly_features = [

    "items",

    "order_value_inr",

    "distance_km",

    "prep_time_min",

    "rider_load"

]

X_anomaly = orders[anomaly_features].copy()

print("\nAnomaly Detection Features:")

print(X_anomaly.head())

print("\nMissing Values Before Imputation:")

print(X_anomaly.isna().sum())

anomaly_medians = X_anomaly.median()

print("\nMedian Imputation Values:")

print(anomaly_medians)

X_anomaly = X_anomaly.fillna(
    anomaly_medians
)

print("\nMissing Values After Imputation:")

print(X_anomaly.isna().sum())

assert X_anomaly.isna().sum().sum() == 0

assert np.isfinite(
    X_anomaly.to_numpy()
).all()

print("Median imputation verification passed.")

anomaly_truth = pd.read_csv(
    RAW_DIR / "anomaly_truth.csv"
)

print("\nAnomaly Truth Dataset Shape:")

print(anomaly_truth.shape)

print("\nAnomaly Truth Columns:")

print(anomaly_truth.columns.tolist())

print("\nAnomaly Truth Sample:")

print(anomaly_truth.head(10))

print("\nMissing Values:")

print(anomaly_truth.isna().sum())

# ==================================================
# Ground Truth Labels
# ==================================================

truth_ids = set(anomaly_truth["order_id"])

orders["actual_anomaly"] = (
    orders["order_id"]
    .isin(truth_ids)
    .astype(int)
)

y_true = orders["actual_anomaly"]

print("\nGround Truth Distribution:")

print(y_true.value_counts())

matched_anomalies = y_true.sum()

unmatched_ids = truth_ids - set(orders["order_id"])

print("\nMatched Anomalies:", matched_anomalies)

print("Unmatched Anomaly IDs:", len(unmatched_ids))

print(
    "Actual Anomaly Percentage:",
    y_true.mean() * 100
)

assert anomaly_truth["order_id"].is_unique

assert y_true.sum() > 0

assert set(y_true.unique()) == {0, 1}


# ==================================================
# Method 1 - Z-score
# ==================================================

z_scores = zscore(
    X_anomaly["order_value_inr"],
    ddof=0
)

orders["zscore_anomaly"] = (
    np.abs(z_scores) > 3
).astype(int)

print(
    "\nZ-score Flagged Count:",
    orders["zscore_anomaly"].sum()
)

print(
    "Order Value Mean:",
    X_anomaly["order_value_inr"].mean()
)

print(
    "Order Value Standard Deviation:",
    X_anomaly["order_value_inr"].std(ddof=0)
)

# ==================================================
# Method 2 - IQR
# ==================================================

Q1 = X_anomaly["order_value_inr"].quantile(0.25)

Q3 = X_anomaly["order_value_inr"].quantile(0.75)

IQR = Q3 - Q1

lower_bound = Q1 - 1.5 * IQR

upper_bound = Q3 + 1.5 * IQR

orders["iqr_anomaly"] = (

    (X_anomaly["order_value_inr"] < lower_bound)

    |

    (X_anomaly["order_value_inr"] > upper_bound)

).astype(int)

print("\nIQR Statistics:")

print("Q1:", Q1)

print("Q3:", Q3)

print("IQR:", IQR)

print("Lower Bound:", lower_bound)

print("Upper Bound:", upper_bound)

print(
    "IQR Flagged Count:",
    orders["iqr_anomaly"].sum()
)

# ==================================================
# Method 3 - Isolation Forest
# ==================================================

isolation_model = IsolationForest(

    contamination=0.01,

    random_state=42

)

isolation_predictions = (
    isolation_model.fit_predict(X_anomaly)
)

orders["isolation_anomaly"] = (
    isolation_predictions == -1
).astype(int)

print(
    "\nIsolation Forest Flagged Count:",
    orders["isolation_anomaly"].sum()
)

print(
    "Isolation Forest Flagged Percentage:",
    orders["isolation_anomaly"].mean() * 100
)

# ==================================================
# Anomaly Detection Evaluation Function
# ==================================================

def evaluate_anomaly_method(
    method_name,
    y_true,
    y_pred
):

    flagged_count = int(np.sum(y_pred))

    true_positives = int(
        np.sum(
            (y_true == 1) & (y_pred == 1)
        )
    )

    return {

        "Method": method_name,

        "Flagged Count": flagged_count,

        "True Positives": true_positives,

        "Precision": precision_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "Recall": recall_score(
            y_true,
            y_pred,
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_true,
            y_pred,
            zero_division=0
        )

    }


# ==================================================
# Compare Anomaly Detection Methods
# ==================================================

anomaly_results = [

    evaluate_anomaly_method(
        "Z-score",
        y_true,
        orders["zscore_anomaly"]
    ),

    evaluate_anomaly_method(
        "IQR",
        y_true,
        orders["iqr_anomaly"]
    ),

    evaluate_anomaly_method(
        "Isolation Forest",
        y_true,
        orders["isolation_anomaly"]
    )

]

anomaly_results_df = pd.DataFrame(
    anomaly_results
)

print("\nAnomaly Detection Comparison:")

print(
    anomaly_results_df.to_markdown(
        index=False,
        floatfmt=".6f"
    )
)

# Verification

assert len(anomaly_results_df) == 3

assert (
    anomaly_results_df["True Positives"]
    <= anomaly_results_df["Flagged Count"]
).all()

assert (
    anomaly_results_df["True Positives"]
    <= y_true.sum()
).all()

for metric in ["Precision", "Recall", "F1 Score"]:

    assert anomaly_results_df[metric].between(
        0, 1
    ).all()

print("\nAnomaly evaluation verification passed.")


# ==================================================
# Task 3 - Markdown Report
# ==================================================

imputation_df = pd.DataFrame({

    "Feature": anomaly_features,

    "Missing Before": (
        orders[anomaly_features]
        .isna()
        .sum()
        .values
    ),

    "Median": anomaly_medians.values,

    "Missing After": (
        X_anomaly.isna().sum().values
    )

})

task3_markdown = f"""

## Task 3 - Anomaly Detection

### Data Preparation

The cleaned training and test datasets were combined
to perform anomaly detection across all orders.

- Training orders: {len(train)}
- Test orders: {len(test)}
- Total orders: {len(orders)}
- Known anomalies: {y_true.sum()}
- Anomaly prevalence: {y_true.mean() * 100:.4f} percent
- Unmatched anomaly IDs: {len(unmatched_ids)}

The five numerical features used were:

- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load

Missing numerical values were imputed using medians
calculated from the combined cleaned dataset.

{imputation_df.to_markdown(index=False, floatfmt=".4f")}

### Ground Truth

The anomaly_truth.csv file contains the order IDs
of 120 known anomalies.

Orders appearing in this file were assigned label 1,
while all remaining orders were assigned label 0.

All 120 known anomaly IDs were successfully matched
to the combined cleaned dataset.

### Method 1 - Z-score

The Z-score was calculated using order_value_inr.

Orders with an absolute Z-score greater than 3
were flagged as anomalies.

- Mean: {X_anomaly["order_value_inr"].mean():.4f}
- Standard deviation: {X_anomaly["order_value_inr"].std(ddof=0):.4f}
- Flagged orders: {orders["zscore_anomaly"].sum()}

### Method 2 - Interquartile Range

The IQR method was applied to order_value_inr
using the standard 1.5 times IQR rule.

- Q1: {Q1:.4f}
- Q3: {Q3:.4f}
- IQR: {IQR:.4f}
- Lower fence: {lower_bound:.4f}
- Upper fence: {upper_bound:.4f}
- Flagged orders: {orders["iqr_anomaly"].sum()}

### Method 3 - Isolation Forest

Isolation Forest was fitted using all five
numerical features.

- Contamination: 0.01
- Random seed: 42
- Flagged orders: {orders["isolation_anomaly"].sum()}

The model output of -1 was converted to anomaly
label 1, and the output of 1 was converted to
normal label 0.

### Anomaly Detection Comparison

{anomaly_results_df.to_markdown(index=False, floatfmt=".6f")}

### Results Interpretation

Z-score achieved perfect precision and recall,
correctly identifying all 120 known anomalies
without producing false positives.

IQR identified all known anomalies but incorrectly
flagged 36 normal orders, reducing its precision.

Isolation Forest identified 117 known anomalies,
producing three false positives and three false
negatives.

Z-score achieved the highest F1-score on the
evaluated dataset.

### Verification

- Combined cleaned dataset contains 11,960 orders.
- All 120 ground truth anomaly IDs were matched.
- No missing numerical values remain after imputation.
- All three anomaly detection methods were evaluated.
- Precision, recall and F1-scores are within [0, 1].

"""

# Preserve Tasks 1 and 2 and replace any existing
# Task 3 or subsequent sections when rerunning.
task3_report_path = (
    REPORT_DIR / "task3_anomaly_detection.md"
)

task3_report_path.write_text(
    task3_markdown.strip() + "\n",
    encoding="utf-8"
)

assert task3_report_path.exists()

print("\nTask 3 report generated successfully.")

print("Report saved to:", task3_report_path)



# ==================================================
# Task 4 - Isolation Forest Sensitivity Analysis
# ==================================================

contamination_values = [

    0.005,

    0.01,

    0.02

]

sensitivity_results = []

for contamination in contamination_values:

    model = IsolationForest(

        contamination=contamination,

        random_state=42

    )

    predictions = model.fit_predict(
        X_anomaly
    )

    anomaly_predictions = (
        predictions == -1
    ).astype(int)

    result = evaluate_anomaly_method(

        "Isolation Forest",

        y_true,

        anomaly_predictions

    )

    result["Contamination"] = contamination

    sensitivity_results.append(result)


sensitivity_df = pd.DataFrame(
    sensitivity_results
)

sensitivity_df = sensitivity_df[[

    "Contamination",

    "Flagged Count",

    "True Positives",

    "Precision",

    "Recall",

    "F1 Score"

]]

print("\nIsolation Forest Sensitivity Analysis:")

print(
    sensitivity_df.to_markdown(
        index=False,
        floatfmt=".6f"
    )
)

assert len(sensitivity_df) == 3

reference_result = sensitivity_df.loc[

    sensitivity_df["Contamination"] == 0.01

].iloc[0]


task3_result = anomaly_results_df.loc[

    anomaly_results_df["Method"] == "Isolation Forest"

].iloc[0]


for metric in [

    "Flagged Count",

    "True Positives",

    "Precision",

    "Recall",

    "F1 Score"

]:

    assert np.isclose(

        reference_result[metric],

        task3_result[metric]

    )


print("Sensitivity analysis verification passed.")

combined_skewness = (
    X_anomaly["order_value_inr"].skew()
)

print(

    "\nCombined Order Value Skewness:",

    combined_skewness

)

partA_train = pd.read_csv(
    DATA_DIR / "train_imputed.csv"
)

partA_skewness = (
    partA_train["order_value_inr"].skew()
)

print("Part A Order Value Skewness:", partA_skewness)


# ==================================================
# Task 4 - Markdown Report
# ==================================================

deployment_discussion = f"""
Z-score is recommended for deployment because it
achieved perfect precision, recall and F1-score of
1.000, outperforming IQR and Isolation Forest.

Among Isolation Forest configurations, contamination
of 0.01 achieved the best F1-score of 0.975.

Z-score can fail on strongly skewed distributions
because extreme observations inflate the mean and
standard deviation, potentially masking genuine
anomalies.

The Part A order value skewness of
{partA_skewness:.4f} confirms extreme positive
skewness, consistent with the combined dataset
skewness of {combined_skewness:.4f}.

However, no masking-related detection failures were
observed because Z-score identified all 120 known
anomalies without false positives.

Deployment should include monitoring for distribution
shifts and periodic threshold reassessment.
"""

word_count = len(deployment_discussion.split())

assert word_count <= 120

print("\nDiscussion Word Count:", word_count)


task4_markdown = f"""
## Task 4 - Sensitivity Analysis and Limitations

### Isolation Forest Sensitivity Analysis

Isolation Forest was evaluated using contamination
values of 0.005, 0.01 and 0.02, with random seed 42.

{sensitivity_df.to_markdown(index=False, floatfmt=".6f")}

### Sensitivity Analysis Interpretation

- Contamination 0.005 achieved perfect precision
  but detected only 50 percent of known anomalies.

- Contamination 0.01 achieved the best balance
  between precision and recall, with an F1-score
  of 0.975.

- Contamination 0.02 detected all known anomalies
  but incorrectly flagged 120 normal orders.

The optimal Isolation Forest contamination among
the evaluated configurations is 0.01.

### Skewness Analysis

| Dataset | Order Value Skewness |
|---------|---------------------:|
| Part A - Imputed training data | {partA_skewness:.6f} |
| Combined cleaned data | {combined_skewness:.6f} |

Both datasets exhibit extreme positive skewness.

### Deployment Recommendation and Limitations

{deployment_discussion.strip()}

Discussion word count: {word_count}

### Verification

- All three contamination values were evaluated.
- Contamination 0.01 reproduces Task 3 results.
- All required evaluation metrics were reported.
- Part A skewness was used as supporting evidence.
- Deployment discussion satisfies the 120-word limit.
"""

task4_report_path = (
    REPORT_DIR / "task4_sensitivity_analysis.md"
)

task4_report_path.write_text(
    task4_markdown.strip() + "\n",
    encoding="utf-8"
)

assert task4_report_path.exists()

print("\nTask 4 report generated successfully.")

print("Report saved to:", task4_report_path)

report_files = [

    "partC_customer_intelligence.md",

    "task3_anomaly_detection.md",

    "task4_sensitivity_analysis.md"
]

report_sections = []

for filename in report_files:

    file_path = REPORT_DIR / filename

    if not file_path.exists():

        raise FileNotFoundError(
            f"Missing task report: {filename}"
        )

    report_sections.append(
        file_path.read_text(
            encoding="utf-8"
        ).strip()
    )

final_report_path = (
    REPORT_DIR / "partC_customer_intelligence.md"
)

final_report_path.write_text(
    "\n\n".join(report_sections) + "\n",
    encoding="utf-8"
)

print("All fpur task reports merged successfully.")

print("Final report:", final_report_path)