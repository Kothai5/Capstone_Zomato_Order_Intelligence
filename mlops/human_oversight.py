
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"

MODEL_DIR = ROOT / "models"


# --------------------------------------------------
# 2. Load saved model and threshold configuration
# --------------------------------------------------

pipeline = joblib.load(
    MODEL_DIR / "cancel_pipeline.joblib"
)

with open(
    MODEL_DIR / "cancel_threshold.json",
    "r",
    encoding="utf-8"
) as file:

    threshold_config = json.load(file)


LOWER_THRESHOLD = float(
    threshold_config["threshold"]
)

# Higher threshold selected from the Part B
# Stage 2 OOF business-cost sweep.

UPPER_THRESHOLD = 0.15

FN_COST = float(
    threshold_config["false_negative_cost_inr"]
)

FP_COST = float(
    threshold_config["false_positive_cost_inr"]
)


# --------------------------------------------------
# 3. Illustrative intervention costs
# --------------------------------------------------

ACTION_COSTS = {

    "Low": 0.0,

    "Medium": 2.0,

    "High": 15.0

}

ACTIONS = {

    "Low": "No action",

    "Medium": "Proactive confirmation message",

    "High": "Human support call"

}

assert 0 < LOWER_THRESHOLD < UPPER_THRESHOLD < 1


# --------------------------------------------------
# 4. Load original held-out test dataset
# --------------------------------------------------

test = pd.read_csv(DATA_DIR / "test.csv")

feature_columns = list(
    pipeline.feature_names_in_
)

X_test = test[feature_columns].copy()

y_test = test["cancelled"].astype(int)


# --------------------------------------------------
# 5. Generate cancellation probabilities
# --------------------------------------------------

positive_index = list(
    pipeline.classes_
).index(1)

probabilities = pipeline.predict_proba(
    X_test
)[:, positive_index]

assert len(probabilities) == len(test)

assert np.isfinite(probabilities).all()

assert (
    (probabilities >= 0) &
    (probabilities <= 1)
).all()


# --------------------------------------------------
# 6. Assign three risk bands
# --------------------------------------------------

def assign_risk_bands(probabilities):

    return np.select(

        [
            probabilities < LOWER_THRESHOLD,

            probabilities < UPPER_THRESHOLD
        ],

        [
            "Low",

            "Medium"
        ],

        default="High"

    )


risk_bands = assign_risk_bands(
    probabilities
)

results = pd.DataFrame({

    "probability": probabilities,

    "actual_cancelled": y_test.to_numpy(),

    "risk_band": risk_bands

})


# --------------------------------------------------
# 7. Generate human oversight policy table
# --------------------------------------------------

BOUNDARIES = {

    "Low": f"0 <= p < {LOWER_THRESHOLD:.2f}",

    "Medium": (
        f"{LOWER_THRESHOLD:.2f} <= p "
        f"< {UPPER_THRESHOLD:.2f}"
    ),

    "High": (
        f"{UPPER_THRESHOLD:.2f} <= p <= 1"
    )

}

rows = []

for band in ["Low", "Medium", "High"]:

    group = results[
        results["risk_band"] == band
    ]

    order_count = len(group)

    actual_cancellations = int(
        group["actual_cancelled"].sum()
    )

    actual_non_cancellations = (
        order_count - actual_cancellations
    )

    orders_per_1000 = (
        order_count / len(results)
    ) * 1000

    observed_cancel_rate = (

        actual_cancellations / order_count

        if order_count > 0

        else np.nan

    )

    action_cost = ACTION_COSTS[band]

    total_action_cost = (
        order_count * action_cost
    )

    action_cost_per_1000 = (
        total_action_cost / len(results)
    ) * 1000

    rows.append({

        "Risk band": band,

        "Probability range": BOUNDARIES[band],

        "Action": ACTIONS[band],

        "Orders": order_count,

        "Actual cancellations": actual_cancellations,

        "Actual non-cancellations": actual_non_cancellations,

        "Observed cancel rate": observed_cancel_rate,

        "Orders per 1000": orders_per_1000,

        "Action cost per order (INR)": action_cost,

        "Total action cost (INR)": total_action_cost,

        "Action cost per 1000 (INR)": action_cost_per_1000

    })

policy_table = pd.DataFrame(rows)


# --------------------------------------------------
# 8. Display threshold selection evidence
# --------------------------------------------------

print("=" * 70)

print("TASK 6(iv) - HUMAN OVERSIGHT POLICY")

print("=" * 70)

print("\nTHRESHOLD SELECTION")

print(
    f"Lower threshold: {LOWER_THRESHOLD:.2f}"
)

print(
    f"Upper threshold: {UPPER_THRESHOLD:.2f}"
)

print(
    "Lower threshold selected using minimum "
    "OOF business cost."
)

print(
    "Upper threshold selected from the Part B "
    "OOF sweep to prioritise human support."
)

oof_evidence = pd.DataFrame({

    "Threshold": [0.11, 0.15],

    "Precision": [0.1919, 0.2293],

    "Recall": [0.4137, 0.2827],

    "False positives": [1091, 595],

    "Flagged orders": [1350, 772],

    "Cost per 1000 (INR)": [
        6313.2316,
        6564.0677
    ]

})

print("\nPART B OOF THRESHOLD EVIDENCE")

print(
    oof_evidence.to_markdown(
        index=False,
        floatfmt=".4f"
    )
)


# --------------------------------------------------
# 9. Display intervention policy and volumes
# --------------------------------------------------

print("\nTEST SET HUMAN OVERSIGHT POLICY")

print(

    policy_table[

        [
            "Risk band",
            "Probability range",
            "Action",
            "Orders",
            "Orders per 1000"
        ]

    ].to_markdown(

        index=False,

        floatfmt=".2f"

    )

)


# --------------------------------------------------
# 10. Display observed cancellation rates
# --------------------------------------------------

print("\nOBSERVED OUTCOMES BY RISK BAND")

print(

    policy_table[

        [
            "Risk band",
            "Orders",
            "Actual cancellations",
            "Actual non-cancellations",
            "Observed cancel rate"
        ]

    ].to_markdown(

        index=False,

        floatfmt=".4f"

    )

)


# --------------------------------------------------
# 11. Display intervention costs
# --------------------------------------------------

print("\nESTIMATED INTERVENTION COSTS")

print(

    policy_table[

        [
            "Risk band",
            "Action cost per order (INR)",
            "Total action cost (INR)",
            "Action cost per 1000 (INR)"
        ]

    ].to_markdown(

        index=False,

        floatfmt=".2f"

    )

)

total_intervention_cost = policy_table[
    "Total action cost (INR)"
].sum()

intervention_cost_per_1000 = policy_table[
    "Action cost per 1000 (INR)"
].sum()

print(
    f"\nTotal intervention cost: "
    f"INR {total_intervention_cost:.2f}"
)

print(
    f"Intervention cost per 1000 orders: "
    f"INR {intervention_cost_per_1000:.2f}"
)


# --------------------------------------------------
# 12. Original binary classification cost
# --------------------------------------------------

flags = (
    probabilities >= LOWER_THRESHOLD
).astype(int)

actual = y_test.to_numpy()

false_negatives = int(

    (
        (actual == 1) &
        (flags == 0)
    ).sum()

)

false_positives = int(

    (
        (actual == 0) &
        (flags == 1)
    ).sum()

)

classification_cost = (

    false_negatives * FN_COST +

    false_positives * FP_COST

)

classification_cost_per_1000 = (
    classification_cost / len(test)
) * 1000

print("\nORIGINAL CLASSIFICATION COST")

print(
    f"False negatives: {false_negatives}"
)

print(
    f"False positives: {false_positives}"
)

print(
    f"Classification cost: "
    f"INR {classification_cost:.2f}"
)

print(
    f"Classification cost per 1000 orders: "
    f"INR {classification_cost_per_1000:.2f}"
)

print(
    "\nNOTE: Classification costs and intervention "
    "costs are reported separately."
)

print(
    "Intervention effectiveness and realised "
    "financial savings have not been established."
)


# --------------------------------------------------
# 13. Verify risk-band boundary behaviour
# --------------------------------------------------

boundary_probabilities = np.array([

    0.0,

    LOWER_THRESHOLD - 0.000001,

    LOWER_THRESHOLD,

    UPPER_THRESHOLD - 0.000001,

    UPPER_THRESHOLD,

    1.0

])

expected_bands = [

    "Low",

    "Low",

    "Medium",

    "Medium",

    "High",

    "High"

]

assert assign_risk_bands(
    boundary_probabilities
).tolist() == expected_bands


# --------------------------------------------------
# 14. Verify policy coverage and consistency
# --------------------------------------------------

assert len(policy_table) == 3

assert policy_table["Orders"].sum() == len(test)

assert np.isclose(

    policy_table["Orders per 1000"].sum(),

    1000

)

assert (

    policy_table["Actual cancellations"].sum()

    == y_test.sum()

)

assert np.array_equal(

    np.isin(risk_bands, ["Medium", "High"]),

    flags.astype(bool)

)

assert (

    policy_table.loc[
        policy_table["Risk band"] == "Low",
        "Orders"
    ].iloc[0]

    == (flags == 0).sum()

)

assert false_negatives == 81

assert false_positives == 288

assert np.isclose(
    classification_cost,
    14040
)

assert (policy_table["Orders"] > 0).all()

print("\nVERIFICATION RESULTS")

print("PASS: Three risk bands defined.")

print("PASS: Threshold boundaries verified.")

print("PASS: All test orders assigned exactly one band.")

print("PASS: All observed cancellations accounted for.")

print("PASS: Expected volumes sum to 1000 orders.")

print("PASS: Intervention bands match existing model flags.")

print("PASS: Original classification cost reproduced.")

print("\nAll human oversight verification checks PASSED.")

print("\nHUMAN OVERSIGHT POLICY EVALUATION COMPLETED")

