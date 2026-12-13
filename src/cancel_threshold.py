"""Task 14: OOF business-cost threshold optimisation."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score

FN_COST = 120
FP_COST = 15


def evaluate_threshold(y_true, probabilities, threshold):
    predictions = (np.asarray(probabilities) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    total_cost = FN_COST * fn + FP_COST * fp
    return {
        "Threshold": float(threshold),
        "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
        "Precision": precision_score(y_true, predictions, zero_division=0),
        "Recall": recall_score(y_true, predictions, zero_division=0),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "Total Cost (INR)": int(total_cost),
        "Cost per 1000 (INR)": float(total_cost / len(y_true) * 1000),
    }


def run_cancel_threshold(best_pipeline, X_train, y_train, X_test, y_test,
                         cv_splits, threshold_path, best_model_name):
    # 1. Generate OOF probabilities using the same folds as Task 12.
    oof_probabilities = cross_val_predict(
        clone(best_pipeline), X_train, y_train, cv=cv_splits,
        method="predict_proba", n_jobs=1
    )[:, 1]
    assert len(oof_probabilities) == len(y_train)
    assert np.isfinite(oof_probabilities).all()
    assert ((oof_probabilities >= 0) & (oof_probabilities <= 1)).all()

    # 2. Sweep exactly 91 thresholds on training predictions only.
    thresholds = np.arange(5, 96) / 100
    sweep_table = pd.DataFrame([
        evaluate_threshold(y_train, oof_probabilities, t) for t in thresholds
    ])
    assert len(sweep_table) == 91

    # 3. Minimise cost; break exact ties in favour of lower threshold.
    best_row = sweep_table.sort_values(
        ["Total Cost (INR)", "Threshold"]
    ).iloc[0]
    best_threshold = float(best_row["Threshold"])
    assert best_row["Total Cost (INR)"] == sweep_table["Total Cost (INR)"].min()
    oof_comparison = pd.DataFrame([
        {"Strategy": "Default", **evaluate_threshold(y_train, oof_probabilities, 0.5)},
        {"Strategy": "Optimised", **evaluate_threshold(y_train, oof_probabilities, best_threshold)},
    ])

    # 4. Fit once on full training data; evaluate fixed thresholds on test.
    final_pipeline = clone(best_pipeline)
    final_pipeline.fit(X_train, y_train)
    assert np.array_equal(final_pipeline.classes_, [0, 1])
    test_probabilities = final_pipeline.predict_proba(X_test)[:, 1]
    test_comparison = pd.DataFrame([
        {"Strategy": "Default", **evaluate_threshold(y_test, test_probabilities, 0.5)},
        {"Strategy": "Optimised", **evaluate_threshold(y_test, test_probabilities, best_threshold)},
    ])
    default_cost = float(test_comparison.iloc[0]["Cost per 1000 (INR)"])
    optimised_cost = float(test_comparison.iloc[1]["Cost per 1000 (INR)"])
    savings = default_cost - optimised_cost
    savings_pct = 100 * savings / default_cost if default_cost else None

    # 5. Save the threshold selected exclusively on OOF predictions.
    threshold_path = Path(threshold_path)
    threshold_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "threshold": best_threshold,
        "model": best_model_name,
        "positive_class": 1,
        "false_negative_cost_inr": FN_COST,
        "false_positive_cost_inr": FP_COST,
        "selection_method": "minimum OOF cost per 1000 orders",
        "tie_break": "lower threshold",
        "oof_cost_per_1000_inr": float(best_row["Cost per 1000 (INR)"]),
    }
    threshold_path.write_text(json.dumps(payload, indent=4), encoding="utf-8")

    top_thresholds = sweep_table.sort_values(
        ["Total Cost (INR)", "Threshold"]
    ).head(10).reset_index(drop=True)
    print("\nTask 14 - Threshold optimisation")
    print(f"Selected threshold: {best_threshold:.2f}")
    print("\nTop 10 OOF thresholds:")
    print(top_thresholds.to_markdown(index=False, floatfmt=".4f"))
    print("\nOOF comparison:")
    print(oof_comparison.to_markdown(index=False, floatfmt=".4f"))
    print("\nTest comparison:")
    print(test_comparison.to_markdown(index=False, floatfmt=".4f"))
    print(f"Test cost savings per 1000 orders: INR {savings:.2f}")
    print(f"Threshold saved to: {threshold_path}")
    return {
        "best_threshold": best_threshold,
        "threshold_sweep_table": sweep_table,
        "top_thresholds": top_thresholds,
        "oof_threshold_comparison": oof_comparison,
        "test_threshold_comparison": test_comparison,
        "threshold_cost_savings": savings,
        "threshold_cost_savings_pct": savings_pct,
        "final_cancel_pipeline": final_pipeline,
        "threshold_path": threshold_path,
    }
