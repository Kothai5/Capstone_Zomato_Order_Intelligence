"""
Task 13: Interpretable cancellation decision trees
and pre-pruning.
"""

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import average_precision_score

from src.features import (
    make_feature_transformer,
    make_preprocessor
)


def run_cancel_decision_tree(
    X_train,
    y_train,
    X_test,
    y_test,
    freq_counts
):

    # --------------------------------------------------
    # 1. Define unrestricted and pruned decision trees
    # --------------------------------------------------

    candidates = {

        "Unrestricted Decision Tree":
            DecisionTreeClassifier(
                criterion="gini",
                random_state=42
            ),

        "Pruned Decision Tree":
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=4,
                min_samples_leaf=20,
                random_state=42
            )
    }

    fitted = {}
    records = []

    # --------------------------------------------------
    # 2. Build pipelines and evaluate both models
    # --------------------------------------------------

    for name, model in candidates.items():

        pipeline = Pipeline([
            (
                "features",
                make_feature_transformer(freq_counts)
            ),
            (
                "preprocessor",
                make_preprocessor(drop=None)
            ),
            (
                "model",
                model
            )
        ])

        pipeline.fit(X_train, y_train)

        train_prob = pipeline.predict_proba(
            X_train
        )[:, 1]

        test_prob = pipeline.predict_proba(
            X_test
        )[:, 1]

        train_ap = average_precision_score(
            y_train,
            train_prob
        )

        test_ap = average_precision_score(
            y_test,
            test_prob
        )

        records.append({
            "Model": name,
            "Train PR-AUC": train_ap,
            "Test PR-AUC": test_ap,
            "Train-Test Gap": train_ap - test_ap,
            "Tree Depth": model.get_depth(),
            "Leaf Count": model.get_n_leaves()
        })

        fitted[name] = pipeline

    tree_comparison_table = pd.DataFrame(records)

    # --------------------------------------------------
    # 3. Calculate reduction in overfitting gap
    # --------------------------------------------------

    gap_reduction = float(
        records[0]["Train-Test Gap"]
        - records[1]["Train-Test Gap"]
    )

    # --------------------------------------------------
    # 4. Calculate root Gini impurity manually
    # --------------------------------------------------

    proportions = np.asarray(
        pd.Series(y_train).value_counts(normalize=True)
    )

    manual_gini = float(
        1 - np.sum(proportions ** 2)
    )

    gini_records = []

    # Verify root Gini for both models

    for name, pipeline in fitted.items():

        root_gini = float(
            pipeline.named_steps["model"]
            .tree_.impurity[0]
        )

        assert abs(manual_gini - root_gini) <= 1e-9, (
            f"Root Gini mismatch: {name}"
        )

        gini_records.append({
            "Model": name,
            "Manual Gini": manual_gini,
            "Scikit-learn Gini": root_gini,
            "Verification": "Passed"
        })

    gini_verification_table = pd.DataFrame(
        gini_records
    )

    # --------------------------------------------------
    # 5. Extract pruned decision tree rules
    # --------------------------------------------------

    pruned = fitted["Pruned Decision Tree"]

    feature_names = (
        pruned.named_steps["preprocessor"]
        .get_feature_names_out()
        .tolist()
    )

    tree_rules = export_text(
        pruned.named_steps["model"],
        feature_names=feature_names,
        max_depth=4,
        decimals=4
    )

    # --------------------------------------------------
    # 6. Display results
    # --------------------------------------------------

    print("\nTask 13 - Decision Tree Comparison")

    print(
        tree_comparison_table.to_markdown(
            index=False,
            floatfmt=".4f"
        )
    )

    print(
        f"Train-test gap reduction: {gap_reduction:.4f}"
    )

    print("\nRoot Gini verification passed for both trees.")

    print(
        gini_verification_table.to_markdown(
            index=False,
            floatfmt=".10f"
        )
    )

    print("\nPruned tree rules (preprocessed feature scale):")

    print(tree_rules)

    # --------------------------------------------------
    # 7. Return results for report generation
    # --------------------------------------------------

    return {
        "tree_comparison_table": tree_comparison_table,
        "tree_gap_reduction": gap_reduction,
        "gini_verification_table": gini_verification_table,
        "tree_rules": tree_rules
    }