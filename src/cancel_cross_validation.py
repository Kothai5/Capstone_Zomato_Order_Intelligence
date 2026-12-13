"""
Task 12 - Cancellation-risk model comparison using
stratified five-fold cross-validation.
"""

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate
)

from sklearn.metrics import (
    make_scorer,
    precision_score,
    recall_score,
    f1_score
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from xgboost import XGBClassifier

from src.features import (
    build_features,
    make_preprocessor,
    make_feature_transformer
)


RANDOM_STATE = 42

# --------------------------------------------------
# 1. Build all five candidate pipelines
# --------------------------------------------------

def build_candidate_models(freq_counts, y_train):

    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()

    scale_pos_weight = (
        negative_count / positive_count
    )

    models = {

        # Model 1: Default Logistic Regression

        "Default Logistic Regression": Pipeline(
            steps=[
                (
                    "features",
                    make_feature_transformer(freq_counts)
                ),
                (
                    "preprocessor",
                    make_preprocessor(drop="first")
                ),
                (
                    "model",
                    LogisticRegression()
                )
            ]
        ),

        # Model 2: Weighted Logistic Regression

        "Weighted Logistic Regression": Pipeline(
            steps=[
                (
                    "features",
                    make_feature_transformer(freq_counts)
                ),
                (
                    "preprocessor",
                    make_preprocessor(drop="first")
                ),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced"
                    )
                )
            ]
        ),

        # Model 3: Logistic Regression with SMOTE

        "SMOTE Logistic Regression": ImbPipeline(
            steps=[
                (
                    "features",
                    make_feature_transformer(freq_counts)
                ),
                (
                    "preprocessor",
                    make_preprocessor(drop="first")
                ),
                (
                    "smote",
                    SMOTE(
                        random_state=RANDOM_STATE
                    )
                ),
                (
                    "model",
                    LogisticRegression()
                )
            ]
        ),

        # Model 4: Weighted Random Forest

        "Weighted Random Forest": Pipeline(
            steps=[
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
                    RandomForestClassifier(
                        n_estimators=100,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=1
                    )
                )
            ]
        ),

        # Model 5: XGBoost

        "XGBoost": Pipeline(
            steps=[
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
                    XGBClassifier(
                        n_estimators=100,
                        objective="binary:logistic",
                        scale_pos_weight=scale_pos_weight,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=1
                    )
                )
            ]
        )
    }

    return models


# --------------------------------------------------
# 3. Perform stratified five-fold cross-validation
# --------------------------------------------------

def run_cancel_cross_validation(
    X_train,
    y_train,
    freq_counts
):

    # Build candidate pipelines

    models = build_candidate_models(
        freq_counts,
        y_train
    )

    # Define cross-validation strategy

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Materialise folds so every model uses
    # exactly the same training/validation indices.

    cv_splits = list(
        cv.split(X_train, y_train)
    )

    # Define evaluation metrics

    scoring = {
        "precision": make_scorer(
            precision_score,
            zero_division=0
        ),

        "recall": make_scorer(
            recall_score,
            zero_division=0
        ),

        "f1": make_scorer(
            f1_score,
            zero_division=0
        ),

        "pr_auc": "average_precision",

        "roc_auc": "roc_auc"
    }

    cv_results = []

    # Train and evaluate every candidate

    for model_name, pipeline in models.items():

        print("\n" + "=" * 60)
        print("Evaluating:", model_name)
        print("=" * 60)

        scores = cross_validate(
            estimator=pipeline,
            X=X_train,
            y=y_train,
            cv=cv_splits,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False,
            error_score="raise"
        )

        model_result = {
            "Model": model_name,

            "Mean CV Precision":
                np.mean(scores["test_precision"]),

            "Mean CV Recall":
                np.mean(scores["test_recall"]),

            "Mean CV F1":
                np.mean(scores["test_f1"]),

            "Mean CV PR-AUC":
                np.mean(scores["test_pr_auc"]),

            "Mean CV ROC-AUC":
                np.mean(scores["test_roc_auc"]),

            "Std CV PR-AUC":
                np.std(scores["test_pr_auc"])
        }

        cv_results.append(model_result)

        print(
            "Fold PR-AUC scores:",
            np.round(scores["test_pr_auc"], 4)
        )

        print(
            "Mean PR-AUC:",
            round(model_result["Mean CV PR-AUC"], 4)
        )

        print(
            "PR-AUC standard deviation:",
            round(model_result["Std CV PR-AUC"], 4)
        )

    # Convert results into DataFrame

    cv_results_table = pd.DataFrame(cv_results)

    # Sort by primary selection metric

    cv_results_table = (
        cv_results_table
        .sort_values(
            by="Mean CV PR-AUC",
            ascending=False
        )
        .reset_index(drop=True)
    )

    print("\nCross-Validation Results:")

    print(
        cv_results_table.to_markdown(
            index=False,
            floatfmt=".4f"
        )
    )

    # --------------------------------------------------
    # 4. Select best model
    # --------------------------------------------------

    best_result = cv_results_table.iloc[0]
    second_result = cv_results_table.iloc[1]

    best_model_name = best_result["Model"]

    best_mean_pr_auc = float(
        best_result["Mean CV PR-AUC"]
    )

    best_std_pr_auc = float(
        best_result["Std CV PR-AUC"]
    )

    second_model_name = second_result["Model"]

    second_mean_pr_auc = float(
        second_result["Mean CV PR-AUC"]
    )

    pr_auc_difference = (
        best_mean_pr_auc - second_mean_pr_auc
    )

    # --------------------------------------------------
    # 5. Detect near-tie
    # --------------------------------------------------

    near_tie = (
        pr_auc_difference < best_std_pr_auc
    )

    if near_tie:

        selection_explanation = (
            f"{best_model_name} and "
            f"{second_model_name} are a near-tie. "
            f"The difference in mean PR-AUC "
            f"({pr_auc_difference:.4f}) is smaller "
            f"than the best model's fold standard "
            f"deviation ({best_std_pr_auc:.4f}). "
            f"{best_model_name} is selected because "
            f"it achieves the highest mean CV PR-AUC."
        )

    else:

        selection_explanation = (
            f"{best_model_name} is selected because "
            f"it achieves the highest mean CV PR-AUC "
            f"of {best_mean_pr_auc:.4f}. "
            f"The difference from the second-best "
            f"model is {pr_auc_difference:.4f}."
        )

    print("\nBest Model:", best_model_name)

    print(
        "Best Mean PR-AUC:",
        round(best_mean_pr_auc, 4)
    )

    print(
        "Second Best Model:",
        second_model_name
    )

    print(
        "PR-AUC Difference:",
        round(pr_auc_difference, 4)
    )

    print("Near Tie:", near_tie)

    print(selection_explanation)

    # Return an unfitted copy of the selected model.
    # It will be used for OOF threshold tuning
    # in Task 14.

    best_pipeline = clone(
        models[best_model_name]
    )

    return {
        "cv_results_table": cv_results_table,
        "best_model_name": best_model_name,
        "best_mean_pr_auc": best_mean_pr_auc,
        "best_std_pr_auc": best_std_pr_auc,
        "second_model_name": second_model_name,
        "second_mean_pr_auc": second_mean_pr_auc,
        "pr_auc_difference": pr_auc_difference,
        "near_tie": near_tie,
        "selection_explanation": selection_explanation,
        "best_pipeline": best_pipeline,
        "cv_splits": cv_splits
    }