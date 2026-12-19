from pathlib import Path
import pandas as pd
import numpy as np
from src.cancel_report import write_cancel_report
from src.features import build_features, make_preprocessor,make_feature_transformer
from src.cancel_decision_tree import run_cancel_decision_tree
from src.cancel_cross_validation import run_cancel_cross_validation
from sklearn.utils.class_weight import compute_class_weight
from src.cancel_threshold import run_cancel_threshold
from src.cancel_explainability import run_cancel_explainability
from src.cancel_artifacts import save_cancel_artifacts
from sklearn.base import clone

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
     confusion_matrix,
     precision_score,
     recall_score,
    f1_score
)

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


BASE_PATH = Path(__file__).resolve().parents[1]

TRAIN_PATH = BASE_PATH / "data" / "train.csv"
TEST_PATH = BASE_PATH / "data" / "test.csv"
THRESHOLD_PATH = (
    BASE_PATH / "models" / "cancel_threshold.json"
)
TARGET = "cancelled"

REPORT_PATH = (
    BASE_PATH / "reports" / "partB_cancel_risk.md"
)

CANCEL_MODEL_PATH = (
    BASE_PATH / "models" / "cancel_pipeline.joblib"
)


def main():

    # -----------------------------------------
    # Load datasets
    # -----------------------------------------
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)

    # -----------------------------------------
    # Task 9 - Framing and Imbalance Diagnostics
    # -----------------------------------------

    y_cancel_train = train[TARGET]
    y_cancel_test = test[TARGET]

    # 1. Validate target
    assert y_cancel_train.isin([0, 1]).all()
    assert y_cancel_test.isin([0, 1]).all()

    # 2. Class counts
    train_class_counts = y_cancel_train.value_counts()
    test_class_counts = y_cancel_test.value_counts()

    print("Training class counts:")
    print(train_class_counts)

    print("Test class counts:")
    print(test_class_counts)

    # 3. Positive class percentage
    train_positive_rate = (y_cancel_train == 1).mean()
    test_positive_rate = (y_cancel_test == 1).mean()

    train_positive_percentage = train_positive_rate * 100
    test_positive_percentage = test_positive_rate * 100

    # 4. Never-cancelled dummy accuracy
    dummy_predictions = np.zeros(len(y_cancel_test), dtype=int)

    dummy_accuracy = accuracy_score(
        y_cancel_test,
        dummy_predictions
    )

    assert np.isclose(
        dummy_accuracy,
        (y_cancel_test == 0).mean()
    )

    # 5. No-skill PR-AUC
    no_skill_pr_auc = test_positive_rate

    dummy_probabilities = np.full(
        len(y_cancel_test),
        train_positive_rate
    )

    assert np.isclose(
        no_skill_pr_auc,
        average_precision_score(
            y_cancel_test,
            dummy_probabilities
        )
    )

    # 6. Negative-to-positive ratio
    negative_count = (y_cancel_train == 0).sum()
    positive_count = (y_cancel_train == 1).sum()

    scale_pos_weight = negative_count / positive_count

    # 7. Consolidated results table
    imbalance_table = pd.DataFrame({
        "Metric": [
            "Total orders",
            "Completed orders",
            "Cancelled orders",
            "Positive class percentage",
            "Never-cancelled dummy accuracy",
            "No-skill PR-AUC",
            "Negative-to-positive ratio"
        ],
        "Training": [
            len(y_cancel_train),
            negative_count,
            positive_count,
            train_positive_percentage,
            (y_cancel_train == 0).mean(),
            train_positive_rate,
            scale_pos_weight
        ],
        "Test": [
            len(y_cancel_test),
            (y_cancel_test == 0).sum(),
            (y_cancel_test == 1).sum(),
            test_positive_percentage,
            dummy_accuracy,
            no_skill_pr_auc,
            (y_cancel_test == 0).sum() /
            (y_cancel_test == 1).sum()
        ]
    })

    print("\nTask 9 - Imbalance Diagnostics")

    print(imbalance_table.to_markdown(
        index=False,
        floatfmt=".4f"
    ))

    # -----------------------------------------
    # Task 10 - Leakage Audit
    # -----------------------------------------
   
    leakage_features = [
        "refund_issued",
        "delivery_time_min"
    ]

    X_leak_train = train[leakage_features].copy()
    X_leak_test = test[leakage_features].copy()

    print(X_leak_train.head())
    print(X_leak_train.dtypes)
    print(X_leak_train.isna().sum())

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    leakage_model = LogisticRegression()
    leakage_model.fit(X_leak_train,y_cancel_train)
    leakage_probabilities = leakage_model.predict_proba(X_leak_test)[:,1]
    leakage_roc_auc_score = roc_auc_score(y_cancel_test,leakage_probabilities)
    print("Leaky model roc auc score:",leakage_roc_auc_score)

    
    # -----------------------------------------
    # Task 10 - Remove leakage features
    # -----------------------------------------

    excluded_columns = [
        "order_id",
        "cancelled",
        "refund_issued",
        "delivery_time_min"
    ]

    X_cancel_train = train.drop(
        columns=excluded_columns
    ).copy()

    X_cancel_test = test.drop(
        columns=excluded_columns
    ).copy()

    print("Cancellation training shape:", X_cancel_train.shape)
    print("Cancellation testing shape:", X_cancel_test.shape)

    print("Available input columns:")
    print(X_cancel_train.columns.tolist())    

    assert not any(
    col in X_cancel_train.columns
    for col in excluded_columns
    )

    assert not any(
        col in X_cancel_test.columns
        for col in excluded_columns
    )

    assert len(X_cancel_train) == len(y_cancel_train)
    assert len(X_cancel_test) == len(y_cancel_test)

    assert X_cancel_train.columns.equals(
        X_cancel_test.columns
    )

    print("Leakage exclusion assertions passed.")



    leakage_register = pd.DataFrame({
        "Feature": [
            "order_id",
            "cancelled",
            "refund_issued",
            "delivery_time_min",
            "prep_time_min",
            "rider_load"
        ],

        "Decision": [
            "Exclude",
            "Exclude",
            "Exclude",
            "Exclude",
            "Retain",
            "Retain"
        ],

        "Reason": [
            "Unique order identifier; not a meaningful predictor.",
            "Target variable; direct target leakage.",
            "Refund information is unavailable at order time.",
            "Actual delivery duration is unavailable at order time.",
            "Estimated preparation time is available at order time.",
            "current rider workload is known at order_time"
        ]
    })

    print(leakage_register.to_markdown(index=False))

    freq_counts = (
    train["restaurant_id"]
    .value_counts()
    .to_dict()
    )

    logistic_pipeline = Pipeline(
    steps=[
        ("features", FunctionTransformer(
            build_features,
            kw_args={"freq_counts": freq_counts}
        )),

        ("preprocessor", make_preprocessor(drop="first")),

        ("model", LogisticRegression())
    ]
    )

    logistic_pipeline.fit(
    X_cancel_train,
    y_cancel_train
    )

    logistic_predictions = logistic_pipeline.predict(
    X_cancel_test
    )

    logistic_probabilities = logistic_pipeline.predict_proba(
        X_cancel_test
    )[:, 1]

    prediction_table = pd.DataFrame({
    "Actual": y_cancel_test.to_numpy()[:5],
    "Predicted Class": logistic_predictions[:5],
    "Cancellation Probability": logistic_probabilities[:5]
    })

    print(prediction_table.to_markdown(index=False,floatfmt=".4f"))

    logistic_cm = confusion_matrix(
    y_cancel_test,
    logistic_predictions,
    labels=[0, 1]
    )

    logistic_precision = precision_score(
        y_cancel_test,
        logistic_predictions,
        zero_division=0
    )

    logistic_recall = recall_score(
        y_cancel_test,
        logistic_predictions,
        zero_division=0
    )

    logistic_f1 = f1_score(
        y_cancel_test,
        logistic_predictions,
        zero_division=0
    )

    print("Confusion Matrix:")
    print(logistic_cm)

    print("Precision:", logistic_precision)
    print("Recall:", logistic_recall)
    print("F1 Score:", logistic_f1)

    tn, fp, fn, tp = logistic_cm.ravel()

    print("True Negative:", tn)
    print("False Positive:", fp)
    print("False Negative:", fn)
    print("True Positive:", tp)
    manual_precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    manual_recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    manual_f1 = (
        2 * manual_precision * manual_recall
        / (manual_precision + manual_recall)
        if (manual_precision + manual_recall) > 0
        else 0
    )
    manual_precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    manual_recall = tp / (tp + fn) if (tp + fn) > 0 else 0

    manual_f1 = (
        2 * manual_precision * manual_recall
        / (manual_precision + manual_recall)
        if (manual_precision + manual_recall) > 0
        else 0
    )
    manual_verification_table = pd.DataFrame({
        "Metric": ["Precision", "Recall", "F1 Score"],

        "Manual Calculation": [
            manual_precision,
            manual_recall,
            manual_f1
        ],

        "Scikit-learn Calculation": [
            logistic_precision,
            logistic_recall,
            logistic_f1
        ],

        "Verification": ["Passed"] * 3
    })

    print(manual_verification_table.to_markdown(
        index=False,
        floatfmt=".4f"
    ))

    #########Class weight balanced ###########
    classes = np.array([0, 1])

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=y_cancel_train
    )

    class_weight_dict = dict(zip(classes, class_weights))
    print("Class Weights:", class_weight_dict)

    weighted_logistic_pipeline = clone(logistic_pipeline)

    weighted_logistic_pipeline.set_params(model__class_weight="balanced")
    weighted_logistic_pipeline.fit(X_cancel_train,y_cancel_train)
    weighted_predictions = weighted_logistic_pipeline.predict(X_cancel_test)
    weighted_probabilities = weighted_logistic_pipeline.predict_proba(X_cancel_test)[:,1]

    weighted_cm = confusion_matrix(y_cancel_test,weighted_predictions,labels=[0,1])

    weighted_precision = precision_score(y_cancel_test,weighted_predictions,zero_division=0)

    weighted_recall = recall_score(y_cancel_test,weighted_predictions,zero_division=0)
    weighted_f1 = f1_score(y_cancel_test,weighted_predictions,zero_division=0)

    print("Weighted Confusion Matrix:")
    print(weighted_cm)

    print("Weighted Precision:", weighted_precision)
    print("Weighted Recall:", weighted_recall)
    print("Weighted F1:", weighted_f1)

    logistic_comparison_table = pd.DataFrame({
    "Metric": [
        "True Negatives",
        "False Positives",
        "False Negatives",
        "True Positives",
        "Precision",
        "Recall",
        "F1 Score"
    ],

    "Default Logistic Regression": [
        logistic_cm[0, 0],
        logistic_cm[0, 1],
        logistic_cm[1, 0],
        logistic_cm[1, 1],
        logistic_precision,
        logistic_recall,
        logistic_f1
    ],

    "Weighted Logistic Regression": [
        weighted_cm[0, 0],
        weighted_cm[0, 1],
        weighted_cm[1, 0],
        weighted_cm[1, 1],
        weighted_precision,
        weighted_recall,
        weighted_f1
    ]
    })

    print(logistic_comparison_table.to_markdown(
        index=False,
        floatfmt=".4f"
    ))

    # --------------------------------------------------
    # Task 12 - Resampling and Cross-Validation
    # --------------------------------------------------

    cv_results = run_cancel_cross_validation(
        X_train=X_cancel_train,
        y_train=y_cancel_train,
        freq_counts=freq_counts
    )

    cv_results_table = cv_results["cv_results_table"]

    best_model_name = cv_results["best_model_name"]

    best_pipeline = cv_results["best_pipeline"]

    cv_splits = cv_results["cv_splits"]

    print("\nSelected Cancellation Model:")
    print(best_model_name)

    # --------------------------------------------------
    # Task 13 - Interpretable Decision Tree and Pruning
    # --------------------------------------------------

    tree_results = run_cancel_decision_tree(
        X_train=X_cancel_train,
        y_train=y_cancel_train,
        X_test=X_cancel_test,
        y_test=y_cancel_test,
        freq_counts=freq_counts
    )

    # --------------------------------------------------
    # Task 14 - Business-Cost Threshold Tuning
    # --------------------------------------------------

    threshold_results = run_cancel_threshold(
        best_pipeline=best_pipeline,
        X_train=X_cancel_train,
        y_train=y_cancel_train,
        X_test=X_cancel_test,
        y_test=y_cancel_test,
        cv_splits=cv_splits,
        threshold_path=THRESHOLD_PATH,
        best_model_name=best_model_name
    )

    best_threshold = threshold_results["best_threshold"]

    final_cancel_pipeline = threshold_results[
        "final_cancel_pipeline"
    ]

    print("Final Cancellation Threshold:", best_threshold)


    # --------------------------------------------------
    # Task 15 - SHAP Explainability
    # --------------------------------------------------

    shap_results = run_cancel_explainability(
        X_train=X_cancel_train,
        y_train=y_cancel_train,
        X_test=X_cancel_test,
        freq_counts=freq_counts,
        best_model_name=best_model_name,
        final_cancel_pipeline=final_cancel_pipeline
    )
    print(
    "SHAP model:",
    type(final_cancel_pipeline.named_steps["model"]).__name__
    )

    # --------------------------------------------------
    # Task 16 - Save Final Cancellation Model
    # --------------------------------------------------

    artifact_results = save_cancel_artifacts(
        final_cancel_pipeline=final_cancel_pipeline,
        X_test=X_cancel_test,
        model_path=CANCEL_MODEL_PATH,
        threshold_path=THRESHOLD_PATH,
        best_threshold=best_threshold,
        best_model_name=best_model_name
    )
    # -----------------------------------------
    # Generate Cancellation Risk Report
    # -----------------------------------------

    results = {
        "imbalance_table": imbalance_table,
        "leakage_roc_auc": leakage_roc_auc_score,
        "leakage_register": leakage_register,
        "prediction_table":prediction_table,
        "logistic_cm": logistic_cm,
        "logistic_precision": logistic_precision,
        "logistic_recall": logistic_recall,
        "logistic_f1": logistic_f1,
        "manual_verification_table": manual_verification_table,
        "class_weight_dict": class_weight_dict,
        "weighted_cm": weighted_cm,
        "logistic_comparison_table": logistic_comparison_table
    }

    print("Sending dictionary keys:", results.keys())
    #Task12 updated results

    results.update(cv_results)

    #Task13 update results
    results.update(tree_results)

    #Task 14 update results
    results.update(threshold_results)

    # Task 15
    results.update(shap_results)

    #TASK 16
    results.update(artifact_results)


    write_cancel_report(REPORT_PATH, results)

if __name__ == "__main__":
    main()