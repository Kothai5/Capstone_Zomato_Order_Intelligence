"""Run from project root: python -m src.train_eta."""
import hashlib
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, KFold, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
from src.features import BASE_PATH, make_feature_transformer, make_preprocessor, numeric_features, categorical_features
from src.experiment_logger import ExperimentLogger
from src.eta_evaluvation import analyse
from src.eta_report import write_report

def main():
    # Use original cleaned split so pipeline learns imputation on its fit subset.
    train_path = BASE_PATH / "data/train.csv"
    train = pd.read_csv(train_path)
    test = pd.read_csv(BASE_PATH / "data/test.csv")
    assert len(train) == 9568 and len(test) == 2392
    assert train.order_id.is_unique and test.order_id.is_unique
    assert not set(train.order_id) & set(test.order_id)
    # Fixed full-training frequency dictionary per assignment.
    freq_counts = train.restaurant_id.value_counts().to_dict()
    feature_transformer = make_feature_transformer(freq_counts)
    preprocessor = make_preprocessor()
    merge_train_df = train  # restaurant join now happens inside build_features
    merge_test_df = test
    linear_pipeline = Pipeline(
        steps=[
            ("features", feature_transformer),
            ("preprocessor", preprocessor),
            ("model", LinearRegression())
        ]
    )

    X_train = merge_train_df.drop(
        columns=["delivery_time_min"]
    )

    y_train = merge_train_df["delivery_time_min"]

    X_test = merge_test_df.drop(
        columns=["delivery_time_min"]
    )
    y_test = merge_test_df["delivery_time_min"
                           ]
    eta_train_df,eta_val_df = train_test_split(merge_train_df,test_size = 0.2, random_state = 42)
    X_eta_train= eta_train_df.drop(columns = ['delivery_time_min'])
    X_eta_val = eta_val_df.drop(columns = ['delivery_time_min'])
    y_eta_train = eta_train_df['delivery_time_min']
    y_eta_val = eta_val_df['delivery_time_min']

    print("The shape of X_eta_train ",X_eta_train.shape)
    print("The shape of X_eta_val",X_eta_val.shape)

    #Call the baseline mean again for the validation
    baseline_val_mean = y_eta_train.mean()
    print("The baseline mean of the validation dataset:",baseline_val_mean)

    baseline_val_predictions = np.full(
        shape=len(y_eta_val),
        fill_value=baseline_val_mean
    )

    baseline_val_rmse = root_mean_squared_error(y_eta_val,baseline_val_predictions)
    print("The root mean squared error of the base line:" ,baseline_val_rmse)

    linear_pipeline.fit(X_eta_train, y_eta_train)

    linear_val_predictions = linear_pipeline.predict(X_eta_val)

    linear_val_rmse = root_mean_squared_error(
        y_eta_val,
        linear_val_predictions
    )

    print("Linear Regression Validation RMSE:", linear_val_rmse)

    # Rank check on fitted ETA training design matrix; no extra fit.
    X = linear_pipeline[:-1].transform(X_eta_train)
    if hasattr(X, "toarray"):
        X = X.toarray()

    X_with_intercept = np.column_stack([
        np.ones(len(X)),
        X
    ])

    rank = np.linalg.matrix_rank(X_with_intercept)

    expected_rank = X.shape[1] + 1

    print("Matrix rank:", rank)
    print("Expected rank:", expected_rank)

    print("Full column rank:", rank == expected_rank)
    assert rank == expected_rank
    knn_pipeline = Pipeline(steps=[
        ("features", clone(feature_transformer)),
        ("preprocessor", clone(preprocessor)),
        ("model", KNeighborsRegressor())
    ])
    k_values = list(range(3, 32, 2))
    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    param_grid = {
        "model__n_neighbors": k_values
    }

    knn_grid = GridSearchCV(
        estimator=knn_pipeline,
        param_grid=param_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=-1,
        return_train_score=True,
        refit=True
    )

    knn_grid.fit(X_eta_train, y_eta_train)

    knn_results = pd.DataFrame({
        "k": knn_grid.cv_results_["param_model__n_neighbors"],
        "mean_cv_rmse": -knn_grid.cv_results_["mean_test_score"],
        "std_cv_rmse": knn_grid.cv_results_["std_test_score"],
        "mean_train_rmse": -knn_grid.cv_results_["mean_train_score"],
        "rank": knn_grid.cv_results_["rank_test_score"]
    })

    print(knn_results.to_string(index=False))

    #####Identify the best K 
    best_k = knn_grid.best_params_["model__n_neighbors"]

    best_knn_cv_rmse = -knn_grid.best_score_

    print("Best k:", best_k)
    print("Best KNN CV RMSE:", best_knn_cv_rmse)
    best_knn_pipeline = knn_grid.best_estimator_    

    #####calculate the KNN for validation 
    knn_val_predictions = best_knn_pipeline.predict(X_eta_val)

    knn_val_rmse = root_mean_squared_error(
        y_eta_val,
        knn_val_predictions
    )

    print("KNN Validation RMSE:", knn_val_rmse)

    knn_improvement = (
        (baseline_val_rmse - knn_val_rmse)
        / baseline_val_rmse
    ) * 100

    print("KNN Improvement:", knn_improvement)



    model_comparison = pd.DataFrame({
        "Model": [
            "Baseline",
            "Linear Regression",
            "KNN Regression"
        ],
        "Validation_RMSE": [
            baseline_val_rmse,
            linear_val_rmse,
            knn_val_rmse
        ]
    })

    model_comparison["Improvement_Percentage"] = (
        (baseline_val_rmse - model_comparison["Validation_RMSE"])
        / baseline_val_rmse
    ) * 100

    print(model_comparison.to_string(index=False))

    #######co efficients comparison

    print(linear_pipeline.named_steps.keys())
    feature_names = linear_pipeline.named_steps[
        "preprocessor"
    ].get_feature_names_out()

    print(feature_names)

    coefficients = linear_pipeline.named_steps["model"].coef_

    print(coefficients)
    coefficient_table = pd.DataFrame({
        "Feature": feature_names,
        "Coefficient": coefficients
    })

    coefficient_table["Absolute_Coefficient"] = (
        coefficient_table["Coefficient"].abs()
    )

    coefficient_table = coefficient_table.sort_values(
        by="Absolute_Coefficient",
        ascending=False
    )

    print(coefficient_table.to_string(index=False))
    top_3_coefficients = coefficient_table.head(3)

    print(top_3_coefficients.to_string(index=False))

    encoder = (
        linear_pipeline.named_steps["preprocessor"]
        .named_transformers_["cat"]
        .named_steps["onehot"]
    )

    for feature, categories, drop_idx in zip(
        categorical_features,
        encoder.categories_,
        encoder.drop_idx_
    ):
        print("Feature:", feature)
        print("Categories:", categories)
        print("Reference category:", categories[drop_idx])
        print("-----------------------------")

    scaler = (
        linear_pipeline.named_steps["preprocessor"]
        .named_transformers_["num"]
        .named_steps["scaler"]
    )

    distance_index = numeric_features.index("distance_km")

    distance_std = scaler.scale_[distance_index]

    distance_coefficient_original = coefficient_table.set_index("Feature").loc["num__distance_km", "Coefficient"] / distance_std

    print("Distance standard deviation:", distance_std)

    print("Distance coefficient in minutes per km:",
          distance_coefficient_original)


    ##########RIDGE , LASSO and Elastic NEt###########

    alpha_values = np.logspace(-4, 3, 10)

    print(alpha_values)

    ridge_pipeline = Pipeline(steps=[
        ("features", clone(feature_transformer)),
        ("preprocessor", clone(preprocessor)),
        ("model", Ridge())
    ])

    lasso_pipeline = Pipeline(steps=[
        ("features", clone(feature_transformer)),
        ("preprocessor", clone(preprocessor)),
        ("model", Lasso(max_iter=20000))
    ])

    elastic_pipeline = Pipeline(steps=[
        ("features", clone(feature_transformer)),
        ("preprocessor", clone(preprocessor)),
        ("model", ElasticNet(max_iter=20000))
    ])
    ridge_param_grid = {
        "model__alpha": alpha_values
    }

    lasso_param_grid = {
        "model__alpha": alpha_values
    }

    elastic_param_grid = {
        "model__alpha": alpha_values,
        "model__l1_ratio": [0.1, 0.3, 0.5, 0.7, 0.9]
    }

    regularized_models = {
        "Ridge": (ridge_pipeline, ridge_param_grid),
        "Lasso": (lasso_pipeline, lasso_param_grid),
        "ElasticNet": (elastic_pipeline, elastic_param_grid)
    }

    regularized_results = []
    regularized_searches = {}
    best_regularized_models = {}

    for model_name, (pipeline, param_grid) in regularized_models.items():

        print("Training:", model_name)

        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            scoring="neg_root_mean_squared_error",
            cv=cv,
            n_jobs=-1,
            refit=True,
            return_train_score=True
        )

        grid.fit(X_eta_train, y_eta_train)

        best_model = grid.best_estimator_

        val_predictions = best_model.predict(X_eta_val)

        val_rmse = root_mean_squared_error(
            y_eta_val,
            val_predictions
        )

        improvement = (
            (baseline_val_rmse - val_rmse)
            / baseline_val_rmse
        ) * 100

        regularized_searches[model_name] = grid
        best_regularized_models[model_name] = best_model

        regularized_results.append({
            "Model": model_name,
            "Best_Params": grid.best_params_,
            "CV_RMSE": -grid.best_score_,
            "CV_RMSE_STD": grid.cv_results_[
                "std_test_score"
            ][grid.best_index_],
            "Validation_RMSE": val_rmse,
            "Improvement_Percentage": improvement
        })

        print("Best parameters:", grid.best_params_)
        print("Best CV RMSE:", -grid.best_score_)
        print("Validation RMSE:", val_rmse)
        print("*******************************")

    regularized_results_df = pd.DataFrame(
        regularized_results
    )

    print(
        regularized_results_df.to_string(index=False)
    )

    best_lasso_pipeline = best_regularized_models["Lasso"]

    lasso_feature_names = (
        best_lasso_pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    lasso_coefficients = (
        best_lasso_pipeline.named_steps["model"].coef_
    )
    lasso_coefficient_table = pd.DataFrame({
        "Feature": lasso_feature_names,
        "Coefficient": lasso_coefficients
    })

    print(lasso_coefficient_table.to_string(index=False))

    zero_coefficients = lasso_coefficient_table[
        lasso_coefficient_table["Coefficient"] == 0
    ]

    print("Total coefficients:", len(lasso_coefficients))

    print("Number of zero coefficients:",
          len(zero_coefficients))

    print("Features eliminated by Lasso:")

    print(zero_coefficients.to_string(index=False))


    best_ridge_pipeline = best_regularized_models["Ridge"]

    ridge_coefficients = (
        best_ridge_pipeline.named_steps["model"].coef_
    )

    ridge_feature_names = (
        best_ridge_pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    ridge_coefficient_table = pd.DataFrame({
        "Feature": ridge_feature_names,
        "Ridge_Coefficient": ridge_coefficients
    })

    regularization_comparison = ridge_coefficient_table.merge(
        lasso_coefficient_table.rename(
            columns={"Coefficient": "Lasso_Coefficient"}
        ),
        on="Feature",
        validate="one_to_one"
    )

    print(regularization_comparison.to_string(index=False))

    print("Ridge zero coefficients:",
          np.sum(ridge_coefficients == 0))

    print("Lasso zero coefficients:",
          np.sum(lasso_coefficients == 0))

    model_comparison = pd.concat(
        [
            model_comparison,
            regularized_results_df[
                [
                    "Model",
                    "Validation_RMSE",
                    "Improvement_Percentage"
                ]
            ]
        ],
        ignore_index=True
    )

    model_comparison = model_comparison.sort_values(
        by="Validation_RMSE"
    )

    print(model_comparison.to_string(index=False))


    all_regularized_cv_results = []

    for model_name, grid in regularized_searches.items():

        cv_results_df = pd.DataFrame(grid.cv_results_)

        cv_results_df["Model"] = model_name

        cv_results_df["CV_RMSE"] = (
            -cv_results_df["mean_test_score"]
        )

        all_regularized_cv_results.append(
            cv_results_df[
                [
                    "Model",
                    "params",
                    "CV_RMSE",
                    "std_test_score",
                    "rank_test_score"
                ]
            ]
        )

    regularized_cv_table = pd.concat(
        all_regularized_cv_results,
        ignore_index=True
    )

    print(regularized_cv_table.to_string(index=False))


    #######Random Forest ##############


    rf_pipeline = Pipeline(steps=[
        ("features", clone(feature_transformer)),
        ("preprocessor", clone(preprocessor)),
        ("model", RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            bootstrap=True,
            oob_score=True,
            n_jobs=-1
        ))
    ])


    rf_pipeline.fit(X_eta_train, y_eta_train)

    rf_val_predictions = rf_pipeline.predict(X_eta_val)

    rf_val_rmse = root_mean_squared_error(
        y_eta_val,
        rf_val_predictions
    )

    rf_val_r2 = r2_score(
        y_eta_val,
        rf_val_predictions
    )

    rf_oob_r2 = (
        rf_pipeline.named_steps["model"].oob_score_
    )

    print("Random Forest Validation RMSE:", rf_val_rmse)

    print("Random Forest Validation R2:", rf_val_r2)

    print("Random Forest OOB R2:", rf_oob_r2)


    rf_search_pipeline = clone(rf_pipeline)

    rf_search_pipeline.set_params(
        model__n_jobs=1,
        model__oob_score=False
    )

    rf_param_dist = {
        "model__n_estimators": [100, 150, 200, 250, 300],
        "model__max_depth": [5, 10, 15, 20, None],
        "model__min_samples_split": [2, 5, 10, 20],
        "model__min_samples_leaf": [1, 2, 4, 8],
        "model__max_features": ["sqrt", 0.5, 0.8, 1.0]
    }

    rf_random_search = RandomizedSearchCV(
        estimator=rf_search_pipeline,
        param_distributions=rf_param_dist,
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
        verbose=1
    )

    rf_random_search.fit(
        X_eta_train,
        y_eta_train
    )

    print("Best RF parameters:",
          rf_random_search.best_params_)

    print("Best RF CV RMSE:",
          -rf_random_search.best_score_)

    print("Best RF CV RMSE STD:",
          rf_random_search.cv_results_[
              "std_test_score"
          ][rf_random_search.best_index_])
    rf_cv_results = pd.DataFrame(
        rf_random_search.cv_results_
    )

    rf_cv_results["CV_RMSE"] = (
        -rf_cv_results["mean_test_score"]
    )

    rf_cv_results_table = rf_cv_results[
        [
            "params",
            "CV_RMSE",
            "std_test_score",
            "rank_test_score"
        ]
    ].sort_values("rank_test_score")

    print(rf_cv_results_table.to_string(index=False))

    best_rf_pipeline = clone(
        rf_random_search.best_estimator_
    )

    best_rf_pipeline.set_params(
        model__oob_score=True,
        model__n_jobs=-1
    )

    best_rf_pipeline.fit(
        X_eta_train,
        y_eta_train
    )

    best_rf_val_predictions = (
        best_rf_pipeline.predict(X_eta_val)
    )

    best_rf_val_rmse = root_mean_squared_error(
        y_eta_val,
        best_rf_val_predictions
    )

    best_rf_val_r2 = r2_score(
        y_eta_val,
        best_rf_val_predictions
    )

    best_rf_oob_r2 = (
        best_rf_pipeline.named_steps["model"]
        .oob_score_
    )

    rf_improvement = (
        (baseline_val_rmse - best_rf_val_rmse)
        / baseline_val_rmse
    ) * 100

    print("Tuned RF Validation RMSE:", best_rf_val_rmse)

    print("Tuned RF Validation R2:", best_rf_val_r2)

    print("Tuned RF OOB R2:", best_rf_oob_r2)

    print("Improvement over baseline:", rf_improvement)

    rf_comparison = pd.DataFrame([
        {
            "Model": "Initial Random Forest",
            "Validation_RMSE": rf_val_rmse,
            "Validation_R2": rf_val_r2,
            "OOB_R2": rf_oob_r2
        },
        {
            "Model": "Tuned Random Forest",
            "Validation_RMSE": best_rf_val_rmse,
            "Validation_R2": best_rf_val_r2,
            "OOB_R2": best_rf_oob_r2
        }
    ])

    print(rf_comparison.to_string(index=False))

    rf_feature_names = (
        best_rf_pipeline.named_steps["preprocessor"]
        .get_feature_names_out()
    )

    rf_importances = (
        best_rf_pipeline.named_steps["model"]
        .feature_importances_
    )

    rf_importance_table = pd.DataFrame({
        "Feature": rf_feature_names,
        "Impurity_Importance": rf_importances
    })

    rf_importance_table = rf_importance_table.sort_values(
        by="Impurity_Importance",
        ascending=False
    )

    print(rf_importance_table.head(5).to_string(index=False))


    X_rf_val_transformed = (
        best_rf_pipeline[:-1].transform(X_eta_val)
    )

    if hasattr(X_rf_val_transformed, "toarray"):
        X_rf_val_transformed = (
            X_rf_val_transformed.toarray()
        )

    print(X_rf_val_transformed.shape)

    rf_estimator = (
        best_rf_pipeline.named_steps["model"]
    )

    permutation_result = permutation_importance(
        estimator=rf_estimator,
        X=X_rf_val_transformed,
        y=y_eta_val,
        scoring="neg_root_mean_squared_error",
        n_repeats=10,
        random_state=42,
        n_jobs=1
    )

    permutation_table = pd.DataFrame({
        "Feature": rf_feature_names,
        "Permutation_Importance":
            permutation_result.importances_mean,
        "Importance_STD":
            permutation_result.importances_std
    })

    permutation_table = permutation_table.sort_values(
        by="Permutation_Importance",
        ascending=False
    )

    print(
        permutation_table.head(5).to_string(index=False)
    )

    importance_comparison = rf_importance_table.merge(
        permutation_table,
        on="Feature",
        validate="one_to_one"
    )

    print(
        importance_comparison.to_string(index=False)
    )



    xgb_preprocessing_pipeline = Pipeline(steps=[
        ("features", clone(feature_transformer)),
        ("preprocessor", clone(preprocessor))
    ])

    X_xgb_train = (
        xgb_preprocessing_pipeline.fit_transform(
            X_eta_train,
            y_eta_train
        )
    )

    X_xgb_val = (
        xgb_preprocessing_pipeline.transform(
            X_eta_val
        )
    )

    print("XGBoost training shape:", X_xgb_train.shape)

    print("XGBoost validation shape:", X_xgb_val.shape)


    xgb_model = XGBRegressor(
        objective="reg:squarederror",
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="rmse",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1
    )


    xgb_model.fit(
        X_xgb_train,
        y_eta_train,
        eval_set=[
            (X_xgb_train, y_eta_train),
            (X_xgb_val, y_eta_val)
        ],
        verbose=False
    )


    print("XGBoost Best Iteration:",
          xgb_model.best_iteration)

    print("Optimal Number of Boosting Rounds:",
          xgb_model.best_iteration + 1)

    print("Best Validation Score:",
          xgb_model.best_score)


    xgb_val_predictions = xgb_model.predict(
        X_xgb_val
    )

    xgb_val_rmse = root_mean_squared_error(
        y_eta_val,
        xgb_val_predictions
    )

    xgb_val_r2 = r2_score(
        y_eta_val,
        xgb_val_predictions
    )

    xgb_improvement = (
        (baseline_val_rmse - xgb_val_rmse)
        / baseline_val_rmse
    ) * 100

    print("XGBoost Validation RMSE:", xgb_val_rmse)

    print("XGBoost Validation R2:", xgb_val_r2)

    print("Improvement over baseline:", xgb_improvement)
    xgb_pipeline = Pipeline(steps=[
        (
            "features",
            xgb_preprocessing_pipeline.named_steps[
                "features"
            ]
        ),
        (
            "preprocessor",
            xgb_preprocessing_pipeline.named_steps[
                "preprocessor"
            ]
        ),
        ("model", xgb_model)
    ])



    xgb_pipeline_predictions = xgb_pipeline.predict(
        X_eta_val
    )

    assert np.allclose(
        xgb_pipeline_predictions,
        xgb_val_predictions
    )

    print("XGBoost pipeline verification successful")


    tree_model_results = pd.DataFrame([
        {
            "Model": "Random Forest",
            "Validation_RMSE": best_rf_val_rmse,
            "Improvement_Percentage": rf_improvement
        },
        {
            "Model": "XGBoost",
            "Validation_RMSE": xgb_val_rmse,
            "Improvement_Percentage": xgb_improvement
        }
    ])

    model_comparison = pd.concat(
        [
            model_comparison,
            tree_model_results
        ],
        ignore_index=True
    )

    model_comparison = model_comparison.sort_values(
        by="Validation_RMSE"
    ).reset_index(drop=True)

    print(model_comparison.to_string(index=False))

    # Freeze the validation winner before accessing test metrics.
    winning_name = model_comparison.iloc[0]["Model"]
    if winning_name == "Baseline":
        raise RuntimeError("Baseline won; review model selection before test evaluation")
    winning_pipelines = {"Linear Regression": linear_pipeline, "KNN Regression": best_knn_pipeline,
        **best_regularized_models, "Random Forest": best_rf_pipeline, "XGBoost": xgb_pipeline}
    winning_val_rmse = float(model_comparison.iloc[0]["Validation_RMSE"])
    data_version = hashlib.sha256(train_path.read_bytes()).hexdigest()
    logger = ExperimentLogger(data_version)
    log_experiment = logger.log_experiment
    #log baseline
    log_experiment(
        run_id="EXP001",
        model="Baseline",
        params={
            "strategy": "training_mean",
            "mean": float(baseline_val_mean)
        },
        val_rmse=baseline_val_rmse,
        notes="Predicts ETA training subset mean for every order."
    )
    #log linear regression

    log_experiment(
        run_id="EXP002",
        model="Linear Regression",
        params=linear_pipeline.named_steps["model"].get_params(),
        val_rmse=linear_val_rmse,
        notes=f"Ordinary least squares with {len(feature_names)} transformed features."
    )


    #log knn regressor

    selected_k_values = sorted(set([3, 5, 7, best_k]))
    if len(selected_k_values) < 4:
        selected_k_values.append(next(k for k in k_values if k not in selected_k_values))

    run_number = 3

    for i, params in enumerate(
        knn_grid.cv_results_["params"]
    ):

        k = params["model__n_neighbors"]

        if k not in selected_k_values:
            continue

        if k == best_k:
            candidate_val_rmse = knn_val_rmse
        else:
            candidate_pipeline = clone(knn_grid.estimator).set_params(**params)
            candidate_pipeline.fit(X_eta_train, y_eta_train)
            candidate_val_rmse = root_mean_squared_error(y_eta_val, candidate_pipeline.predict(X_eta_val))

        log_experiment(
            run_id=f"EXP{run_number:03d}",
            model="KNN Regression",
            params=params,
            cv_rmse_mean=float(
                -knn_grid.cv_results_["mean_test_score"][i]
            ),
            cv_rmse_std=float(
                knn_grid.cv_results_["std_test_score"][i]
            ),
            val_rmse=candidate_val_rmse,
            notes=f"KNN experiment with k={k}"
        )

        run_number += 1

    #log Ridge, Lasso, Elastic Net

    for _, row in regularized_results_df.iterrows():

        log_experiment(
            run_id=f"EXP{run_number:03d}",
            model=row["Model"],
            params=row["Best_Params"],
            cv_rmse_mean=float(row["CV_RMSE"]),
            cv_rmse_std=float(row["CV_RMSE_STD"]),
            val_rmse=float(row["Validation_RMSE"]),
            notes="Best configuration selected using GridSearchCV."
        )

        run_number += 1

    #log random forests

    log_experiment(
        run_id=f"EXP{run_number:03d}",
        model="Random Forest",
        params=rf_pipeline.named_steps["model"].get_params(),
        val_rmse=rf_val_rmse,
        notes=f"Initial Random Forest. OOB R2={rf_oob_r2:.6f}"
    )

    run_number += 1

    #Tune Random forest
    log_experiment(
        run_id=f"EXP{run_number:03d}",
        model="Random Forest",
        params=best_rf_pipeline.named_steps["model"].get_params(),
        cv_rmse_mean=float(-rf_random_search.best_score_),
        cv_rmse_std=float(
            rf_random_search.cv_results_["std_test_score"][
                rf_random_search.best_index_
            ]
        ),
        val_rmse=best_rf_val_rmse,
        notes=(
            "Best RandomizedSearchCV configuration. "
            f"OOB R2={best_rf_oob_r2:.6f}"
        )
    )

    run_number += 1


    #log xgboost

    log_experiment(
        run_id=f"EXP{run_number:03d}",
        model="XGBoost",
        params={
            "objective": "reg:squarederror",
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "max_depth": 4,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "early_stopping_rounds": 30,
            "eval_metric": "rmse",
            "random_state": 42,
            "best_iteration": int(xgb_model.best_iteration),
            "optimal_boosting_rounds": int(
                xgb_model.best_iteration + 1
            )
        },
        val_rmse=xgb_val_rmse,
        notes="Early stopping on fixed ETA validation split."
    )

    run_number += 1

    experiment_log_path = BASE_PATH / "experiments/experiment_log.csv"
    logger.save(experiment_log_path)
    final_eta_pipeline = clone(winning_pipelines[winning_name])
    optimal_rounds = None
    if winning_name == "XGBoost":
        optimal_rounds = int(xgb_model.best_iteration + 1)
        final_eta_pipeline.set_params(model__n_estimators=optimal_rounds, model__early_stopping_rounds=None)
    assert len(X_train) == len(y_train) == 9568
    assert len(X_test) == len(y_test) == 2392
    final_eta_pipeline.fit(X_train, y_train)
    final_test_predictions = final_eta_pipeline.predict(X_test)

    final_test_rmse = root_mean_squared_error(
        y_test,
        final_test_predictions
    )

    final_test_mae = mean_absolute_error(
        y_test,
        final_test_predictions
    )

    final_test_r2 = r2_score(
        y_test,
        final_test_predictions
    )

    print("Final Test RMSE:", final_test_rmse)
    print("Final Test MAE:", final_test_mae)
    print("Final Test R2:", final_test_r2)


    baseline_test_predictions = np.full(
        len(y_test),
        y_train.mean()
    )

    baseline_test_rmse = root_mean_squared_error(
        y_test,
        baseline_test_predictions
    )

    final_improvement = (
        (baseline_test_rmse - final_test_rmse)
        / baseline_test_rmse
    ) * 100

    success_criterion_met = final_improvement >= 30

    print("Baseline Test RMSE:", baseline_test_rmse)
    print("Final Test RMSE:", final_test_rmse)
    print("Percentage Improvement:", final_improvement)
    print("Success Criterion Met:", success_criterion_met)

    log_experiment(run_id="FINAL", model=winning_name,
        params=final_eta_pipeline.named_steps["model"].get_params(),
        val_rmse=winning_val_rmse, test_rmse=float(final_test_rmse),
        test_mae=float(final_test_mae), test_r2=float(final_test_r2),
        notes=f"Refitted full train; rounds={optimal_rounds}; test improvement={final_improvement:.4f}%")
    experiment_log_df = logger.save(experiment_log_path, final=True)
    segments = analyse(X_test, y_test, final_test_predictions, test, BASE_PATH / "reports/figures")
    model_path = BASE_PATH / "models/eta_pipeline.joblib"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_eta_pipeline, model_path, compress=3)
    model_size_bytes = model_path.stat().st_size
    assert model_size_bytes < 25_000_000
    model_sha256 = hashlib.sha256(model_path.read_bytes()).hexdigest()
    loaded = joblib.load(model_path)  # only our own trusted artifact
    assert np.allclose(loaded.predict(X_train.head(5)), final_eta_pipeline.predict(X_train.head(5)))
    table_dir = BASE_PATH / "reports/eta_tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    for name, table in {"knn_cv": knn_results, "regularized_cv": regularized_cv_table,
        "regularized_best": regularized_results_df, "linear_coefficients": coefficient_table,
        "lasso_zero_coefficients": zero_coefficients, "rf_cv": rf_cv_results_table,
        "rf_comparison": rf_comparison, "rf_importance": importance_comparison,
        "model_comparison": model_comparison}.items():
        table.to_csv(table_dir / (name + ".csv"), index=False)
    write_report(BASE_PATH / "reports/partB_eta_model.md", locals())
    print("Stage 1 completed", model_path, model_size_bytes, model_sha256)


if __name__ == "__main__":
    main()
