"""Residual analysis using existing predictions, not a second test prediction."""
import numpy as np
import pandas as pd

def analyse(X_test, y_test, predictions, raw_test_df, figure_dir=None):
    residuals = np.asarray(y_test) - predictions
    residual_df = pd.DataFrame({"order_id": X_test.order_id.to_numpy(),
        "city": X_test.city.to_numpy(), "actual": np.asarray(y_test),
        "predicted": predictions, "residual": residuals})
    residual_df = residual_df.merge(raw_test_df[["order_id", "distance_km"]],
        on="order_id", how="left", validate="one_to_one", indicator=True)
    assert residual_df._merge.eq("both").all()
    residual_df = residual_df.drop(columns="_merge")
    residual_df["squared_error"] = residual_df.residual ** 2
    residual_mean = np.mean(residuals)
    residual_std = np.std(residuals, ddof=0)
    print("Residual Mean:", residual_mean)
    print("Residual Standard Deviation:", residual_std)
    city_error_table = (
        residual_df.groupby("city")
        .agg(
            Order_Count=("order_id", "count"),
            MSE=("squared_error", "mean"),
            Residual_Mean=("residual", "mean"),
            Residual_STD=(
                "residual",
                lambda x: x.std(ddof=0)
            )
        )
        .reset_index()
    )

    city_error_table["RMSE"] = np.sqrt(
        city_error_table["MSE"]
    )

    city_error_table = city_error_table.drop(
        columns="MSE"
    )

    city_error_table = city_error_table.sort_values(
        "RMSE",
        ascending=False
    )

    print(city_error_table.to_string(index=False))

    known_distance_df = residual_df[
        residual_df["distance_km"].notna()
    ].copy()

    known_distance_df["distance_band"] = pd.cut(
        known_distance_df["distance_km"],
        bins=[-np.inf, 3, 7, np.inf],
        labels=["Short", "Medium", "Long"]
    )


    distance_error_table = (
        known_distance_df.groupby(
            "distance_band",
            observed=True
        )
        .agg(
            Order_Count=("order_id", "count"),
            MSE=("squared_error", "mean"),
            Residual_Mean=("residual", "mean"),
            Residual_STD=(
                "residual",
                lambda x: x.std(ddof=0)
            )
        )
        .reset_index()
    )

    distance_error_table["RMSE"] = np.sqrt(
        distance_error_table["MSE"]
    )

    distance_error_table = distance_error_table.drop(
        columns="MSE"
    )

    print(distance_error_table.to_string(index=False))


    missing_distance_df = residual_df[
        residual_df["distance_km"].isna()
    ].copy()

    missing_distance_count = len(missing_distance_df)

    if missing_distance_count > 0:

        missing_distance_rmse = np.sqrt(
            missing_distance_df["squared_error"].mean()
        )

        missing_distance_residual_std = (
            missing_distance_df["residual"].std(ddof=0)
        )

        missing_distance_residual_mean = (
            missing_distance_df["residual"].mean()
        )

    else:

        missing_distance_rmse = np.nan
        missing_distance_residual_std = np.nan
        missing_distance_residual_mean = np.nan


    missing_distance_table = pd.DataFrame([{
        "Segment": "Distance Missing",
        "Order_Count": missing_distance_count,
        "RMSE": missing_distance_rmse,
        "Residual_Mean": missing_distance_residual_mean,
        "Residual_STD": missing_distance_residual_std
    }])

    print(missing_distance_table.to_string(index=False))


    assert (
        len(known_distance_df)
        + missing_distance_count
        == len(residual_df)
    )

    assert city_error_table["Order_Count"].sum() == len(y_test)

    assert (
        distance_error_table["Order_Count"].sum()
        + missing_distance_count
        == len(y_test)
    )



    worst_city = city_error_table.loc[
        city_error_table["RMSE"].idxmax()
    ]

    worst_distance_band = distance_error_table.loc[
        distance_error_table["RMSE"].idxmax()
    ]

    print("Least reliable city:", worst_city["city"])

    print("City RMSE:", worst_city["RMSE"])

    print(
        "Least reliable distance band:",
        worst_distance_band["distance_band"]
    )

    print(
        "Distance band RMSE:",
        worst_distance_band["RMSE"]
    )

    return {"residual_mean": residual_mean, "residual_std": residual_std,
        "city": city_error_table, "distance": distance_error_table, "missing": missing_distance_table}
