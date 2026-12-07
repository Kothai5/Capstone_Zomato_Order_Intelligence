import pandas as pd
import numpy as np

def merge_analysis(train_imputed,df_restaurant,df_customer):

    #Merge the train dataset with restaurants
    merged_df_1 = pd.merge(train_imputed, df_restaurant, on = 'restaurant_id', how = 'left', 
                        indicator ='_merge_restaurant')
    assert (merged_df_1["_merge_restaurant"] != "left_only").all(),\
                    "Some orders do not have a matching restaurants"

    print("Restaurants merged successfully")

    #Merge the first merged df with customers

    #Drop the city column as its duplicate 
    customers_for_merge = df_customer.drop(columns = 'city')

    merged_df  = pd.merge(merged_df_1,customers_for_merge,on = 'customer_id',how ='left'
                                ,indicator = '_merge_customer')

    assert (merged_df["_merge_customer"] != "left_only").all(),\
                "Some orders do not have a matching customer"

    print("Customer merged successfully")

    #Use groupby and agg to create table A
    city_weather_summary = (
        merged_df
        .groupby(["city", "weather"])
        .agg(
            mean_delivery_time_min=(
                "delivery_time_min", "mean"
            ),
            order_count=(
                "order_id", "count"
            ),
            cancellation_rate=(
                "cancelled", "mean"
            )
        )
        .reset_index()
    )

    # Convert cancellation rate into percentage
    city_weather_summary["cancellation_rate"] = (
        city_weather_summary["cancellation_rate"] * 100
    )

    city_weather_summary["cancellation_rate"] *= 100

# Table B: Percentage of delivery times above 60
    merged_df["delivery_above_60"] = (
        merged_df["delivery_time_min"] > 60
    )

    city_delivery_summary = (
        merged_df.groupby("city")
        .agg(
            total_orders=("order_id", "count"),
            orders_above_60=("delivery_above_60", "sum")
        )
        .reset_index()
    )

    city_delivery_summary["percentage_above_60"] = (
        city_delivery_summary["orders_above_60"] /
        city_delivery_summary["total_orders"] * 100
    )

    return merged_df, city_weather_summary, city_delivery_summary

def numpy_analysis(df,city_weather_summary,city_delivery_summary):
    # Convert to numpy arrays
    delivery = df['delivery_time_min'].to_numpy(dtype = float)
    weather = df['weather'].to_numpy()
    city = df['city'].to_numpy()

    cities = np.sort(np.unique(city))
    weathers = np.sort(np.unique(weather))

    city_mask = city[:, np.newaxis] == cities[np.newaxis, :]

    # Identify orders with delivery time above 60 minutes
    above_60 = delivery > 60

    # Count orders above 60 for each city
    orders_above_60 = (
        city_mask & above_60[:, np.newaxis]
    ).sum(axis=0)

    # Count total orders for each city
    total_orders = city_mask.sum(axis=0)

    # Calculate percentage
    numpy_percentage = (
        orders_above_60 / total_orders
    ) * 100


    # --------------------------------------------------
    # TASK 6(b): 5 x 3 mean delivery time matrix
    # --------------------------------------------------

    # Create city Boolean masks: shape (number of orders, 5)
    city_mask = city[:, np.newaxis] == cities[np.newaxis, :]

    # Create weather Boolean masks: shape (number of orders, 3)
    weather_mask = (
        weather[:, np.newaxis] == weathers[np.newaxis, :]
    )

    # Combine masks using broadcasting
    # Result shape: (number of orders, 5, 3)
    combination_mask = (
        city_mask[:, :, np.newaxis] &
        weather_mask[:, np.newaxis, :]
    )

    # Sum delivery times for each city-weather combination
    delivery_sums = np.where(
        combination_mask,
        delivery[:, np.newaxis, np.newaxis],
        0
    ).sum(axis=0)

    # Count orders for each combination
    combination_counts = combination_mask.sum(axis=0)

    assert (combination_counts > 0).all(), (
        "At least one city-weather combination has no orders"
    )

    # Calculate mean delivery time
    numpy_mean_matrix = delivery_sums / combination_counts


    # --------------------------------------------------
    # STEP 3: Compare NumPy results with Pandas results
    # --------------------------------------------------

    # Compare percentage above 60 minutes
    pandas_percentage = (
        city_delivery_summary
        .set_index("city")
        .reindex(cities)["percentage_above_60"]
        .to_numpy(dtype=float)
    )

    assert np.allclose(
        numpy_percentage,
        pandas_percentage,
        atol=1e-6,
        rtol=0
    ), "NumPy percentage results do not match Pandas results"


    # Compare 5 x 3 mean delivery time matrix
    pandas_mean_matrix = (
        city_weather_summary
        .pivot(
            index="city",
            columns="weather",
            values="mean_delivery_time_min"
        )
        .reindex(index=cities, columns=weathers)
        .to_numpy(dtype=float)
    )

    assert np.allclose(
        numpy_mean_matrix,
        pandas_mean_matrix,
        atol=1e-6,
        rtol=0
    ), "NumPy mean matrix does not match Pandas results"


    # --------------------------------------------------
    # STEP 4: Display results
    # --------------------------------------------------

    percentage_table = pd.DataFrame({
        "city": cities,
        "numpy_percentage_above_60": numpy_percentage
    })

    mean_matrix_table = pd.DataFrame(
        numpy_mean_matrix,
        index=cities,
        columns=weathers
    )

    print("\nNumPy percentage of orders above 60 minutes:")
    print(percentage_table.to_string(index=False))

    print("\nNumPy 5 x 3 mean delivery time matrix:")
    print(mean_matrix_table)

    print("\nBoth NumPy calculations match Pandas within 1e-6!")

    return percentage_table, mean_matrix_table




