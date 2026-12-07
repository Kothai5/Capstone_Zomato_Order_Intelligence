import pandas as pd
import numpy as np

def merge_analysis(train_imputed,df_restaurant,df_customer):

    #Merge the train dataset with restaurants
    merged_df = pd.merge(train_imputed, df_restaurant, on = 'restaurant_id', how = 'left', 
                        indicator ='_merge_restaurant')
    assert (merged_df["_merge_restaurant"] != "left_only").all(),\
                    "Some orders do not have a matching restaurants"

    print("Restaurants merged successfully")

    #Merge the first merged df with customers

    #Drop the city column as its duplicate 
    customers_for_merge = df_customer.drop(columns = 'city')

    final_merged_df  = pd.merge(merged_df,customers_for_merge,on = 'customer_id',how ='left'
                                ,indicator = '_merge_customer')

    assert (final_merged_df["_merge_customer"] != "left_only").all(),\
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

    print(city_weather_summary)

#



