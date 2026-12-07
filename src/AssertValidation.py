import pandas as pd 


def validate_orders(df):

        #Check if the duplicate records are available
        assert not df.duplicated().any(),\
        "Duplicate rows are found in cleaned dataset"

        #Check if the expected cities are available in the cleaned data frame
        expected_cities = {'Bengaluru','Mumbai','Pune','Hyderabad','Delhi'}
        actual_cities = set(df['city'].dropna().unique())

        assert expected_cities == actual_cities,(
                f"Unexpected cities are :{actual_cities}")

        #Check if the items is atleast 1.
        assert (df['items'] >= 1 ).all(),\
                "Found order with less than 1 items"

        #Check if the distance km  is positive
        assert (df['distance_km'].isna() | df['distance_km'] >= 0 ).all(),\
                "Distance km is negative"

        #check if order_ts is parsed 
        assert df["order_ts"].notna().all(), \
        "Missing or unparsed order timestamps found"

        # Check timestamp range (inclusive)
        start_date = pd.Timestamp("2026-01-01 00:00")
        end_date = pd.Timestamp("2026-04-30 23:59")

        assert df['order_ts'].between(start_date,end_date,inclusive = "both").all(),\
                "Some timestamps are outside the given dates"

        #check the order_value inr is numeric
        assert pd.api.types.is_numeric_dtype(
        df["order_value_inr"]
        ), "order_value_inr is not numeric"


        # Display the cleaned row count
        print("All assertion checks passed!")
        print("Cleaned row count:", len(df))


