"""Importable feature engineering; no training at import time."""
from pathlib import Path
from functools import lru_cache
import pandas as pd
import numpy as np
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

BASE_PATH = Path(__file__).resolve().parents[1]

@lru_cache(maxsize=1)
def load_restaurants():
    return pd.read_csv(BASE_PATH / "data/raw/restaurants.csv")

def build_features(df,freq_counts):
    df = df.copy()
    restaurants = load_restaurants()
    # Keep order-level columns authoritative when names overlap.
    restaurants = restaurants.drop(columns=[c for c in restaurants.columns
        if c != "restaurant_id" and c in df.columns])
    df = df.merge(restaurants, on="restaurant_id", how="left", validate="many_to_one", indicator="_restaurant_match")
    # Unseen IDs retain order fields; frequency encoding defaults to zero.
    df = df.drop(columns="_restaurant_match")
    df['order_hour'] = pd.to_datetime(df['order_ts']).dt.hour
    df['is_peak_hour'] = np.where((df['order_hour'] >= 19) & (df['order_hour'] <= 21),1,0)
    #Create cylinical features
    df['hour_sin']= np.sin(2 * np.pi * df['order_hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['order_hour'] / 24)
    df['restaurant_freq'] = df['restaurant_id'].map(freq_counts).fillna(0)
    df['distance_peak_hour'] = df['distance_km'] * df['is_peak_hour']
    df['rain_indicator'] = df['weather'].isin (['rain','heavy_rain']).astype(int)
    df['distance_rain'] = (df['distance_km'] * df['rain_indicator']).where(df['weather'].notna())
    df["distance_band"] = pd.cut(
    df["distance_km"],
    bins=[-float("inf"), 3, 7, float("inf")],
    labels=["Short", "Medium", "Long"])
    return df

numeric_features = [
    "distance_km",
    "prep_time_min",
    "rider_load",
    "restaurant_freq",
    "distance_peak_hour",
    "distance_rain",
    "hour_sin",
    "hour_cos"
]

categorical_features = [
    "city",
    "weather",
    "distance_band"
]

def make_preprocessor(drop="first"):
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(
                drop=drop,
         
       handle_unknown="ignore"
            ))
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ],
        remainder="drop"
    )
    return preprocessor

def make_feature_transformer(freq_counts):
    return FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
