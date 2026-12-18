import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from scipy.stats import ks_2samp


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE_PATH = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_PATH / "data"
MODELS_DIR = BASE_PATH / "models"

RANDOM_STATE = 42
NUMBER_OF_BINS = 10
EPSILON = 1e-4

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used"
]

WEATHER_CATEGORIES = [
    "clear",
    "rain",
    "heavy_rain",
    "missing"
]


# Feature lineage: engineered feature -> original inputs

FEATURE_LINEAGE = {
    "restaurant_freq": {
        "restaurant_id"
    },

    "hour_sin": {
        "order_ts"
    },

    "hour_cos": {
        "order_ts"
    },

    "distance_peak_hour": {
        "distance_km",
        "order_ts"
    },

    "distance_rain": {
        "distance_km",
        "weather"
    },

    "distance_band": {
        "distance_km"
    }
}


# --------------------------------------------------
# 1. Load reference and current datasets
# --------------------------------------------------

reference = pd.read_csv(DATA_DIR / "train.csv")
current = pd.read_csv(DATA_DIR / "test.csv")

print("=" * 70)
print("ZOMATO ORDER INTELLIGENCE - DRIFT DETECTION")
print("=" * 70)

print(f"Reference rows: {len(reference)}")
print(f"Current rows: {len(current)}")


# --------------------------------------------------
# 2. Identify features used by saved models
# --------------------------------------------------

eta_pipeline = joblib.load(
    MODELS_DIR / "eta_pipeline.joblib"
)

cancel_pipeline = joblib.load(
    MODELS_DIR / "cancel_pipeline.joblib"
)


def get_model_features(pipeline):

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    direct_features = set()

    # Identify directly selected features
    for name, transformer, columns in (
        preprocessor.transformers_
    ):

        if name != "remainder" and transformer != "drop":

            direct_features.update(columns)

    # Include original inputs used indirectly
    all_features = direct_features.copy()

    for feature in direct_features:

        if feature in FEATURE_LINEAGE:

            all_features.update(
                FEATURE_LINEAGE[feature]
            )

    return all_features


eta_features = get_model_features(eta_pipeline)

cancel_features = get_model_features(cancel_pipeline)


def get_feature_status(feature):

    in_eta = feature in eta_features
    in_cancel = feature in cancel_features

    if in_eta and in_cancel:

        return "Both models"

    elif in_eta:

        return "ETA model"

    elif in_cancel:

        return "Cancellation model"

    else:

        return "Not a model feature"



# --------------------------------------------------
# 3. PSI interpretation
# --------------------------------------------------

def classify_drift(psi):

    if psi < 0.1:

        return "No drift"

    elif psi <= 0.2:

        return "Monitor"

    else:

        return "Significant drift"


# --------------------------------------------------
# 4. Calculate PSI from bin counts
# --------------------------------------------------

def calculate_psi(reference_counts, current_counts):

    reference_counts = np.asarray(
        reference_counts,
        dtype=float
    )

    current_counts = np.asarray(
        current_counts,
        dtype=float
    )

    if reference_counts.sum() == 0:
        raise ValueError("Empty reference distribution")

    if current_counts.sum() == 0:
        raise ValueError("Empty current distribution")

    # Convert counts into proportions
    expected_share = (
        reference_counts / reference_counts.sum()
    )

    actual_share = (
        current_counts / current_counts.sum()
    )

    # Add epsilon to empty bins
    expected_share = np.where(
        expected_share == 0,
        EPSILON,
        expected_share
    )

    actual_share = np.where(
        actual_share == 0,
        EPSILON,
        actual_share
    )

    # PSI contribution from each bin
    contributions = (
        (actual_share - expected_share)
        * np.log(actual_share / expected_share)
    )

    return float(np.sum(contributions))


# --------------------------------------------------
# 5. Numerical PSI using reference quantile bins
# --------------------------------------------------

def calculate_numeric_psi(
    reference_values,
    current_values
):

    # Ignore missing numerical values
    reference_values = (
        pd.to_numeric(reference_values)
        .dropna()
        .to_numpy(dtype=float)
    )

    current_values = (
        pd.to_numeric(current_values)
        .dropna()
        .to_numpy(dtype=float)
    )

    if len(reference_values) == 0:
        raise ValueError("Empty numerical reference")

    if len(current_values) == 0:
        raise ValueError("Empty numerical current data")

    # Calculate 11 edges for 10 quantile bins
    quantiles = np.linspace(
        0,
        1,
        NUMBER_OF_BINS + 1
    )

    bin_edges = np.quantile(
        reference_values,
        quantiles
    )

    # Remove duplicate edges
    bin_edges = np.unique(bin_edges)

    # A constant reference has one effective bin
    if len(bin_edges) < 2:

        bin_edges = np.array([
            -np.inf,
            np.inf
        ])

    else:

        # Include values outside the reference range
        bin_edges[0] = -np.inf
        bin_edges[-1] = np.inf

    actual_bins = len(bin_edges) - 1

    # Both datasets use the same reference edges
    reference_counts, _ = np.histogram(
        reference_values,
        bins=bin_edges
    )

    current_counts, _ = np.histogram(
        current_values,
        bins=bin_edges
    )

    assert reference_counts.sum() == len(
        reference_values
    )

    assert current_counts.sum() == len(
        current_values
    )

    psi = calculate_psi(
        reference_counts,
        current_counts
    )

    return psi, actual_bins


# --------------------------------------------------
# 6. Categorical PSI for weather
# --------------------------------------------------

def calculate_weather_psi(
    reference_weather,
    current_weather
):

    # Missing weather is a separate category
    reference_weather = (
        reference_weather.fillna("missing")
    )

    current_weather = (
        current_weather.fillna("missing")
    )

    # Check for unexpected categories
    assert set(reference_weather.unique()).issubset(
        WEATHER_CATEGORIES
    )

    assert set(current_weather.unique()).issubset(
        WEATHER_CATEGORIES
    )

    reference_counts = (
        reference_weather.value_counts()
        .reindex(
            WEATHER_CATEGORIES,
            fill_value=0
        )
    )

    current_counts = (
        current_weather.value_counts()
        .reindex(
            WEATHER_CATEGORIES,
            fill_value=0
        )
    )

    psi = calculate_psi(
        reference_counts.to_numpy(),
        current_counts.to_numpy()
    )

    return psi, len(WEATHER_CATEGORIES)


# --------------------------------------------------
# 7. Calculate KS and PSI for all features
# --------------------------------------------------

def build_drift_table(reference_df, current_df):

    results = []

    for feature in NUMERIC_FEATURES:

        reference_values = (
            reference_df[feature].dropna()
        )

        current_values = (
            current_df[feature].dropna()
        )

        # Two-sample Kolmogorov-Smirnov test
        ks_result = ks_2samp(
            reference_values,
            current_values,
            alternative="two-sided"
        )

        # Population Stability Index
        psi, actual_bins = calculate_numeric_psi(
            reference_values,
            current_values
        )

        results.append({

            "feature": feature,

            "model_usage": get_feature_status(
                feature
            ),

            "reference_count": len(
                reference_values
            ),

            "current_count": len(
                current_values
            ),

            "bins": actual_bins,

            "ks_statistic": float(
                ks_result.statistic
            ),

            "ks_p_value": float(
                ks_result.pvalue
            ),

            "psi": psi,

            "drift_status": classify_drift(psi)
        })

    # Weather: categorical PSI only
    weather_psi, weather_bins = (
        calculate_weather_psi(
            reference_df["weather"],
            current_df["weather"]
        )
    )

    results.append({

        "feature": "weather",

        "model_usage": get_feature_status(
            "weather"
        ),

        "reference_count": len(reference_df),

        "current_count": len(current_df),

        "bins": weather_bins,

        "ks_statistic": np.nan,

        "ks_p_value": np.nan,

        "psi": weather_psi,

        "drift_status": classify_drift(
            weather_psi
        )
    })

    return pd.DataFrame(results)


# --------------------------------------------------
# 8. Create shifted test dataset
# --------------------------------------------------

def create_shifted_dataset(test_df):

    shifted = test_df.copy(deep=True)

    # Change 1: Increase distance by 4 km
    # Missing values remain missing
    shifted["distance_km"] = (
        shifted["distance_km"] + 4
    )

    # Change 2: Increase heavy rain to 25%
    original_heavy_rain = int(
        shifted["weather"]
        .eq("heavy_rain")
        .sum()
    )

    target_heavy_rain = round(
        0.25 * len(shifted)
    )

    additional_rows = (
        target_heavy_rain - original_heavy_rain
    )

    if additional_rows < 0:

        raise ValueError(
            "Heavy rain already exceeds target"
        )

    # Include clear, rain and missing weather
    eligible_mask = (
        shifted["weather"]
        .fillna("missing")
        .ne("heavy_rain")
    )

    eligible_indices = shifted.index[
        eligible_mask
    ].to_numpy()

    rng = np.random.default_rng(
        RANDOM_STATE
    )

    selected_indices = rng.choice(
        eligible_indices,
        size=additional_rows,
        replace=False
    )

    shifted.loc[
        selected_indices,
        "weather"
    ] = "heavy_rain"

    final_heavy_rain = int(
        shifted["weather"]
        .eq("heavy_rain")
        .sum()
    )

    assert final_heavy_rain == target_heavy_rain

    # Verify distance shift
    valid_distance = (
        test_df["distance_km"].notna()
    )

    assert np.allclose(
        shifted.loc[
            valid_distance,
            "distance_km"
        ],
        test_df.loc[
            valid_distance,
            "distance_km"
        ] + 4
    )

    assert shifted["distance_km"].isna().equals(
        test_df["distance_km"].isna()
    )

    print("\n" + "=" * 70)
    print("SIMULATED DRIFT CONFIGURATION")
    print("=" * 70)

    print(
        "Distance increase: 4 km"
    )

    print(
        f"Original heavy rain: "
        f"{original_heavy_rain}"
    )

    print(
        f"Target heavy rain: "
        f"{target_heavy_rain}"
    )

    print(
        f"Additional rows relabelled: "
        f"{additional_rows}"
    )

    print(
        f"Final heavy rain: "
        f"{final_heavy_rain}"
    )

    print(
        f"Final heavy rain share: "
        f"{final_heavy_rain / len(shifted):.4%}"
    )

    print(
        f"Random seed: {RANDOM_STATE}"
    )

    return shifted


# --------------------------------------------------
# 9. Scenario A - Normal test data
# --------------------------------------------------

normal_results = build_drift_table(
    reference,
    current
)

print("\n" + "=" * 70)
print("SCENARIO A - REFERENCE VS NORMAL TEST DATA")
print("=" * 70)

print(
    normal_results.to_markdown(
        index=False,
        floatfmt=".6g"
    )
)


# --------------------------------------------------
# 10. Scenario B - Shifted test data
# --------------------------------------------------

shifted_current = create_shifted_dataset(
    current
)

shifted_results = build_drift_table(
    reference,
    shifted_current
)

print("\n" + "=" * 70)
print("SCENARIO B - REFERENCE VS SHIFTED TEST DATA")
print("=" * 70)

print(
    shifted_results.to_markdown(
        index=False,
        floatfmt=".6g"
    )
)


# --------------------------------------------------
# 11. Weather distribution comparison
# --------------------------------------------------

weather_table = pd.DataFrame({

    "reference": (
        reference["weather"]
        .fillna("missing")
        .value_counts()
    ),

    "normal_test": (
        current["weather"]
        .fillna("missing")
        .value_counts()
    ),

    "shifted_test": (
        shifted_current["weather"]
        .fillna("missing")
        .value_counts()
    )

}).reindex(WEATHER_CATEGORIES).fillna(0)

weather_table = weather_table.astype(int)

weather_table["reference_share"] = (
    weather_table["reference"] / len(reference)
)

weather_table["normal_share"] = (
    weather_table["normal_test"] / len(current)
)

weather_table["shifted_share"] = (
    weather_table["shifted_test"]
    / len(shifted_current)
)

print("\n" + "=" * 70)
print("WEATHER DISTRIBUTION COMPARISON")
print("=" * 70)

print(
    weather_table.to_markdown(
        floatfmt=".6f"
    )
)


# --------------------------------------------------
# 12. Verification assertions
# --------------------------------------------------

assert len(normal_results) == 7
assert len(shifted_results) == 7

assert len(reference) == 9568
assert len(current) == 2392

assert reference["weather"].isna().sum() == 193

assert current["weather"].isna().sum() == 46

assert current["weather"].eq(
    "heavy_rain"
).sum() == 184

assert shifted_current["weather"].eq(
    "heavy_rain"
).sum() == 598

for results in [normal_results, shifted_results]:

    promo_row = results.loc[
        results["feature"] == "promo_used"
    ].iloc[0]

    assert promo_row["bins"] == 1

    assert np.isclose(
        promo_row["psi"],
        0
    )

    assert results["psi"].ge(0).all()

# Unchanged features should have identical PSI
unchanged_features = [
    "items",
    "order_value_inr",
    "prep_time_min",
    "rider_load",
    "promo_used"
]

for feature in unchanged_features:

    normal_psi = normal_results.loc[
        normal_results["feature"] == feature,
        "psi"
    ].iloc[0]

    shifted_psi = shifted_results.loc[
        shifted_results["feature"] == feature,
        "psi"
    ].iloc[0]

    assert np.isclose(
        normal_psi,
        shifted_psi
    )


print("\nFEATURE LINEAGE VERIFICATION")

print("\nETA model features:")
print(sorted(eta_features))

print("\nCancellation model features:")
print(sorted(cancel_features))

print("\nIndirect feature verification:")

for feature in ["restaurant_id", "order_ts"]:

    print(
        f"{feature}: "
        f"{get_feature_status(feature)}"
    )

for features in [eta_features, cancel_features]:

    assert "restaurant_id" in features
    assert "order_ts" in features

print("PASS: Indirect feature dependencies identified")

# --------------------------------------------------
# 13. Drift summary
# --------------------------------------------------

print("\n" + "=" * 70)
print("DRIFT SUMMARY")
print("=" * 70)

for scenario, results in [
    ("Normal", normal_results),
    ("Shifted", shifted_results)
]:

    print(f"\n{scenario} scenario:")

    print(
        results["drift_status"]
        .value_counts()
        .to_string()
    )

    significant = results.loc[
        results["drift_status"]
        == "Significant drift",
        "feature"
    ].tolist()

    print(
        f"Significant drift features: "
        f"{significant}"
    )


# --------------------------------------------------
# 14. Retraining rule
# --------------------------------------------------

print("\n" + "=" * 70)
print("RETRAINING RULE")
print("=" * 70)

print(
    "Investigate significant PSI drift above 0.2 "
    "and initiate retraining when sustained drift "
    "is accompanied by degraded model performance."
)

print(
    "Deploy the retrained challenger only after "
    "it passes the data-quality, model-performance "
    "and output-validation release gates."
)

print("\n" + "=" * 70)
print("ALL DRIFT VERIFICATION TESTS PASSED")
print("=" * 70)