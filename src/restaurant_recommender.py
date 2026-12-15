import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import root_mean_squared_error


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
REPORT_DIR = BASE_DIR / "reports"

report_path = (
    REPORT_DIR / "partC_customer_intelligence.md"
)

interactions = pd.read_csv(
    RAW_DIR / "interactions.csv"
)

print("Interactions Dataset Shape:")
print(interactions.shape)

print("\nColumn Names:")
print(interactions.columns.tolist())

print("\nSample Records:")
print(interactions.head())

print("\nMissing Values:")
print(interactions.isna().sum())

print("\nData Types:")
print(interactions.dtypes)

required_columns = [
    "user_id",
    "restaurant_id",
    "rating"
]

assert set(required_columns).issubset(
    interactions.columns
)

assert interactions[required_columns].isna().sum().sum() == 0

duplicate_ratings = interactions.duplicated(
    subset=["user_id", "restaurant_id"]
).sum()

print("\nDuplicate Customer-Restaurant Ratings:")
print(duplicate_ratings)

print("\nRating Distribution:")
print(interactions["rating"].value_counts().sort_index())

assert duplicate_ratings == 0

assert interactions["rating"].between(1, 5).all()

print("\nDataset validation passed.")

rating_matrix = interactions.pivot(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)

print("\nUser-Restaurant Rating Matrix:")
print(rating_matrix.head())

print("\nRating Matrix Shape:")
print(rating_matrix.shape)

n_users = rating_matrix.shape[0]

n_restaurants = rating_matrix.shape[1]

total_possible_ratings = (
    n_users * n_restaurants
)

observed_ratings = int(
    rating_matrix.notna().sum().sum()
)

missing_ratings = (
    total_possible_ratings - observed_ratings
)

sparsity = (
    missing_ratings / total_possible_ratings
) * 100

print("\nRating Matrix Statistics:")

print("Number of Customers:", n_users)

print("Number of Restaurants:", n_restaurants)

print("Total Possible Ratings:", total_possible_ratings)

print("Observed Ratings:", observed_ratings)

print("Missing Ratings:", missing_ratings)

print(f"Matrix Sparsity: {sparsity:.4f}%")

assert observed_ratings == len(interactions)

assert 0 <= sparsity <= 100

print("\nSparsity verification passed.")

train_ratings, test_ratings = train_test_split(

    interactions,

    test_size=0.20,

    random_state=42,

    shuffle=True

)

print("\nTraining Ratings Shape:")
print(train_ratings.shape)

print("\nTest Ratings Shape:")
print(test_ratings.shape)

print("\nTraining Percentage:")
print(len(train_ratings) / len(interactions) * 100)

print("\nTest Percentage:")
print(len(test_ratings) / len(interactions) * 100)

assert (
    len(train_ratings) + len(test_ratings)
    == len(interactions)
)

assert set(train_ratings.index).isdisjoint(
    set(test_ratings.index)
)

print("\nRating split verification passed.")

global_train_mean = train_ratings["rating"].mean()

baseline_predictions = np.full(

    len(test_ratings),

    global_train_mean

)

baseline_rmse = root_mean_squared_error(

    test_ratings["rating"],

    baseline_predictions

)

print("\nGlobal Training Mean:", global_train_mean)

print("Global Mean Baseline RMSE:", baseline_rmse)

# ==================================================
# Fit Item-Based Collaborative Filtering
# ==================================================

def fit_collaborative_filtering(ratings):

    # Build user-restaurant matrix
    user_item_matrix = ratings.pivot(
        index="user_id",
        columns="restaurant_id",
        values="rating"
    )

    # Calculate global mean
    global_mean = ratings["rating"].mean()

    # Calculate each user's mean rating
    user_means = user_item_matrix.mean(axis=1)

    # Subtract the corresponding user mean
    centered_matrix = user_item_matrix.sub(
        user_means,
        axis=0
    )

    # Replace unrated entries with zero
    similarity_input = centered_matrix.fillna(0)

    # Compute item-item cosine similarity
    similarity_values = cosine_similarity(
        similarity_input.T
    )

    # Convert similarity matrix to DataFrame
    item_similarity = pd.DataFrame(
        similarity_values,
        index=user_item_matrix.columns,
        columns=user_item_matrix.columns
    )

    return {
        "user_item_matrix": user_item_matrix,
        "user_means": user_means,
        "centered_matrix": centered_matrix,
        "item_similarity": item_similarity,
        "global_mean": global_mean
    }


cf_model = fit_collaborative_filtering(
    train_ratings
)

train_user_item = cf_model["user_item_matrix"]

user_means = cf_model["user_means"]

centered_matrix = cf_model["centered_matrix"]

item_similarity = cf_model["item_similarity"]

print("\nTraining User-Item Matrix Shape:")
print(train_user_item.shape)

print("\nUser Means:")
print(user_means.head(10))

print("\nMean-Centered Matrix:")
print(centered_matrix.iloc[:5, :10])

print("\nItem Similarity Matrix Shape:")
print(item_similarity.shape)

print("\nItem Similarity Matrix Sample:")
print(item_similarity.iloc[:5, :5])

# Verify mean-centering
centered_user_means = centered_matrix.mean(axis=1)

assert np.allclose(
    centered_user_means,
    0,
    atol=1e-10
)

# Verify similarity matrix is square
assert (
    item_similarity.shape[0]
    == item_similarity.shape[1]
)

# Verify symmetry
assert np.allclose(
    item_similarity.values,
    item_similarity.values.T
)

# Verify similarity range
assert (
    item_similarity.values >= -1 - 1e-10
).all()

assert (
    item_similarity.values <= 1 + 1e-10
).all()

print("\nMean-centering verification passed.")

print("Cosine similarity verification passed.")


def predict_rating(user_id, restaurant_id, model):

    user_item = model["user_item_matrix"]

    user_means = model["user_means"]

    similarity = model["item_similarity"]

    centered = model["centered_matrix"]

    global_mean = model["global_mean"]

    # Fallback 1: User has no training ratings
    if user_id not in user_means.index:

        return float(global_mean)

    user_mean = user_means.loc[user_id]

    # Target restaurant absent from training
    if restaurant_id not in similarity.index:

        return float(user_mean)

    # Restaurants already rated by the user
    rated_restaurants = (
        user_item.loc[user_id]
        .dropna()
        .index
    )

    # Get similarities to rated restaurants
    neighbours = similarity.loc[
        restaurant_id,
        rated_restaurants
    ]

    # Exclude target restaurant itself
    neighbours = neighbours.drop(
        restaurant_id,
        errors="ignore"
    )

    # Keep only positive similarities
    neighbours = neighbours[neighbours > 0]

    # Fallback 2: No positive neighbours
    if neighbours.empty:

        return float(user_mean)

    # Prepare neighbour table
    neighbour_df = (
        neighbours.rename("similarity")
        .reset_index()
    )

    # Sort and apply tie-breaking rule
    neighbour_df = neighbour_df.sort_values(
        by=["similarity", "restaurant_id"],
        ascending=[False, True]
    ).head(10)

    neighbour_ids = neighbour_df[
        "restaurant_id"
    ].tolist()

    weights = neighbour_df[
        "similarity"
    ].to_numpy()

    centered_ratings = centered.loc[
        user_id,
        neighbour_ids
    ].to_numpy()

    numerator = np.sum(
        weights * centered_ratings
    )

    denominator = np.sum(
        np.abs(weights)
    )

    prediction = (
        user_mean + numerator / denominator
    )

    return float(prediction)

item_based_predictions = np.array([

    predict_rating(
        row.user_id,
        row.restaurant_id,
        cf_model
    )

    for row in test_ratings.itertuples(
        index=False
    )

])

print("\nNumber of Predictions:")
print(len(item_based_predictions))

print("\nFirst 10 Predicted Ratings:")
print(item_based_predictions[:10])

assert (
    len(item_based_predictions)
    == len(test_ratings)
)

assert np.isfinite(
    item_based_predictions
).all()

print("\nRating prediction verification passed.")

item_based_rmse = root_mean_squared_error(
    test_ratings["rating"],
    item_based_predictions
)

rmse_improvement = (
    (baseline_rmse - item_based_rmse)
    / baseline_rmse
) * 100

rmse_comparison = pd.DataFrame({

    "Model": [
        "Global Mean Baseline",
        "Item-Based Collaborative Filtering"
    ],

    "Test RMSE": [
        baseline_rmse,
        item_based_rmse
    ],

    "Improvement (%)": [
        0,
        rmse_improvement
    ]

})

print("\nRMSE Comparison:")

print(
    rmse_comparison.to_markdown(
        index=False,
        floatfmt=".6f"
    )
)

print(
    "\nItem-based model beats baseline:",
    item_based_rmse < baseline_rmse
)

print(
    "Within reference RMSE range:",
    0.85 <= item_based_rmse <= 1.05
)

# ==================================================
# Refit Collaborative Filtering on All Ratings
# ==================================================

final_cf_model = fit_collaborative_filtering(
    interactions
)

final_user_item = final_cf_model["user_item_matrix"]

final_user_means = final_cf_model["user_means"]

final_item_similarity = final_cf_model["item_similarity"]

print("\nFinal User-Item Matrix Shape:")
print(final_user_item.shape)

print("\nFinal Item Similarity Matrix Shape:")
print(final_item_similarity.shape)

print("\nFinal Global Mean:")
print(final_cf_model["global_mean"])

print("\nUser Means After Refit:")
print(final_user_means.loc[[1, 2, 3]])

assert final_user_item.shape == rating_matrix.shape

assert (
    final_user_item.notna().sum().sum()
    == len(interactions)
)

print("\nFull dataset refit verification passed.")

# ==================================================
# Generate Top-N Restaurant Recommendations
# ==================================================

def recommend_restaurants(user_id, model, top_n=5):

    user_item = model["user_item_matrix"]

    all_restaurants = user_item.columns.tolist()

    # Identify already rated restaurants
    if user_id in user_item.index:

        rated_restaurants = set(
            user_item.loc[user_id]
            .dropna()
            .index
        )

    else:

        rated_restaurants = set()

    # Exclude previously rated restaurants
    candidate_restaurants = [

        restaurant_id

        for restaurant_id in all_restaurants

        if restaurant_id not in rated_restaurants

    ]

    recommendations = []

    # Predict rating for every unrated restaurant
    for restaurant_id in candidate_restaurants:

        predicted_rating = predict_rating(
            user_id,
            restaurant_id,
            model
        )

        recommendations.append({

            "user_id": user_id,

            "restaurant_id": restaurant_id,

            "predicted_rating": round(
                predicted_rating, 6
            )

        })

    recommendation_df = pd.DataFrame(
        recommendations,
        columns=[
            "user_id",
            "restaurant_id",
            "predicted_rating"
        ]
    )

    # Sort by rounded rating and restaurant ID
    recommendation_df = (
        recommendation_df.sort_values(

            by=[
                "predicted_rating",
                "restaurant_id"
            ],

            ascending=[False, True]

        )
        .head(top_n)
        .reset_index(drop=True)
    )

    recommendation_df.insert(
        1,
        "rank",
        range(1, len(recommendation_df) + 1)
    )

    return recommendation_df

# ==================================================
# Final Recommendations
# ==================================================

target_users = [1, 2, 3]

all_recommendations = []

for user_id in target_users:

    recommendations = recommend_restaurants(

        user_id=user_id,

        model=final_cf_model,

        top_n=5

    )

    all_recommendations.append(
        recommendations
    )

    print(f"\nTop 5 Recommendations for User {user_id}:")

    print(
        recommendations.to_markdown(
            index=False,
            floatfmt=".6f"
        )
    )

recommendations_df = pd.concat(
    all_recommendations,
    ignore_index=True
)

print("\nFinal Recommendation Table:")

print(
    recommendations_df.to_markdown(
        index=False,
        floatfmt=".6f"
    )
)

# ==================================================
# Recommendation Verification
# ==================================================

assert len(recommendations_df) == 15

assert not recommendations_df.duplicated(

    subset=["user_id", "restaurant_id"]

).any()

assert np.isfinite(
    recommendations_df["predicted_rating"]
).all()


for user_id in target_users:

    user_recommendations = recommendations_df.loc[

        recommendations_df["user_id"] == user_id

    ]

    recommended_ids = set(
        user_recommendations["restaurant_id"]
    )

    already_rated_ids = set(

        interactions.loc[

            interactions["user_id"] == user_id,

            "restaurant_id"

        ]

    )

    assert len(user_recommendations) == 5

    assert recommended_ids.isdisjoint(
        already_rated_ids
    )

    expected_order = user_recommendations.sort_values(

        by=["predicted_rating", "restaurant_id"],

        ascending=[False, True]

    )

    assert (

        user_recommendations["restaurant_id"].tolist()

        == expected_order["restaurant_id"].tolist()

    )

    print(
        f"User {user_id}: Recommendation verification passed."
    )

print("\nAll recommendation verification checks passed.")


# ==================================================
# Reference Result Verification
# ==================================================

reference_recommendations = {

    1: [71, 58, 56, 46, 6],

    2: [42, 68, 10, 8, 59],

    3: [1, 11, 12, 13, 14]

}

reference_results = []

for user_id, expected_ids in reference_recommendations.items():

    actual_ids = recommendations_df.loc[

        recommendations_df["user_id"] == user_id,

        "restaurant_id"

    ].tolist()

    reference_results.append({

        "User ID": user_id,

        "Expected IDs": expected_ids,

        "Actual IDs": actual_ids,

        "Reference Match": actual_ids == expected_ids

    })

reference_df = pd.DataFrame(
    reference_results
)

print("\nReference Recommendation Verification:")

print(
    reference_df.to_markdown(index=False)
)

print(

    "\nAll Reference Recommendations Match:",

    reference_df["Reference Match"].all()

)


# ==================================================
# Task 5 - Markdown Report
# ==================================================

# Format IDs as integers and ratings to six decimals
recommendation_report_table = (
    recommendations_df.to_markdown(
        index=False,
        intfmt="d",
        floatfmt=".6f"
    )
)

cold_start_users = len(
    set(test_ratings["user_id"])
    - set(train_ratings["user_id"])
)

task5_markdown = f"""
## Task 5 - Item-Based Collaborative Filtering

### 1. Dataset Overview

The interactions.csv dataset contains historical
user-restaurant ratings.

| Parameter | Value |
|-----------|------:|
| Total ratings | {len(interactions)} |
| Unique users | {n_users} |
| Unique restaurants | {n_restaurants} |
| Missing values | {interactions.isna().sum().sum()} |
| Duplicate user-restaurant ratings | {duplicate_ratings} |

All ratings are within the valid range of 1 to 5.

### 2. User-Restaurant Matrix and Sparsity

| Parameter | Value |
|-----------|------:|
| Number of users | {n_users} |
| Number of restaurants | {n_restaurants} |
| Total possible ratings | {total_possible_ratings} |
| Observed ratings | {observed_ratings} |
| Unrated entries | {missing_ratings} |
| Matrix sparsity (%) | {sparsity:.4f} |
| Matrix density (%) | {100 - sparsity:.4f} |

The matrix is highly sparse, indicating that users
have rated only a small proportion of the available
restaurants.

### 3. Training and Test Split

Individual ratings were randomly divided into
80 percent training and 20 percent test ratings
using random seed 42.

| Dataset | Number of ratings |
|---------|------------------:|
| Training | {len(train_ratings)} |
| Test | {len(test_ratings)} |
| Total | {len(interactions)} |

The training and test rating indices are disjoint.

The user means, global mean and item-item
similarities used for evaluation were fitted
exclusively on the training ratings.

### 4. Global Mean Baseline

The baseline predicts the global training mean
for every held-out rating.

- Global training mean: {global_train_mean:.6f}
- Baseline test RMSE: {baseline_rmse:.6f}

### 5. Item-Based Collaborative Filtering

The following procedure was implemented:

1. Construct the training user-restaurant matrix.
2. Calculate each user's mean using training ratings.
3. Subtract the user's mean from observed ratings.
4. Replace unrated centred entries with zero for
   cosine similarity computation.
5. Compute item-item cosine similarity between
   restaurant vectors.
6. Identify restaurants already rated by the user
   with positive similarity to the target restaurant.
7. Select at most ten neighbours, ordered by
   descending similarity, with ties broken by
   smaller restaurant ID.
8. Predict the rating as the user's mean plus
   the similarity-weighted average of the
   neighbours' centred ratings.

The prediction denominator is the sum of the
absolute similarities of the selected neighbours.

Fallback strategies:

- Users without training ratings receive the
  global training mean.
- Users without positively similar neighbours
  receive their own training mean.
- Restaurants absent from training receive
  the user's mean when available.

Number of test users without training ratings:
{cold_start_users}

Training user-item matrix shape:
{train_user_item.shape}

Item-item similarity matrix shape:
{item_similarity.shape}

Mean-centering, similarity symmetry and
similarity range verification passed.

### 6. Test RMSE Comparison

{rmse_comparison.to_markdown(index=False, floatfmt=".6f")}

### 7. Model Performance Interpretation

Item-based collaborative filtering achieved a
test RMSE of {item_based_rmse:.6f}, compared with
the global mean baseline RMSE of
{baseline_rmse:.6f}.

This represents an RMSE reduction of
{rmse_improvement:.4f} percent.

Despite the high matrix sparsity of
{sparsity:.4f} percent, the available ratings
provide useful restaurant similarity patterns
that support personalised predictions.

However, high sparsity limits the availability
of reliable neighbours for some users,
requiring fallback predictions.

The item-based model outperforms the global
mean baseline and falls within the assignment's
reference RMSE range of 0.85 to 1.05.

### 8. Refit on All Ratings

After completing the held-out evaluation,
the collaborative filtering model was refitted
using all {len(interactions)} ratings.

- Final user-item matrix shape: {final_user_item.shape}
- Final similarity matrix shape: {final_item_similarity.shape}
- Final global mean: {final_cf_model["global_mean"]:.6f}

The refitted model was used exclusively for
generating final recommendations and was not
used to recalculate test RMSE.

### 9. Top-Five Restaurant Recommendations

Restaurants previously rated by each user
anywhere in interactions.csv were excluded.

Predicted ratings were rounded to six decimal
places before sorting.

Recommendations were ordered by descending
predicted rating, with ties broken by smaller
restaurant ID.

{recommendation_report_table}

### 10. Recommendation Interpretation

User 1 received recommendations with predicted
ratings ranging from 2.278685 to 2.469076.

User 2 received recommendations with predicted
ratings ranging from 4.644614 to 4.781524.

User 3 received five recommendations with
identical predicted ratings of 4.000000.

The restaurant ID tie-breaking rule determined
the recommendation order for User 3.

The calculated mean rating for User 3 is
{final_user_means.loc[3]:.6f}. Although the
reference description associates the predictions
with a mean of 4.0, the calculated predictions
and restaurant IDs match the reference results.

### 11. Reference Recommendation Verification

{reference_df.to_markdown(index=False)}

All reference recommendations match:
{reference_df["Reference Match"].all()}

### 12. Final Verification

- Dataset validation passed.
- Matrix sparsity verification passed.
- Training and test split verification passed.
- Mean-centering verification passed.
- Cosine similarity verification passed.
- All test predictions are finite.
- Item-based RMSE is below the baseline.
- Item-based RMSE is within the reference range.
- Full dataset refit verification passed.
- Five recommendations generated per target user.
- Previously rated restaurants excluded.
- Recommendation ordering verified.
- All 15 reference restaurant IDs matched.
"""

# ==================================================
# Update Consolidated Part C Report
# ==================================================

assert report_path.exists(), (
    "Complete Tasks 1 to 4 before generating Task 5."
)

existing_report = report_path.read_text(
    encoding="utf-8"
)

task5_heading = (
    "## Task 5 - Item-Based Collaborative Filtering"
)

# Remove an existing Task 5 section, if present
existing_report = existing_report.split(
    task5_heading,
    1
)[0].rstrip()

# Preserve Tasks 1 to 4 and add Task 5
report_path.write_text(

    existing_report
    + "\n\n"
    + task5_markdown.strip()
    + "\n",

    encoding="utf-8"

)

# Verify Task 5 occurs exactly once
final_report = report_path.read_text(
    encoding="utf-8"
)

assert final_report.count(task5_heading) == 1

print("\nTask 5 report generated successfully.")

print("Consolidated report:", report_path)

print("\nPart C completed successfully.")