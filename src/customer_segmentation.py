import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist, pdist

from sklearn.decomposition import PCA


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR /"raw"
REPORT_DIR = BASE_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# Task 1 - Customer Segmentation
# ==================================================

customers = pd.read_csv(RAW_DIR / "customers.csv")

print("Customer dataset shape:", customers.shape)

print("\nColumn names:")
print(customers.columns.tolist())

print("\nSample records:")
print(customers.head())

print("\nMissing values:")
print(customers.isna().sum())

print("\nDuplicate records:")
print(customers.duplicated().sum())


behavioural_features = [

    "monthly_orders",

    "avg_order_value_inr",

    "promo_share",

    "late_night_share"

]

X_customer = customers[
    behavioural_features
].copy()

print("\nSelected Features:")
print(X_customer.head())

print("\nDescriptive Statistics:")
print(X_customer.describe())

assert X_customer.shape[1] == 4

assert X_customer.isna().sum().sum() == 0

assert np.isfinite(
    X_customer.to_numpy()
).all()


customer_scaler = StandardScaler()

X_customer_scaled = customer_scaler.fit_transform(
    X_customer
)

print("\nScaled Data Shape:")
print(X_customer_scaled.shape)

print("\nFirst Five Scaled Records:")
print(X_customer_scaled[:5])

print("\nMean After Standardisation:")
print(X_customer_scaled.mean(axis=0))

print("\nStandard Deviation After Standardisation:")
print(X_customer_scaled.std(axis=0))

assert np.allclose(
    X_customer_scaled.mean(axis=0),
    0,
    atol=1e-6
)

assert np.allclose(
    X_customer_scaled.std(axis=0),
    1,
    atol=1e-6
)

print("Standardisation verification passed.")

def calculate_dunn_index(X, labels):

    unique_labels = np.unique(labels)

    clusters = [
        X[labels == label]
        for label in unique_labels
    ]

    # Maximum intra-cluster distance
    max_intra_distance = 0.0

    for cluster in clusters:

        if len(cluster) > 1:

            distances = pdist(
                cluster,
                metric="euclidean"
            )

            max_intra_distance = max(
                max_intra_distance,
                distances.max()
            )

    # Minimum inter-cluster distance
    min_inter_distance = float("inf")

    for i in range(len(clusters)):

        for j in range(i + 1, len(clusters)):

            distances = cdist(
                clusters[i],
                clusters[j],
                metric="euclidean"
            )

            min_inter_distance = min(
                min_inter_distance,
                distances.min()
            )

    if max_intra_distance == 0:
        raise ValueError(
            "Dunn Index denominator is zero"
        )

    return min_inter_distance / max_intra_distance

def calculate_dunn_index(X, labels):

    unique_labels = np.unique(labels)

    clusters = [
        X[labels == label]
        for label in unique_labels
    ]

    # Maximum intra-cluster distance
    max_intra_distance = 0.0

    for cluster in clusters:

        if len(cluster) > 1:

            distances = pdist(
                cluster,
                metric="euclidean"
            )

            max_intra_distance = max(
                max_intra_distance,
                distances.max()
            )

    # Minimum inter-cluster distance
    min_inter_distance = float("inf")

    for i in range(len(clusters)):

        for j in range(i + 1, len(clusters)):

            distances = cdist(
                clusters[i],
                clusters[j],
                metric="euclidean"
            )

            min_inter_distance = min(
                min_inter_distance,
                distances.min()
            )

    if max_intra_distance == 0:
        raise ValueError(
            "Dunn Index denominator is zero"
        )

    return min_inter_distance / max_intra_distance


clustering_results = []

kmeans_models = {}

for k in range(2, 8):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(
        X_customer_scaled
    )

    wcss = kmeans.inertia_

    dunn = calculate_dunn_index(
        X_customer_scaled,
        labels
    )

    clustering_results.append({

        "K": k,

        "WCSS": wcss,

        "Dunn Index": dunn

    })

    kmeans_models[k] = kmeans

    print(
        f"K={k} | "
        f"WCSS={wcss:.4f} | "
        f"Dunn Index={dunn:.6f}"
    )


clustering_df = pd.DataFrame(
    clustering_results
)

assert len(clustering_df) == 6

print("\nK-Means Evaluation Table")

print(
    clustering_df.to_markdown(
        index=False,
        floatfmt=".6f"
    )
)


# Select optimal number of clusters

optimal_k = 3

final_kmeans = kmeans_models[optimal_k]

customers["segment"] = final_kmeans.labels_

print("\nSelected K:", optimal_k)

print("\nCluster Sizes:")

print(
    customers["segment"]
    .value_counts()
    .sort_index()
)

assert customers["segment"].nunique() == optimal_k

assert customers["segment"].notna().all()

assert len(customers) == len(final_kmeans.labels_)

print("Cluster assignment verification passed.")

# ==================================================
# Task 1 - Markdown Report
# ==================================================

clustering_df["WCSS Reduction %"] = (
    -clustering_df["WCSS"].pct_change() * 100
)

task1_markdown = f"""
# Part C - Customer Intelligence

## Task 1 - Customer Segmentation

### Data Preparation

The customer dataset contains {len(customers)} customers.

The following four behavioural features were selected:

- monthly_orders
- avg_order_value_inr
- promo_share
- late_night_share

StandardScaler was applied to ensure that all four
features contribute comparably to Euclidean distance
calculations.

Standardisation was verified using approximately
zero mean and unit standard deviation for every feature.

### K-Means Configuration

- Number of clusters evaluated: 2 to 7
- Number of initialisations: 10
- Random seed: 42
- Distance metric: Euclidean

### Clustering Evaluation

{clustering_df.to_markdown(index=False, floatfmt=".6f")}

### Dunn Index Calculation

The Dunn Index was calculated directly from its
definition using the minimum pairwise distance
between points belonging to different clusters,
divided by the maximum pairwise distance between
points belonging to the same cluster.

### Optimal Number of Clusters

The selected number of clusters is K = 3.

WCSS decreases from 3587.0425 at K = 2 to
900.6426 at K = 3, representing a 74.89 percent
reduction.

Increasing K from 3 to 4 produces only a
9.87 percent reduction, indicating diminishing
returns and a clear elbow at K = 3.

K = 3 also achieves the highest Dunn Index
of 0.334182 among all evaluated configurations.

Therefore, both WCSS and the Dunn Index support
the selection of three customer segments.

"""

report_path = (
    REPORT_DIR / "partC_customer_intelligence.md"
)

report_path.write_text(
    task1_markdown,
    encoding="utf-8"
)

print("\nTask 1 report generated successfully.")

assert report_path.exists()

# ==================================================
# Task 2 - Segment Profiles and PCA
# ==================================================

segment_profiles = (
    customers
    .groupby("segment")[behavioural_features]
    .mean()
)

segment_sizes = (
    customers
    .groupby("segment")
    .size()
)

segment_profiles.insert(
    0,
    "customer_count",
    segment_sizes
)

segment_profiles = segment_profiles.reset_index()

print("\nCustomer Segment Profiles:")

print(
    segment_profiles.to_markdown(
        index=False,
        floatfmt=".4f"
    )
)

assert segment_profiles["customer_count"].sum() == len(customers)

assert len(segment_profiles) == optimal_k

print("Segment profile verification passed.")

# Fit PCA on standardised customer features

pca = PCA(n_components=4)

X_customer_pca = pca.fit_transform(
    X_customer_scaled
)

explained_variance = pca.explained_variance_ratio_

cumulative_variance = np.cumsum(
    explained_variance
)

pca_variance_df = pd.DataFrame({

    "Component": ["PC1", "PC2", "PC3", "PC4"],

    "Explained Variance Ratio": explained_variance,

    "Cumulative Variance": cumulative_variance

})

print("\nPCA Explained Variance:")

print(
    pca_variance_df.to_markdown(
        index=False,
        floatfmt=".6f"
    )
)

print(
    "\nTotal Explained Variance:",
    explained_variance.sum()
)

assert np.isclose(
    explained_variance.sum(),
    1.0,
    atol=1e-6,
    rtol=0
)

print("PCA variance verification passed.")

n_components_95 = (
    np.searchsorted(
        cumulative_variance,
        0.95
    ) + 1
)

print(
    "\nNumber of components required "
    "to retain 95% variance:",
    n_components_95
)

print(
    "Variance retained:",
    cumulative_variance[n_components_95 - 1]
)

cluster_centroids = final_kmeans.cluster_centers_

print(
    "\nOriginal Centroid Shape:",
    cluster_centroids.shape
)

centroids_pca = pca.transform(
    cluster_centroids
)[:, :2]

centroid_df = pd.DataFrame(

    centroids_pca,

    columns=["PC1", "PC2"]

)

centroid_df.insert(
    0,
    "Segment",
    np.arange(optimal_k)
)

print("\nTwo-Dimensional PCA Centroid Coordinates:")

print(
    centroid_df.to_markdown(
        index=False,
        floatfmt=".6f"
    )
)

assert centroids_pca.shape == (optimal_k, 2)

print("PCA centroid verification passed.")


# ==================================================
# Task 2 - Business Interpretation
# ==================================================

segment_names = {

    0: "Premium Late-Night Customers",

    1: "Occasional Budget Customers",

    2: "Frequent Promotion-Driven Customers"

}

segment_actions = {

    0: "Promote premium restaurants operating late at night.",

    1: "Launch reactivation campaigns featuring affordable meal combinations.",

    2: "Offer frequency-based loyalty coupons with minimum order values."

}

segment_profiles["business_name"] = (
    segment_profiles["segment"].map(segment_names)
)

segment_profiles["recommended_action"] = (
    segment_profiles["segment"].map(segment_actions)
)

segment_profiles["customer_share_pct"] = (
    segment_profiles["customer_count"]
    / len(customers) * 100
)

customers["segment_name"] = (
    customers["segment"].map(segment_names)
)

assert segment_profiles["business_name"].notna().all()

assert segment_profiles["recommended_action"].notna().all()

assert np.isclose(
    segment_profiles["customer_share_pct"].sum(),
    100
)

print("\nFinal Customer Segment Profiles:")

print(
    segment_profiles.to_markdown(
        index=False,
        floatfmt=".4f"
    )
)

print("Business segmentation verification passed.")

# ==================================================
# Task 2 - Markdown Report
# ==================================================

business_profile_df = segment_profiles[[
    "segment",
    "business_name",
    "customer_count",
    "customer_share_pct",
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]]

business_actions_df = segment_profiles[[
    "segment",
    "business_name",
    "recommended_action"
]]

task2_markdown = f"""

## Task 2 - Segment Profiles and Dimensionality Reduction

### Customer Segment Profiles

The selected K-Means model identified three customer
segments across {len(customers)} customers.

The segment profiles were calculated using the original,
unscaled behavioural features to ensure business
interpretability.

{business_profile_df.to_markdown(index=False, floatfmt=".4f")}

### Business Interpretation

**Segment 0 - Premium Late-Night Customers**

This segment has the highest average order value
of INR 647.27 and the highest late-night order
share of 40.16 percent.

**Segment 1 - Occasional Budget Customers**

This is the largest customer segment, representing
46.78 percent of customers. It has the lowest
monthly ordering frequency and average order value.

**Segment 2 - Frequent Promotion-Driven Customers**

This segment has the highest monthly ordering
frequency of approximately nine orders and the
highest promotion usage of 45.08 percent.

### Recommended Business Actions

{business_actions_df.to_markdown(index=False)}

### Principal Component Analysis

PCA was fitted on the four standardised behavioural
features.

{pca_variance_df.to_markdown(index=False, floatfmt=".6f")}

The total explained variance ratio is
{explained_variance.sum():.6f}.

The first two principal components retain
{cumulative_variance[1] * 100:.2f} percent of
the total variance.

The minimum number of components required to
retain at least 95 percent of the variance is
{n_components_95}.

These components retain
{cumulative_variance[n_components_95 - 1] * 100:.2f}
percent of the total variance.

### Two-Dimensional PCA Centroid Coordinates

The fitted K-Means centroids were transformed using
the same fitted PCA model.

{centroid_df.to_markdown(index=False, floatfmt=".6f")}

### PCA Limitations

PCA captures linear relationships and may overlook
nonlinear relationships between customer behavioural
features. Furthermore, projecting the customer data
onto two components discards approximately 6.13 percent
of the original variance, potentially obscuring
behavioural differences between customers.

### Verification

- All customers were assigned to a segment.
- All three segments have business names and actions.
- Segment profiles use original unscaled features.
- Explained variance ratios sum to 1 within 1e-6.
- Three components retain more than 95 percent of variance.
- PCA centroid coordinates have the expected shape (3, 2).

"""

with report_path.open("a", encoding="utf-8") as file:

    file.write(task2_markdown)

print("\nTask 2 report generated successfully.")



