# Part C - Customer Intelligence

## Task 1 - Customer Segmentation

### Data Preparation

The customer dataset contains 1800 customers.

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

|        K |        WCSS |   Dunn Index |   WCSS Reduction % |
|---------:|------------:|-------------:|-------------------:|
| 2.000000 | 3587.042519 |     0.174048 |         nan        |
| 3.000000 |  900.642647 |     0.334182 |          74.891777 |
| 4.000000 |  811.790502 |     0.010842 |           9.865416 |
| 5.000000 |  741.751326 |     0.013770 |           8.627740 |
| 6.000000 |  702.148664 |     0.028165 |           5.339075 |
| 7.000000 |  667.213076 |     0.028165 |           4.975526 |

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



## Task 2 - Segment Profiles and Dimensionality Reduction

### Customer Segment Profiles

The selected K-Means model identified three customer
segments across 1800 customers.

The segment profiles were calculated using the original,
unscaled behavioural features to ensure business
interpretability.

|   segment | business_name                       |   customer_count |   customer_share_pct |   monthly_orders |   avg_order_value_inr |   promo_share |   late_night_share |
|----------:|:------------------------------------|-----------------:|---------------------:|-----------------:|----------------------:|--------------:|-------------------:|
|         0 | Premium Late-Night Customers        |              338 |              18.7778 |           5.0760 |              647.2679 |        0.1501 |             0.4016 |
|         1 | Occasional Budget Customers         |              842 |              46.7778 |           3.0630 |              280.6185 |        0.1008 |             0.0545 |
|         2 | Frequent Promotion-Driven Customers |              620 |              34.4444 |           9.0079 |              421.3138 |        0.4508 |             0.0974 |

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

|   segment | business_name                       | recommended_action                                                    |
|----------:|:------------------------------------|:----------------------------------------------------------------------|
|         0 | Premium Late-Night Customers        | Promote premium restaurants operating late at night.                  |
|         1 | Occasional Budget Customers         | Launch reactivation campaigns featuring affordable meal combinations. |
|         2 | Frequent Promotion-Driven Customers | Offer frequency-based loyalty coupons with minimum order values.      |

### Principal Component Analysis

PCA was fitted on the four standardised behavioural
features.

| Component   |   Explained Variance Ratio |   Cumulative Variance |
|:------------|---------------------------:|----------------------:|
| PC1         |                   0.534105 |              0.534105 |
| PC2         |                   0.404573 |              0.938679 |
| PC3         |                   0.033699 |              0.972378 |
| PC4         |                   0.027622 |              1.000000 |

The total explained variance ratio is
1.000000.

The first two principal components retain
93.87 percent of
the total variance.

The minimum number of components required to
retain at least 95 percent of the variance is
3.

These components retain
97.24
percent of the total variance.

### Two-Dimensional PCA Centroid Coordinates

The fitted K-Means centroids were transformed using
the same fitted PCA model.

|   Segment |       PC1 |       PC2 |
|----------:|----------:|----------:|
|  0.000000 |  1.433960 |  2.230463 |
|  1.000000 | -1.510578 |  0.039807 |
|  2.000000 |  1.269723 | -1.270023 |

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

## Task 3 - Anomaly Detection

### Data Preparation

The cleaned training and test datasets were combined
to perform anomaly detection across all orders.

- Training orders: 9568
- Test orders: 2392
- Total orders: 11960
- Known anomalies: 120
- Anomaly prevalence: 1.0033 percent
- Unmatched anomaly IDs: 0

The five numerical features used were:

- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load

Missing numerical values were imputed using medians
calculated from the combined cleaned dataset.

| Feature         |   Missing Before |   Median |   Missing After |
|:----------------|-----------------:|---------:|----------------:|
| items           |                0 |   4.0000 |               0 |
| order_value_inr |                0 | 710.0000 |               0 |
| distance_km     |              479 |   3.5500 |               0 |
| prep_time_min   |              360 |  18.2000 |               0 |
| rider_load      |              359 |   2.0000 |               0 |

### Ground Truth

The anomaly_truth.csv file contains the order IDs
of 120 known anomalies.

Orders appearing in this file were assigned label 1,
while all remaining orders were assigned label 0.

All 120 known anomaly IDs were successfully matched
to the combined cleaned dataset.

### Method 1 - Z-score

The Z-score was calculated using order_value_inr.

Orders with an absolute Z-score greater than 3
were flagged as anomalies.

- Mean: 1019.2278
- Standard deviation: 2721.3713
- Flagged orders: 120

### Method 2 - Interquartile Range

The IQR method was applied to order_value_inr
using the standard 1.5 times IQR rule.

- Q1: 405.0000
- Q3: 1064.0000
- IQR: 659.0000
- Lower fence: -583.5000
- Upper fence: 2052.5000
- Flagged orders: 156

### Method 3 - Isolation Forest

Isolation Forest was fitted using all five
numerical features.

- Contamination: 0.01
- Random seed: 42
- Flagged orders: 120

The model output of -1 was converted to anomaly
label 1, and the output of 1 was converted to
normal label 0.

### Anomaly Detection Comparison

| Method           |   Flagged Count |   True Positives |   Precision |   Recall |   F1 Score |
|:-----------------|----------------:|-----------------:|------------:|---------:|-----------:|
| Z-score          |             120 |              120 |    1.000000 | 1.000000 |   1.000000 |
| IQR              |             156 |              120 |    0.769231 | 1.000000 |   0.869565 |
| Isolation Forest |             120 |              117 |    0.975000 | 0.975000 |   0.975000 |

### Results Interpretation

Z-score achieved perfect precision and recall,
correctly identifying all 120 known anomalies
without producing false positives.

IQR identified all known anomalies but incorrectly
flagged 36 normal orders, reducing its precision.

Isolation Forest identified 117 known anomalies,
producing three false positives and three false
negatives.

Z-score achieved the highest F1-score on the
evaluated dataset.

### Verification

- Combined cleaned dataset contains 11,960 orders.
- All 120 ground truth anomaly IDs were matched.
- No missing numerical values remain after imputation.
- All three anomaly detection methods were evaluated.
- Precision, recall and F1-scores are within [0, 1].

## Task 4 - Sensitivity Analysis and Limitations

### Isolation Forest Sensitivity Analysis

Isolation Forest was evaluated using contamination
values of 0.005, 0.01 and 0.02, with random seed 42.

|   Contamination |   Flagged Count |   True Positives |   Precision |   Recall |   F1 Score |
|----------------:|----------------:|-----------------:|------------:|---------:|-----------:|
|        0.005000 |       60.000000 |        60.000000 |    1.000000 | 0.500000 |   0.666667 |
|        0.010000 |      120.000000 |       117.000000 |    0.975000 | 0.975000 |   0.975000 |
|        0.020000 |      240.000000 |       120.000000 |    0.500000 | 1.000000 |   0.666667 |

### Sensitivity Analysis Interpretation

- Contamination 0.005 achieved perfect precision
  but detected only 50 percent of known anomalies.

- Contamination 0.01 achieved the best balance
  between precision and recall, with an F1-score
  of 0.975.

- Contamination 0.02 detected all known anomalies
  but incorrectly flagged 120 normal orders.

The optimal Isolation Forest contamination among
the evaluated configurations is 0.01.

### Skewness Analysis

| Dataset | Order Value Skewness |
|---------|---------------------:|
| Part A - Imputed training data | 10.577801 |
| Combined cleaned data | 10.456630 |

Both datasets exhibit extreme positive skewness.

### Deployment Recommendation and Limitations

Z-score is recommended for deployment because it
achieved perfect precision, recall and F1-score of
1.000, outperforming IQR and Isolation Forest.

Among Isolation Forest configurations, contamination
of 0.01 achieved the best F1-score of 0.975.

Z-score can fail on strongly skewed distributions
because extreme observations inflate the mean and
standard deviation, potentially masking genuine
anomalies.

The Part A order value skewness of
10.5778 confirms extreme positive
skewness, consistent with the combined dataset
skewness of 10.4566.

However, no masking-related detection failures were
observed because Z-score identified all 120 known
anomalies without false positives.

Deployment should include monitoring for distribution
shifts and periodic threshold reassessment.

Discussion word count: 101

### Verification

- All three contamination values were evaluated.
- Contamination 0.01 reproduces Task 3 results.
- All required evaluation metrics were reported.
- Part A skewness was used as supporting evidence.
- Deployment discussion satisfies the 120-word limit.

## Task 5 - Item-Based Collaborative Filtering

### 1. Dataset Overview

The interactions.csv dataset contains historical
user-restaurant ratings.

| Parameter | Value |
|-----------|------:|
| Total ratings | 19694 |
| Unique users | 2996 |
| Unique restaurants | 80 |
| Missing values | 0 |
| Duplicate user-restaurant ratings | 0 |

All ratings are within the valid range of 1 to 5.

### 2. User-Restaurant Matrix and Sparsity

| Parameter | Value |
|-----------|------:|
| Number of users | 2996 |
| Number of restaurants | 80 |
| Total possible ratings | 239680 |
| Observed ratings | 19694 |
| Unrated entries | 219986 |
| Matrix sparsity (%) | 91.7832 |
| Matrix density (%) | 8.2168 |

The matrix is highly sparse, indicating that users
have rated only a small proportion of the available
restaurants.

### 3. Training and Test Split

Individual ratings were randomly divided into
80 percent training and 20 percent test ratings
using random seed 42.

| Dataset | Number of ratings |
|---------|------------------:|
| Training | 15755 |
| Test | 3939 |
| Total | 19694 |

The training and test rating indices are disjoint.

The user means, global mean and item-item
similarities used for evaluation were fitted
exclusively on the training ratings.

### 4. Global Mean Baseline

The baseline predicts the global training mean
for every held-out rating.

- Global training mean: 2.938432
- Baseline test RMSE: 1.175105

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
5

Training user-item matrix shape:
(2991, 80)

Item-item similarity matrix shape:
(80, 80)

Mean-centering, similarity symmetry and
similarity range verification passed.

### 6. Test RMSE Comparison

| Model                              |   Test RMSE |   Improvement (%) |
|:-----------------------------------|------------:|------------------:|
| Global Mean Baseline               |    1.175105 |          0.000000 |
| Item-Based Collaborative Filtering |    1.005450 |         14.437399 |

### 7. Model Performance Interpretation

Item-based collaborative filtering achieved a
test RMSE of 1.005450, compared with
the global mean baseline RMSE of
1.175105.

This represents an RMSE reduction of
14.4374 percent.

Despite the high matrix sparsity of
91.7832 percent, the available ratings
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
using all 19694 ratings.

- Final user-item matrix shape: (2996, 80)
- Final similarity matrix shape: (80, 80)
- Final global mean: 2.935209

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

|   user_id |     rank |   restaurant_id |   predicted_rating |
|----------:|---------:|----------------:|-------------------:|
|  1.000000 | 1.000000 |       71.000000 |           2.469076 |
|  1.000000 | 2.000000 |       58.000000 |           2.343936 |
|  1.000000 | 3.000000 |       56.000000 |           2.288605 |
|  1.000000 | 4.000000 |       46.000000 |           2.282392 |
|  1.000000 | 5.000000 |        6.000000 |           2.278685 |
|  2.000000 | 1.000000 |       42.000000 |           4.781524 |
|  2.000000 | 2.000000 |       68.000000 |           4.723649 |
|  2.000000 | 3.000000 |       10.000000 |           4.698831 |
|  2.000000 | 4.000000 |        8.000000 |           4.680101 |
|  2.000000 | 5.000000 |       59.000000 |           4.644614 |
|  3.000000 | 1.000000 |        1.000000 |           4.000000 |
|  3.000000 | 2.000000 |       11.000000 |           4.000000 |
|  3.000000 | 3.000000 |       12.000000 |           4.000000 |
|  3.000000 | 4.000000 |       13.000000 |           4.000000 |
|  3.000000 | 5.000000 |       14.000000 |           4.000000 |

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
2.666667. Although the
reference description associates the predictions
with a mean of 4.0, the calculated predictions
and restaurant IDs match the reference results.

### 11. Reference Recommendation Verification

|   User ID | Expected IDs        | Actual IDs          | Reference Match   |
|----------:|:--------------------|:--------------------|:------------------|
|         1 | [71, 58, 56, 46, 6] | [71, 58, 56, 46, 6] | True              |
|         2 | [42, 68, 10, 8, 59] | [42, 68, 10, 8, 59] | True              |
|         3 | [1, 11, 12, 13, 14] | [1, 11, 12, 13, 14] | True              |

All reference recommendations match:
True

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
