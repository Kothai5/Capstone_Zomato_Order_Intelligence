
# Part B - Stage 2: Cancellation-Risk Classification

## Task 9 - Framing and Imbalance Diagnostics

### Business Objective

The objective is to predict the probability of order
cancellation at order time, enabling the operations team
to proactively confirm high-risk orders and reduce
wasted rider dispatch costs.

### Problem Framing

- Problem Type: Binary Classification
- Target Variable: cancelled
- Positive Class: 1 - Cancelled order
- Negative Class: 0 - Completed order
- Primary Metric: Precision-Recall AUC (Average Precision)
- False Negative Cost: INR 120
- False Positive Cost: INR 15

### Class Imbalance Diagnostics

| Metric                         |   Training |      Test |
|:-------------------------------|-----------:|----------:|
| Total orders                   |  9568.0000 | 2392.0000 |
| Completed orders               |  8942.0000 | 2235.0000 |
| Cancelled orders               |   626.0000 |  157.0000 |
| Positive class percentage      |     6.5426 |    6.5635 |
| Never-cancelled dummy accuracy |     0.9346 |    0.9344 |
| No-skill PR-AUC                |     0.0654 |    0.0656 |
| Negative-to-positive ratio     |    14.2843 |   14.2357 |

### Metric Selection Justification

Accuracy is misleading because a majority-class classifier
can achieve high accuracy without identifying any cancellations,
while ROC-AUC can obscure poor positive-class precision due
to the large number of negative samples.

Precision-Recall AUC is preferred because it focuses on
the precision-recall trade-off for the rare cancellation class.

## Task 10 - Leakage Audit with Evidence

A plain logistic regression classifier was deliberately
trained using refund_issued and delivery_time_min.

### Leakage Demonstration Results

- Leaky Model Test ROC-AUC: 0.997499

The model achieved almost perfect discrimination between
cancelled and completed orders.

However, refund information and actual delivery duration
are unavailable at order time. Including these features
introduces temporal data leakage.

The leakage demonstration is reported solely as evidence
of data leakage and is not used for model selection.

### Leakage Register

| Feature           | Decision   | Reason                                                 |
|:------------------|:-----------|:-------------------------------------------------------|
| order_id          | Exclude    | Unique order identifier; not a meaningful predictor.   |
| cancelled         | Exclude    | Target variable; direct target leakage.                |
| refund_issued     | Exclude    | Refund information is unavailable at order time.       |
| delivery_time_min | Exclude    | Actual delivery duration is unavailable at order time. |
| prep_time_min     | Retain     | Estimated preparation time is available at order time. |
| rider_load        | Retain     | current rider workload is known at order_time          |

### Feature Availability Decision

The prep_time_min feature represents the estimated preparation
time available when the customer places the order, rather than
the actual preparation duration.

The rider_load feature represents the current rider workload
known at order time.

Therefore, both features are retained in the cancellation-risk
model. This decision is consistent with the Stage 1 leakage audit.

#####Logistic Regression
|   Actual |   Predicted Class |   Cancellation Probability |
|---------:|------------------:|---------------------------:|
|   0.0000 |            0.0000 |                     0.0316 |
|   0.0000 |            0.0000 |                     0.3828 |
|   0.0000 |            0.0000 |                     0.0249 |
|   0.0000 |            0.0000 |                     0.0128 |
|   1.0000 |            0.0000 |                     0.1617 |

|                  |   Predicted Completed |   Predicted Cancelled |
|:-----------------|----------------------:|----------------------:|
| Actual Completed |                  2231 |                     4 |
| Actual Cancelled |                   153 |                     4 |
0.5000
0.0255
0.0485

### Manual Metric Verification

| Metric    |   Manual Calculation |   Scikit-learn Calculation | Verification   |
|:----------|---------------------:|---------------------------:|:---------------|
| Precision |               0.5000 |                     0.5000 | Passed         |
| Recall    |               0.0255 |                     0.0255 | Passed         |
| F1 Score  |               0.0485 |                     0.0485 | Passed         |

All three manually calculated metrics match the
scikit-learn evaluation metrics.
The default logistic regression model achieves a precision of 50% 
but a recall of only 2.55% at the default threshold of 0.5. 
It correctly identifies only 4 out of 157 actual cancellations, 
missing 153 cancellations.This demonstrates the limitations of 
default logistic regression under severe class imbalance and motivates
the evaluation of class-weighted logistic regression.

### Class-Weighted Logistic Regression

Class weighting was applied using class_weight="balanced"
to address the imbalance between completed and cancelled orders.

- Completed class weight: 0.5350
- Cancelled class weight: 7.6422

### Weighted Confusion Matrix

|                  |   Predicted Completed |   Predicted Cancelled |
|:-----------------|----------------------:|----------------------:|
| Actual Completed |                  1617 |                   618 |
| Actual Cancelled |                    51 |                   106 |

### Model Performance Comparison

| Metric          |   Default Logistic Regression |   Weighted Logistic Regression |
|:----------------|------------------------------:|-------------------------------:|
| True Negatives  |                     2231.0000 |                      1617.0000 |
| False Positives |                        4.0000 |                       618.0000 |
| False Negatives |                      153.0000 |                        51.0000 |
| True Positives  |                        4.0000 |                       106.0000 |
| Precision       |                        0.5000 |                         0.1464 |
| Recall          |                        0.0255 |                         0.6752 |
| F1 Score        |                        0.0485 |                         0.2406 |

### Interpretation of Class Weighting

The class-weighted logistic regression model improved recall from 2.55% to 67.52% 
and F1 score from 0.0485 to 0.2406. The number of correctly identified cancellations 
increased from 4 to 106, while false negatives decreased from 153 to 51.
However, precision decreased from 50% to 14.64%, reflecting an increase in false positives. 
This represents a trade-off between detecting more cancellations and generating additional 
proactive confirmation calls.Given the higher business cost associated with false negatives, 
class weighting is a promising approach for cancellation-risk prediction. 



## Task 12 - Resampling Inside the Validation Loop

### Cross-Validation Methodology

Stratified five-fold cross-validation was performed
on the original Part A training dataset using:

- Number of folds: 5
- Shuffle: True
- Random state: 42
- Primary selection metric: PR-AUC (Average Precision)

The same training and validation indices were used
for all five candidate models to ensure a fair
comparison.

Imputation, scaling and categorical encoding were
fitted within each training fold.

The restaurant frequency mapping and XGBoost class
ratio were calculated from the original Part A
training dataset, consistent with the existing
feature-engineering design.

The original test dataset was not used for
cross-validation or model selection.

### Candidate Models

1. Default Logistic Regression
2. Class-Weighted Logistic Regression
3. Logistic Regression with SMOTE
4. Class-Weighted Random Forest
5. XGBoost with scale_pos_weight

Logistic regression models used drop-first
one-hot encoding, while tree-based models used
full one-hot encoding.

### Resampling Strategy

SMOTE was implemented using the imbalanced-learn
Pipeline rather than the standard scikit-learn
Pipeline.

The preprocessing and SMOTE operations were
performed inside the cross-validation loop.

SMOTE generated synthetic minority-class samples
only from the preprocessed training fold.
Validation and test datasets were never oversampled.

A limitation of applying standard SMOTE after
one-hot encoding is that synthetic samples may
contain fractional encoded categorical values.

### Cross-Validation Results

| Model                        |   Mean CV Precision |   Mean CV Recall |   Mean CV F1 |   Mean CV PR-AUC |   Mean CV ROC-AUC |   Std CV PR-AUC |
|:-----------------------------|--------------------:|-----------------:|-------------:|-----------------:|------------------:|----------------:|
| Default Logistic Regression  |              0.7000 |           0.0160 |       0.0311 |           0.1929 |            0.7219 |          0.0266 |
| Weighted Logistic Regression |              0.1296 |           0.6278 |       0.2147 |           0.1923 |            0.7212 |          0.0265 |
| SMOTE Logistic Regression    |              0.1288 |           0.6326 |       0.2139 |           0.1911 |            0.7167 |          0.0274 |
| Weighted Random Forest       |              0.2144 |           0.0767 |       0.1126 |           0.1424 |            0.6547 |          0.0200 |
| XGBoost                      |              0.1494 |           0.1678 |       0.1575 |           0.1157 |            0.5985 |          0.0165 |

### Model Selection

- Selected Model: Default Logistic Regression
- Best Mean CV PR-AUC: 0.1929
- PR-AUC Standard Deviation: 0.0266
- Second Best Model: Weighted Logistic Regression
- Second Best Mean PR-AUC: 0.1923
- PR-AUC Difference: 0.0007
- Near-Tie Detected: True

### Selection Justification

Default Logistic Regression and Weighted Logistic Regression are a near-tie. The difference in mean PR-AUC (0.0007) is smaller than the best model's fold standard deviation (0.0266). Default Logistic Regression is selected because it achieves the highest mean CV PR-AUC.

The selected model will be used for business-cost
threshold optimisation using out-of-fold
predicted probabilities in Task 14.


## Task 13 - Interpretable Decision Tree and Pruning

### Methodology

Two Decision Tree classifiers were trained using
the leak-free feature set and Gini impurity criterion.

The unrestricted Decision Tree was trained without
a maximum depth restriction.

The pruned Decision Tree used pre-pruning with:

- Maximum depth: 4
- Minimum samples per leaf: 20
- Random state: 42
- Criterion: Gini impurity

Both models used full one-hot encoding and were
trained on the original Part A training dataset.

The pruning parameters were specified before
evaluating the test dataset.

### Decision Tree Performance Comparison

| Model                      |   Train PR-AUC |   Test PR-AUC |   Train-Test Gap |   Tree Depth |   Leaf Count |
|:---------------------------|---------------:|--------------:|-----------------:|-------------:|-------------:|
| Unrestricted Decision Tree |         1.0000 |        0.0835 |           0.9165 |           30 |          954 |
| Pruned Decision Tree       |         0.1833 |        0.1915 |          -0.0081 |            4 |           14 |

### Overfitting Analysis

The train-test PR-AUC gap was calculated as:

Train-Test Gap = Training PR-AUC - Test PR-AUC

The change in the train-test gap after pruning was:

0.9247

A positive reduction indicates that pruning reduced
the train-test performance gap.

The test PR-AUC must also be considered because
a smaller gap alone does not guarantee better
generalisation.

### Manual Root Gini Impurity Verification

Gini impurity was calculated manually using the
class proportions in the original training dataset.

Gini = 1 - sum of squared class proportions

| Model                      |   Manual Gini |   Scikit-learn Gini | Verification   |
|:---------------------------|--------------:|--------------------:|:---------------|
| Unrestricted Decision Tree |  0.1222916096 |        0.1222916096 | Passed         |
| Pruned Decision Tree       |  0.1222916096 |        0.1222916096 | Passed         |

The manually calculated Gini impurity was verified
against the root node impurity reported by
scikit-learn using an absolute tolerance of 1e-9.

The assertions passed for both Decision Tree models.

### Pruned Decision Tree Rules

The following rules were extracted using
sklearn.tree.export_text with a maximum depth of 4.

```text
|--- num__distance_km <= 1.5172
|   |--- num__rider_load <= 1.7839
|   |   |--- num__rider_load <= 0.3612
|   |   |   |--- cat__weather_heavy_rain <= 0.5000
|   |   |   |   |--- class: 0
|   |   |   |--- cat__weather_heavy_rain >  0.5000
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  0.3612
|   |   |   |--- cat__weather_heavy_rain <= 0.5000
|   |   |   |   |--- class: 0
|   |   |   |--- cat__weather_heavy_rain >  0.5000
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  1.7839
|   |   |--- num__distance_rain <= 1.7647
|   |   |   |--- num__rider_load <= 3.2067
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  3.2067
|   |   |   |   |--- class: 0
|   |   |--- num__distance_rain >  1.7647
|   |   |   |--- class: 0
|--- num__distance_km >  1.5172
|   |--- num__rider_load <= 0.3612
|   |   |--- num__rider_load <= -0.3502
|   |   |   |--- num__hour_cos <= 0.6083
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  0.6083
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  -0.3502
|   |   |   |--- num__distance_rain <= 3.7723
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_rain >  3.7723
|   |   |   |   |--- class: 0
|   |--- num__rider_load >  0.3612
|   |   |--- cat__weather_heavy_rain <= 0.5000
|   |   |   |--- num__distance_km <= 1.5780
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  1.5780
|   |   |   |   |--- class: 0
|   |   |--- cat__weather_heavy_rain >  0.5000
|   |   |   |--- class: 1

```

The numerical split thresholds refer to preprocessed
and scaled feature values rather than original
measurement units.


### Interpretation of Decision Tree Results

The unrestricted Decision Tree achieved a training PR-AUC of 1.0000 and a test PR-AUC of 0.0835, resulting in a substantial train-test gap of 0.9165. This indicates severe overfitting.

Pre-pruning using a maximum depth of 4 and a minimum leaf size of 20 reduced the tree depth from 30 to 4 and the number of leaves from 954 to 14.

The pruned model achieved a test PR-AUC of 0.1915, representing an approximately 129.34% improvement over the unrestricted model. The train-test gap decreased to -0.0081, demonstrating a substantial reduction in the generalisation gap.

The slightly negative train-test gap may be attributed to sampling variation and does not independently indicate data leakage.

### Business Interpretation of Decision Rules

The pruned Decision Tree identified delivery distance, rider workload and heavy rain as important conditions along the cancellation-predicting decision path.

Orders with a standardised delivery distance above 1.5172, a standardised rider workload above 0.3612 and heavy rain conditions were classified as cancelled orders.

This suggests that the combination of longer delivery distances, elevated rider workload and adverse weather is associated with increased cancellation risk.

The numerical thresholds are expressed in standardised feature units rather than original measurement units.

### Gini Impurity Verification

The manually calculated root Gini impurity of 0.1222916096 matched the scikit-learn root impurity for both Decision Tree models. Both assertions passed within the specified tolerance of 1e-9.

The relatively low root impurity reflects the substantial imbalance between completed and cancelled orders.

### Model Selection Decision

This experiment was conducted to demonstrate
Decision Tree interpretability and the effect off
pruning on model complexity and generalisation.

Default Logistic Regression remains the selected
cancellation-risk model based on the mean
cross-validation PR-AUC obtained in Task 12.

Test-set results are reported for evaluation only
and were not used for model selection.

## Task 14 - Business-Cost Threshold Tuning

### Business Objective

The objective is to minimise the operational cost
associated with cancellation prediction errors.

The business costs are:

- False Negative: INR 120
- False Positive: INR 15

Business cost per 1,000 orders was calculated as:

Cost = ((120 * FN + 15 * FP) / N) * 1000

### Threshold Optimisation Methodology

The model selected in Task 12 was
Default Logistic Regression.

Out-of-fold predicted probabilities were generated
using the same stratified five-fold cross-validation
splits as Task 12.

Each training observation received a probability
from a model fitted without that observation.

A total of 91 thresholds were evaluated, ranging
from 0.05 to 0.95 in increments of 0.01.

The threshold with the minimum out-of-fold business
cost was selected.

In the event of equal minimum costs, the lower
threshold was selected to favour cancellation
detection.

The test dataset was not used during threshold
selection.

### Top 10 Thresholds by OOF Business Cost

|   Threshold |        TN |        FP |       FN |       TP |   Precision |   Recall |     F1 |   Total Cost (INR) |   Cost per 1000 (INR) |
|------------:|----------:|----------:|---------:|---------:|------------:|---------:|-------:|-------------------:|----------------------:|
|      0.1100 | 7851.0000 | 1091.0000 | 367.0000 | 259.0000 |      0.1919 |   0.4137 | 0.2621 |         60405.0000 |             6313.2316 |
|      0.1000 | 7611.0000 | 1331.0000 | 342.0000 | 284.0000 |      0.1759 |   0.4537 | 0.2535 |         61005.0000 |             6375.9406 |
|      0.1200 | 8002.0000 |  940.0000 | 394.0000 | 232.0000 |      0.1980 |   0.3706 | 0.2581 |         61380.0000 |             6415.1338 |
|      0.0900 | 7334.0000 | 1608.0000 | 311.0000 | 315.0000 |      0.1638 |   0.5032 | 0.2472 |         61440.0000 |             6421.4047 |
|      0.1300 | 8150.0000 |  792.0000 | 417.0000 | 209.0000 |      0.2088 |   0.3339 | 0.2569 |         61920.0000 |             6471.5719 |
|      0.1400 | 8257.0000 |  685.0000 | 433.0000 | 193.0000 |      0.2198 |   0.3083 | 0.2566 |         62235.0000 |             6504.4941 |
|      0.1500 | 8347.0000 |  595.0000 | 449.0000 | 177.0000 |      0.2293 |   0.2827 | 0.2532 |         62805.0000 |             6564.0677 |
|      0.0800 | 6976.0000 | 1966.0000 | 282.0000 | 344.0000 |      0.1489 |   0.5495 | 0.2343 |         63330.0000 |             6618.9381 |
|      0.1600 | 8434.0000 |  508.0000 | 468.0000 | 158.0000 |      0.2372 |   0.2524 | 0.2446 |         63780.0000 |             6665.9699 |
|      0.1700 | 8497.0000 |  445.0000 | 484.0000 | 142.0000 |      0.2419 |   0.2268 | 0.2341 |         64755.0000 |             6767.8721 |

### Selected Threshold

- Default threshold: 0.50
- Optimised threshold: 0.11

### Out-of-Fold Performance Comparison

| Strategy   |   Threshold |   TN |   FP |   FN |   TP |   Precision |   Recall |     F1 |   Total Cost (INR) |   Cost per 1000 (INR) |
|:-----------|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-------------------:|----------------------:|
| Default    |      0.5000 | 8936 |    6 |  616 |   10 |      0.6250 |   0.0160 | 0.0312 |              74010 |             7735.1589 |
| Optimised  |      0.1100 | 7851 | 1091 |  367 |  259 |      0.1919 |   0.4137 | 0.2621 |              60405 |             6313.2316 |

### Test Dataset Performance Comparison

After selecting the optimal threshold, the selected
model was refitted on the complete training dataset.

The default and optimised thresholds were evaluated
using probabilities from the same fitted model.

| Strategy   |   Threshold |   TN |   FP |   FN |   TP |   Precision |   Recall |     F1 |   Total Cost (INR) |   Cost per 1000 (INR) |
|:-----------|------------:|-----:|-----:|-----:|-----:|------------:|---------:|-------:|-------------------:|----------------------:|
| Default    |      0.5000 | 2231 |    4 |  153 |    4 |      0.5000 |   0.0255 | 0.0485 |              18420 |             7700.6689 |
| Optimised  |      0.1100 | 1947 |  288 |   81 |   76 |      0.2088 |   0.4841 | 0.2917 |              14040 |             5869.5652 |

### Business Cost Analysis

The signed test business cost savings per 1,000
orders were:

INR 1831.10

A positive value indicates that the optimised
threshold reduced business costs relative to
the default threshold.

A negative value indicates that the optimised
threshold increased costs on the test dataset.


### Interpretation of Threshold Optimisation Results

The business-cost threshold optimisation procedure identified 0.11 as the optimal classification 
threshold based on out-of-fold predictions from the original training dataset.

The minimum out-of-fold business cost was INR 6,313.23 per 1,000 orders, compared with INR 7,735.16 
at the default threshold of 0.50. This represents an approximately 18.38% reduction in out-of-fold business cost.

When evaluated on the held-out test dataset, the optimised threshold reduced false negatives 
from 153 to 81 and increased true positives from 4 to 76.

Recall improved from 2.55% to 48.41%, while the F1 score increased from 0.0485 to 0.2917. Precision 
decreased from 50.00% to 20.88%, reflecting the trade-off between detecting more cancellations and generating additional proactive confirmation calls.

The total test business cost decreased from INR 18,420 to INR 14,040, representing a cost reduction of 
approximately 23.78%.

The optimised threshold achieved savings of INR 1,831.10 per 1,000 orders compared with the default 
classification threshold.

### Business Recommendation

Under the specified business-cost assumptions, the optimised threshold of 0.11 is recommended 
for deployment because missed cancellations are eight times more expensive than unnecessary confirmation calls.

Orders with predicted cancellation probabilities greater than or equal to 0.11 should be flagged 
for proactive confirmation.The optimised threshold is also close to the theoretical cost-sensitive 
threshold of 0.1111, although this does not independently establish probability calibration.

The results demonstrate that business-cost optimisation provides a more operationally meaningful 
decision rule than relying on the default classification threshold or maximising classification accuracy.

The threshold was selected exclusively using out-of-fold training predictions, and the test dataset 
was used only for final evaluation. The existing limitation concerning 
the restaurant frequency mapping calculated from the full training dataset remains applicable.

### Saved Threshold Artefact

The selected threshold was saved to:

models/cancel_threshold.json

The threshold will be loaded during deployment
to convert predicted cancellation probabilities
into operational risk classifications.


## Task 15 - SHAP Explainability

### Objective

SHAP explainability was used to understand the
global and individual feature contributions
to cancellation-risk predictions.

### Model Selection for Explainability

Default Logistic Regression was selected as the
final cancellation-risk model in Task 12.

However, a separate XGBoost classifier was trained
for the tree-based SHAP explainability exercise.

The XGBoost pipeline reused the leak-free feature
engineering and full one-hot preprocessing
configuration from Task 12.

The XGBoost model was trained exclusively on
the original training dataset.

### SHAP Methodology

SHAP TreeExplainer was used to calculate feature
contributions for the preprocessed test dataset.

SHAP values were calculated in raw log-odds units.

Positive SHAP values increase the predicted
cancellation risk relative to the base value.

Negative SHAP values decrease the predicted
cancellation risk relative to the base value.

### Global Feature Importance

The five most influential transformed features
were identified using mean absolute SHAP values
across all test orders.

| Feature              |   Mean Absolute SHAP |
|:---------------------|---------------------:|
| num__distance_km     |             0.908482 |
| num__rider_load      |             0.665478 |
| num__prep_time_min   |             0.600671 |
| num__restaurant_freq |             0.420489 |
| num__hour_cos        |             0.223187 |

Mean absolute SHAP measures the magnitude of
feature contributions, irrespective of direction.

### Local Explainability

Three representative test orders were selected
using XGBoost cancellation probabilities:

- Highest predicted cancellation risk
- Median predicted cancellation risk
- Lowest predicted cancellation risk

### Local SHAP Additivity Verification

| Risk Group   |   Test Row Position |   Cancellation Probability |   Base Value |   Sum of SHAP Values |   Reconstructed Margin |   Raw Model Margin |   Absolute Error | Verification   |
|:-------------|--------------------:|---------------------------:|-------------:|---------------------:|-----------------------:|-------------------:|-----------------:|:---------------|
| Highest risk |                1232 |                 0.98153818 |  -0.02875912 |           4.00217515 |             3.97341602 |         3.97341537 |       0.00000065 | Passed         |
| Median risk  |                1767 |                 0.08807939 |  -0.02875912 |          -2.30855539 |            -2.33731452 |        -2.33731437 |       0.00000015 | Passed         |
| Lowest risk  |                2278 |                 0.00012807 |  -0.02875912 |          -8.93403228 |            -8.96279141 |        -8.96279144 |       0.00000003 | Passed         |

The SHAP base value and the sum of all feature
contributions were compared with the raw XGBoost
model output.

Raw output was obtained using output_margin=True.

The absolute error was required to be less than
or equal to 0.0001.

All three additivity assertions passed.

### Top Three Signed Feature Contributions

| Risk Group   | Feature                 |   Preprocessed Value |   Signed SHAP | Direction      |
|:-------------|:------------------------|---------------------:|--------------:|:---------------|
| Highest risk | num__distance_km        |             2.890991 |      3.206131 | Increases risk |
| Highest risk | cat__weather_heavy_rain |             1.000000 |      1.993201 | Increases risk |
| Highest risk | num__distance_rain      |             4.499136 |     -0.619440 | Decreases risk |
| Median risk  | num__rider_load         |            -0.705866 |     -0.773544 | Decreases risk |
| Median risk  | num__prep_time_min      |             0.102455 |     -0.598147 | Decreases risk |
| Median risk  | num__restaurant_freq    |             1.168435 |     -0.586614 | Decreases risk |
| Lowest risk  | num__prep_time_min      |             2.682119 |     -2.936107 | Decreases risk |
| Lowest risk  | num__rider_load         |            -1.417234 |     -1.690320 | Decreases risk |
| Lowest risk  | num__distance_km        |             0.231856 |     -1.449049 | Decreases risk |

The feature values shown above refer to the
preprocessed feature representation.

Numerical values may therefore be standardised,
while categorical values represent one-hot
encoded indicators.

### Operational Interpretations

- **Highest risk (test row position 1232):** XGBoost estimates a 98.15% cancellation probability; distance km raises the estimated risk; weather heavy rain raises the estimated risk; distance rain lowers the estimated risk.
- **Median risk (test row position 1767):** XGBoost estimates a 8.81% cancellation probability; rider load lowers the estimated risk; prep time min lowers the estimated risk; restaurant freq lowers the estimated risk.
- **Lowest risk (test row position 2278):** XGBoost estimates a 0.01% cancellation probability; prep time min lowers the estimated risk; rider load lowers the estimated risk; distance km lowers the estimated risk.

These explanations describe associations learned
by the XGBoost model and do not establish causal
relationships.


### Interpretation of SHAP Results

The global SHAP analysis identified delivery distance as the most influential feature, 
with a mean absolute SHAP value of 0.908482, followed by rider workload, estimated preparation time, 
restaurant frequency and cyclical time-of-day information.

Delivery distance and rider workload were also identified in the decision rules extracted from the 
pruned Decision Tree in Task 13, demonstrating consistency between the two tree-based models.

The highest-risk test order received an XGBoost cancellation probability of 98.15%. Delivery distance and 
heavy rain contributed positively to the predicted risk, while the distance-rain interaction contributed negatively.

The median-risk order received a cancellation probability of 8.81%, with rider workload, estimated preparation 
time and restaurant frequency contributing negatively to the prediction.

The lowest-risk order received a cancellation probability of approximately 0.0128%, with estimated preparation time, 
rider workload and delivery distance providing the strongest negative contributions.

All three SHAP additivity assertions passed within the required absolute tolerance of 0.0001. The maximum observed 
reconstruction error was approximately 0.00000065.

The SHAP analysis demonstrates that individual feature contributions depend on the specific order and the nonlinear 
relationships learned by the model. These contributions should not be interpreted as causal effects or universal 
relationships.

The XGBoost classifier was trained using class weighting, and its predicted probabilities have not been independently 
calibrated. Therefore, the reported probabilities should be interpreted as model estimates rather than 
guaranteed real-world cancellation frequencies.

The explanations apply exclusively to the XGBoost classifier used for the explainability exercise, not the final 
Logistic Regression deployment model.

### Final Model Selection Decision

The XGBoost classifier was used only for the
required tree-based explainability exercise.

Default Logistic Regression remains the final
cancellation-risk model, using the optimised
classification threshold of 0.11 obtained
in Task 14.

The SHAP explanations in this section describe
XGBoost predictions and should not be interpreted
as explanations of the deployed Logistic
Regression model.

## Task 16 - Final Model Artefact

### Final Model Selection

The final cancellation-risk model selected for
deployment was Default Logistic Regression.

The model was selected based on the highest mean
cross-validation PR-AUC obtained in Task 12.

The selected pipeline was fitted on the complete
original training dataset in Task 14.

The optimised classification threshold was
0.11.

### Saved Pipeline Architecture

features -> preprocessor -> model

The complete fitted pipeline was saved, including
feature engineering, preprocessing and the final
classification model.

The first pipeline step was verified to use the
build_features function.

### Saved Artefacts

| Artefact                      |   Size (MB) | Verification   |
|:------------------------------|------------:|:---------------|
| models/cancel_pipeline.joblib |    0.007626 | Passed         |
| models/cancel_threshold.json  |    0.000318 | Passed         |

### Model Size Verification

The saved cancellation pipeline size was
0.007626 MB.

The model satisfies the required maximum
artefact size of less than 25 MB.

### Serialisation Verification

The saved pipeline was reloaded using joblib.

Predicted cancellation probabilities before
and after serialisation were compared across
the complete test dataset.

The maximum absolute probability difference was:

0.000000000000

Threshold-based class predictions were also
verified to match.

### Final Artefact Verification

| Check                             | Result   |
|:----------------------------------|:---------|
| Fitted pipeline                   | Passed   |
| build_features first              | Passed   |
| Model below 25 MB                 | Passed   |
| Threshold and model name match    | Passed   |
| Reloaded probabilities match      | Passed   |
| Threshold-based predictions match | Passed   |

### Deployment Decision

The saved cancellation pipeline will generate
cancellation probabilities for incoming orders.

The optimised threshold will be loaded from
models/cancel_threshold.json.

Orders with predicted cancellation probabilities
greater than or equal to the selected threshold
will be flagged for proactive confirmation.

The XGBoost model used in Task 15 was retained
as an explainability experiment and was not
selected as the final deployment model.


## Stage 2 - Final Conclusion

A cancellation-risk classification system was successfully developed to identify potentially 
cancelled orders using information available at order time.

Five classification approaches were evaluated using stratified five-fold cross-validation. Default 
Logistic Regression was selected based on the highest mean cross-validation PR-AUC of 0.1929, despite 
a near-tie with class-weighted Logistic Regression.

Business-cost threshold optimisation identified 0.11 as the optimal classification threshold using 
out-of-fold training predictions.

On the held-out test dataset, threshold optimisation improved cancellation recall from 2.55% to 48.41% 
and reduced the estimated operational cost by 23.78%, achieving savings of INR 1,831.10 per 1,000 orders.

Decision Tree pruning demonstrated the importance of controlling model complexity, while SHAP analysis 
using a separate XGBoost classifier provided global and individual feature explanations. All required 
mathematical verification assertions passed.

The final fitted Logistic Regression pipeline was successfully serialised to models/cancel_pipeline.joblib,
 with a file size of 0.007626 MB. The optimised threshold was saved separately to models/cancel_threshold.json.

Reloading the saved pipeline reproduced the original test probabilities and threshold-based classifications 
without any observed difference.

The system satisfies the specified Stage 2 acceptance criteria and is ready for subsequent API integration and 
deployment testing.

Limitations include the modest predictive performance, the remaining missed cancellations, 
the absence of independent probability calibration, and the use of a full-training restaurant 
frequency mapping during cross-validation. Future improvements could include fold-specific 
frequency encoding, additional order-time features, probability calibration and monitoring for data drift.

