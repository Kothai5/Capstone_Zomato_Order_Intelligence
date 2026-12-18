# Model Card - Delivery-Time Prediction (ETA)

## 1. Model Overview

| Attribute | Description |
|---|---|
| Project | Zomato Order Intelligence Platform |
| Model name | Delivery-Time Prediction Model |
| Algorithm | XGBRegressor |
| Model version | 1.0.0 |
| Problem type | Supervised regression |
| Target | delivery_time_min |
| Primary metric | RMSE in minutes |
| Model artefact | models/eta_pipeline.joblib |
| Serving endpoint | POST /predict/eta |
| Development date | December 2026 |

## 2. Intended Use

The model predicts the estimated delivery time
of a food order using information available
at the time of prediction.

The intended business objective is to provide
customers with reliable delivery-time estimates
and improve operational planning.

### Intended Users

- Customers receiving estimated delivery times.
- Restaurant operations teams.
- Delivery operations teams.
- Customer support teams.
- Application developers integrating the ETA API.

### Out-of-Scope Uses

The model should not be used for:

- Guaranteed delivery-time commitments.
- Automatic penalties against delivery riders.
- Employee performance assessment.
- Predictions outside the supported operating cities
  without additional validation.
- Predictions under substantially different
  operational conditions without drift assessment.

## 3. Training and Evaluation Data

The model was developed using the generated
Zomato order dataset covering January to April 2026.

| Attribute | Value |
|---|---:|
| Cleaned dataset size | 11960 |
| Training orders | 9568 |
| Test orders | 2392 |
| Training proportion | 80% |
| Test proportion | 20% |
| Random seed | 42 |
| Number of supported cities | 5 |

The supported cities are Bengaluru, Delhi,
Hyderabad, Mumbai and Pune.

The original dataset underwent duplicate removal,
data standardisation, invalid-value handling,
outlier assessment and missing-value treatment.

The train-test split was stratified using the
cancellation target to preserve class proportions.

Training-derived preprocessing statistics were
used to reduce data leakage.

The final model was evaluated on the original
held-out test dataset.

The generated dataset represents a simulated
food-delivery environment and is not evidence
of performance on real Zomato production traffic.

## 4. Feature Engineering and Preprocessing

The saved model pipeline contains three steps:

features -> preprocessor -> model

The feature engineering step is implemented
using the build_features function.

### Numerical Features

- distance_km
- prep_time_min
- rider_load
- restaurant_freq
- distance_peak_hour
- distance_rain
- hour_sin
- hour_cos

### Categorical Features

- city
- weather
- distance_band

The preprocessing pipeline applies numerical
imputation, scaling and categorical encoding.

Restaurant frequency encoding uses statistics
derived from the training dataset.

The final preprocessing stage produces
16 transformed features.

### Leakage Prevention

The target delivery_time_min is not used as
a predictor.

Post-outcome attributes such as cancelled and
refund_issued are not selected by the final
preprocessor.

Although the saved ETA pipeline records some
additional input columns in its fitted input
schema, unused columns are dropped by the
preprocessing stage.

The serving API does not require post-outcome
attributes to generate predictions.

The API and offline prediction equivalence
checks confirmed consistent predictions for
the tested orders.

## 5. Model Selection

Multiple regression approaches were evaluated
during Part B, including:

- Linear regression.
- Ridge regression.
- Lasso regression.
- Elastic Net.
- K-Nearest Neighbours.
- Random Forest.
- XGBoost.

XGBRegressor was retained as the final
saved ETA model.

Model selection and tuning were performed
during the Part B modelling workflow.

The test-set results below are reported for
final evaluation rather than additional
hyperparameter selection.

## 6. Overall Test Performance

The baseline predicts the training-set mean
delivery time for every test order.

| Metric | Result |
|---|---:|
| Test orders | 2392 |
| Baseline prediction (minutes) | 53.916607 |
| Baseline RMSE (minutes) | 14.749624 |
| Model RMSE (minutes) | 4.994779 |
| Model MAE (minutes) | 3.600536 |
| R-squared | 0.885316 |
| Mean prediction error (minutes) | 0.024287 |
| RMSE improvement | 66.1362% |
| Required RMSE improvement | 30% |
| Release gate | PASS |

The model reduces RMSE by 66.1362% relative
to the baseline, exceeding the required
30% improvement.

The MAE indicates that predictions differ
from actual delivery times by approximately
3.60 minutes on average in absolute terms.

The R-squared value indicates that approximately
88.53% of the observed test-set variation in
delivery time is explained by the model.

Mean prediction error is calculated as:

mean(predicted delivery time - actual delivery time)

The overall mean error of 0.024287 minutes
indicates very little average directional bias.

However, a near-zero mean error does not
guarantee accurate individual predictions.

## 7. Performance by City

All error metrics are measured in minutes.

| City | Orders | RMSE | MAE | Mean Error |
|---|---:|---:|---:|---:|
| Bengaluru | 518 | 4.9007 | 3.6322 | -0.0152 |
| Delhi | 450 | 4.6571 | 3.2982 | -0.2038 |
| Hyderabad | 426 | 5.0226 | 3.5433 | 0.1293 |
| Mumbai | 525 | 4.8188 | 3.5676 | -0.0025 |
| Pune | 473 | 5.5438 | 3.9416 | 0.2197 |

Delhi has the lowest city-level RMSE,
while Pune has the highest.

The difference between the highest and lowest
city-level RMSE is approximately 0.8867 minutes.

The results indicate geographical variation
in prediction accuracy.

Additional investigation is recommended before
making claims about the causes of these
performance differences.

## 8. Performance by Weather

| Weather | Orders | RMSE | MAE | Mean Error |
|---|---:|---:|---:|---:|
| clear | 1670 | 4.9648 | 3.5566 | 0.0421 |
| heavy_rain | 184 | 4.5777 | 3.6294 | 0.2932 |
| missing | 46 | 5.7715 | 4.1833 | -1.5955 |
| rain | 492 | 5.1644 | 3.6842 | 0.0147 |

The missing-weather segment has the highest
RMSE and a negative mean prediction error.

This indicates that delivery times are
underestimated by approximately 1.60 minutes
on average within this segment.

The missing-weather segment contains only
46 orders, so its performance estimates
should be interpreted cautiously.

Although heavy rain has the lowest observed
RMSE in this test set, this does not establish
that heavy-rain conditions are inherently
easier to predict.

## 9. Performance by Distance Band

| Distance Band | Orders | RMSE | MAE | Mean Error |
|---|---:|---:|---:|---:|
| Long | 330 | 5.7321 | 4.4111 | -0.1684 |
| Medium | 1021 | 4.2733 | 3.4119 | 0.1149 |
| Short | 950 | 3.6947 | 2.8819 | -0.0538 |
| missing | 91 | 13.7559 | 10.2799 | 0.5209 |

Prediction error increases across the
observed short, medium and long distance bands.

The missing-distance segment has substantially
higher prediction errors than the other groups.

Its RMSE of 13.7559 minutes is approximately
2.75 times the overall model RMSE.

The results identify missing delivery distance
as an important data-quality and model
reliability risk.

Improving upstream distance availability
should be prioritised.

The production API currently requires a valid
positive distance value. Missing-distance
performance therefore represents an offline
robustness assessment rather than an accepted
API request scenario.

## 10. Model Limitations

- The model was trained on generated data rather
  than independently verified production traffic.
- The training period covers only four months.
- Performance outside the five supported cities
  has not been established.
- Missing distance values substantially reduce
  prediction accuracy.
- Missing weather values are associated with
  increased error in the evaluated test segment.
- The model does not provide calibrated
  prediction intervals.
- Unexpected traffic, road closures and other
  external events may not be adequately captured.
- Restaurant frequency patterns may become
  outdated as customer behaviour changes.
- Test-set segment metrics are descriptive
  and do not include confidence intervals.

## 11. Ethical Considerations

Inaccurate delivery-time predictions may affect
customer satisfaction and operational decisions.

Systematic underestimation may create unrealistic
customer expectations, while overestimation
may discourage customers from placing orders.

Geographical performance differences should
be monitored to reduce unequal service quality.

The model should not be used as the sole basis
for penalising delivery riders or restaurants.

Predictions should be communicated as estimates
rather than guaranteed delivery times.

Customer identifiers and raw request bodies
are excluded from prediction logs.

## 12. Monitoring and Maintenance

The deployed API records:

- Prediction timestamp.
- Model version.
- Endpoint.
- Prediction value.
- Confidence where available.
- Prediction latency.
- Error type when applicable.

ETA confidence is recorded as null because
calibrated prediction uncertainty has not
been implemented.

The monitoring system exposes prediction
counts, error counts and latency distributions.

Drift monitoring evaluates selected numerical
and categorical inputs using PSI and KS
statistics where applicable.

Significant drift should trigger investigation.

Retraining should be considered when sustained
drift is accompanied by degraded model
performance.

Any replacement model must pass the automated
release gates before deployment.

## 13. Verification and Reproduction

Evaluation command:

python -m mlops.model_card_metrics

Release gate command:

python -m mlops.pipeline_gates

API verification command:

python -m tests.api_checks

The final saved model passed the implemented
data-quality, model-performance and
output-validation release gates.

## 14. Model Status

The ETA model is suitable for the evaluated
capstone demonstration environment.

Production deployment would require additional
validation on representative real-world data,
ongoing outcome-based performance monitoring,
security controls and operational testing.
