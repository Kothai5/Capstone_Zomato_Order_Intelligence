# Model Card - Cancellation-Risk Prediction

## 1. Model Overview

| Attribute | Description |
|---|---|
| Project | Zomato Order Intelligence Platform |
| Model name | Cancellation-Risk Prediction Model |
| Algorithm | LogisticRegression |
| Model version | 1.0.0 |
| Problem type | Binary classification |
| Target | cancelled |
| Positive class | 1 - Cancelled |
| Negative class | 0 - Not cancelled |
| Primary metric | PR-AUC (Average Precision) |
| Classification threshold | 0.11 |
| Model artefact | models/cancel_pipeline.joblib |
| Threshold artefact | models/cancel_threshold.json |
| Serving endpoint | POST /predict/cancel-risk |
| Development date | December 2026 |

## 2. Intended Use

The model estimates the probability that
a food order will be cancelled.

Its intended purpose is to support early
identification of potentially high-risk orders
and prioritise appropriate customer support
interventions.

The model is intended to assist operational
decision-making rather than replace human
judgement.

### Intended Users

- Customer support teams.
- Order operations teams.
- Customer experience teams.
- Application developers integrating the
  cancellation-risk API.

### Out-of-Scope Uses

The model should not be used for:

- Automatically cancelling customer orders.
- Denying customer access to services.
- Automatically rejecting refunds.
- Penalising customers, restaurants or riders.
- Treating predicted risk as proof of
  customer misconduct.
- Making unrelated financial or personal
  eligibility decisions.

## 3. Training and Evaluation Data

The model was developed using the generated
Zomato order dataset covering January to April 2026.

| Attribute | Value |
|---|---:|
| Cleaned dataset size | 11960 |
| Training orders | 9568 |
| Test orders | 2392 |
| Training cancellations | 626 |
| Training non-cancellations | 8942 |
| Test cancellations | 157 |
| Test non-cancellations | 2235 |
| Training cancellation rate | 6.5426% |
| Test cancellation rate | 6.5635% |
| Random seed | 42 |

An 80:20 stratified train-test split was used
to preserve the cancellation class distribution.

The dataset contains a substantial class
imbalance because cancellations represent
approximately 6.5% of all orders.

The model was developed using generated data,
which limits the conclusions that can be drawn
about real-world production performance.

## 4. Feature Engineering and Preprocessing

The saved cancellation pipeline contains:

features -> preprocessor -> model

The first pipeline step applies the
build_features function.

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

The preprocessing stage applies missing-value
treatment, numerical scaling and categorical
encoding.

The final transformed feature matrix contains
16 features.

Restaurant frequency statistics are derived
from the training data.

### Leakage Prevention

The cancellation target is excluded from
the predictor variables.

Post-outcome attributes, including actual
delivery time and refund status, are not
used by the final model.

Preprocessing and model fitting are performed
using training data rather than test data.

## 5. Model Selection

Multiple cancellation-risk modelling approaches
were evaluated during Part B.

The final selected model was Default Logistic
Regression, based on the cross-validation
PR-AUC model selection criterion.

A neural-network challenger was also developed
to investigate alternative modelling approaches.

The selected logistic regression pipeline
was fitted on the complete training dataset
and saved as a reusable model artefact.

PR-AUC, calculated using Average Precision,
was selected as the primary evaluation metric
because the positive class is relatively rare.

## 6. Classification Threshold

The final classification threshold is 0.11.

An order is flagged when its predicted
cancellation probability is greater than
or equal to 0.11.

The threshold was selected using the minimum
out-of-fold classification cost per 1000
orders during Part B.

| Cost Assumption | Value |
|---|---:|
| False-negative cost | INR 120 |
| False-positive cost | INR 15 |
| Selected threshold | 0.11 |
| OOF cost per 1000 orders | INR 6313.23 |

The false-negative cost is eight times
the false-positive cost.

Consequently, missing a cancellation is
considered more costly than unnecessarily
flagging a non-cancelled order.

The threshold was selected using training
out-of-fold predictions rather than the
held-out test dataset.

## 7. Overall Test Performance

| Metric | Result |
|---|---:|
| Test orders | 2392 |
| Positive-class prevalence | 0.065635 |
| PR-AUC (Average Precision) | 0.237406 |
| ROC-AUC | 0.763955 |
| Precision | 0.208791 |
| Recall | 0.484076 |
| F1-score | 0.291747 |
| Classification threshold | 0.11 |
| Required minimum PR-AUC | 0.131271 |
| PR-AUC to prevalence ratio | 3.6170 |
| Release gate | PASS |

The model's PR-AUC is approximately 3.62
times the positive-class prevalence.

It exceeds the required minimum of twice
the test positive-class prevalence.

The model identifies approximately 48.41%
of actual cancellations at the selected
classification threshold.

Approximately 20.88% of flagged orders
are actual cancellations.

These results demonstrate useful predictive
signal but also indicate substantial
false-positive and false-negative rates.

## 8. Confusion Matrix

| Actual / Predicted | Not Cancelled (0) | Cancelled (1) |
|---|---:|---:|
| Not Cancelled (0) | 1947 | 288 |
| Cancelled (1) | 81 | 76 |

| Metric | Count |
|---|---:|
| True positives | 76 |
| False positives | 288 |
| True negatives | 1947 |
| False negatives | 81 |
| Total flagged orders | 364 |
| Total test orders | 2392 |

The model flags approximately 15.22%
of test orders.

## 9. Business Cost Evaluation

| Error Type | Count | Unit Cost (INR) | Total Cost (INR) |
|---|---:|---:|---:|
| False negatives | 81 | 120 | 9720 |
| False positives | 288 | 15 | 4320 |
| Total | 369 | | 14040 |

Total test classification cost: INR 14040.

Classification cost per 1000 orders:
INR 5869.57.

For comparison, a policy that never flags
an order would produce 157 false negatives.

Its estimated classification cost would
be INR 18840, or approximately INR 7876.25
per 1000 orders.

The selected model therefore reduces the
estimated classification cost by approximately
25.48% relative to the never-flag policy.

These costs are based on the assignment's
assumed error costs rather than observed
financial losses or realised savings.

## 10. Performance by City

| City | Orders | Positives | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Bengaluru | 518 | 33 | 0.2329 | 0.8058 | 0.2000 | 0.5152 | 0.2881 |
| Delhi | 450 | 25 | 0.2163 | 0.7325 | 0.1923 | 0.4000 | 0.2597 |
| Hyderabad | 426 | 29 | 0.3336 | 0.8037 | 0.2321 | 0.4483 | 0.3059 |
| Mumbai | 525 | 29 | 0.1800 | 0.7166 | 0.1717 | 0.5862 | 0.2656 |
| Pune | 473 | 41 | 0.4027 | 0.7713 | 0.2639 | 0.4634 | 0.3363 |

Pune achieves the highest PR-AUC, precision
and F1-score among the evaluated cities.

Mumbai achieves the highest recall but
has the lowest precision and PR-AUC.

Delhi has the lowest recall.

These differences demonstrate that the
model does not perform uniformly across
all geographical segments.

Differences in cancellation prevalence
should also be considered when comparing
city-level PR-AUC values.

## 11. Fairness Evaluation

Fairness was evaluated using the selected
classification threshold of 0.11.

| City | Actual Cancel Rate | Selection Rate | TPR | FPR | Precision |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 0.0637 | 0.1641 | 0.5152 | 0.1402 | 0.2000 |
| Delhi | 0.0556 | 0.1156 | 0.4000 | 0.0988 | 0.1923 |
| Hyderabad | 0.0681 | 0.1315 | 0.4483 | 0.1083 | 0.2321 |
| Mumbai | 0.0552 | 0.1886 | 0.5862 | 0.1653 | 0.1717 |
| Pune | 0.0867 | 0.1522 | 0.4634 | 0.1227 | 0.2639 |

### Fairness Summary

| Fairness Metric | Result |
|---|---:|
| Demographic parity difference | 0.0730 |
| Equal opportunity difference | 0.1862 |
| Selection ratio | 0.6128 |
| Selection ratio screening threshold | 0.80 |
| Fairness screening result | FLAGGED |

Mumbai has the highest selection rate,
while Delhi has the lowest.

The selection ratio is below the 0.80
screening threshold, indicating a potential
geographical fairness concern.

The number of actual cancellations per
city ranges from 25 to 41.

These relatively small positive-class
sample sizes create uncertainty in the
city-level true-positive rates.

The observed disparities should not be
interpreted as conclusive evidence of
unlawful discrimination.

The evaluation covers geographical groups
only and does not establish fairness across
other demographic characteristics.

### Proposed Fairness Mitigation

Investigate a challenger model using
city-and-class-based sample weighting.

Evaluate whether the approach improves
selection-rate and true-positive-rate
consistency across cities.

The challenger should be evaluated using
validation data before final test assessment.

Potential trade-offs include:

- Reduced overall predictive performance.
- Increased false-positive rates.
- Increased classification costs.
- Changes in probability calibration.

The mitigation is proposed and has not
been implemented or validated.

## 12. Model Limitations

- The positive class represents approximately
  6.5% of all orders.
- The model misses approximately 51.59%
  of actual cancellations at the chosen threshold.
- Most flagged orders do not actually cancel.
- Performance differs across geographical groups.
- The training dataset is generated rather
  than independently verified production data.
- Probability calibration has not been established
  by the current model card evaluation.
- The selected threshold depends on assumed
  business error costs.
- Changes in operational conditions may reduce
  predictive performance.
- City-level fairness estimates are affected
  by small positive-class sample sizes.

## 13. Ethical Considerations

Cancellation-risk predictions should support
customer assistance rather than punitive actions.

A high-risk prediction should not automatically
result in order cancellation, service denial
or refund rejection.

False-positive predictions may cause unnecessary
customer contact and inconvenience.

False-negative predictions may prevent timely
customer support intervention.

Geographical disparities should be monitored
and investigated before wider deployment.

Customer and transaction identifiers are
excluded from prediction logs.

Human review should be available for
consequential operational decisions.

## 14. Monitoring and Human Oversight

The deployed API records prediction
probabilities, model version, latency and
operational error information.

The monitoring system tracks:

- Total successful predictions.
- Total prediction errors.
- Rolling cancellation flag share.
- Prediction latency distribution.

A three-band human oversight policy is
documented separately in the Responsible AI
human oversight section.

The policy is intended to map risk levels
to proportionate support interventions.

It is a proposed operational policy rather
than an implemented customer contact system.

## 15. Verification and Reproduction

Model evaluation command:

python -m mlops.model_card_metrics

Fairness evaluation command:

python -m mlops.fairness

Release gate command:

python -m mlops.pipeline_gates

API verification command:

python -m tests.api_checks

The saved model passed the implemented
predictive-performance and output-validation
release gates.

However, the geographical fairness screening
result remains flagged.

Passing the predictive-performance release
gate does not establish that the model
satisfies every Responsible AI requirement.

## 16. Model Status

The model is suitable for the evaluated
capstone demonstration environment.

Production use should be conditional on
additional fairness investigation, probability
calibration assessment, representative
real-world validation and human oversight.
