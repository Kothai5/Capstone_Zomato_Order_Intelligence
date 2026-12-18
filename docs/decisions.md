# Architecture Decision Records and Risk Register

## Project

Zomato Order Intelligence Platform:
Delivery-Time, Cancellation-Risk and
Support-Assistant System.

## Purpose

This document records significant technical,
business and Responsible AI decisions made
during the development of the platform.

Each decision includes its context,
selected approach and consequences.

---

## ADR-001 - Training-Only Preprocessing and Leakage Prevention

Status: Accepted

### Context

The order dataset contains missing values,
categorical variables and attributes that
may not be available at prediction time.

Using test-set statistics or post-outcome
information during training could introduce
data leakage and produce misleading
evaluation results.

### Decision

Create an 80:20 train-test split using
random seed 42 and cancellation stratification.

Derive preprocessing statistics and restaurant
frequency encoding from training data.

Package feature engineering, preprocessing
and model prediction into reusable pipelines.

Exclude target and post-outcome attributes
from the selected predictor features.

### Consequence

The approach improves evaluation integrity
and consistency between training and serving.

The fitted pipelines can be reused without
manually reconstructing preprocessing steps.

However, the training-derived preprocessing
statistics may become outdated when
operational conditions change.

---

## ADR-002 - Selection of XGBRegressor for ETA Prediction

Status: Accepted

### Context

The business requires reliable delivery-time
predictions with at least a 30% reduction
in test RMSE relative to a training-mean
baseline.

Multiple linear and non-linear regression
approaches were investigated during Part B.

### Decision

Retain XGBRegressor as the final ETA
prediction model and save the complete
fitted pipeline.

Use RMSE as the primary evaluation metric.

### Consequence

The final model achieves a test RMSE
of 4.994779 minutes compared with the
baseline RMSE of 14.749624 minutes.

The resulting improvement of 66.1362%
exceeds the required performance criterion.

However, the model is less directly
interpretable than a simple linear model.

The missing-distance segment also has
substantially higher prediction errors,
requiring additional data-quality controls.

---

## ADR-003 - Cost-Sensitive Cancellation Threshold

Status: Accepted

### Context

Order cancellations represent approximately
6.5% of the dataset.

Accuracy alone would be misleading because
the majority of orders are not cancelled.

Missing a cancellation is assigned a higher
business cost than unnecessarily flagging
a non-cancelled order.

### Decision

Select Default Logistic Regression based
on cross-validation PR-AUC.

Use Average Precision as the primary
model evaluation metric.

Select the classification threshold using
minimum out-of-fold classification cost.

Adopt the final threshold of 0.11 using:

- False-negative cost: INR 120.
- False-positive cost: INR 15.

### Consequence

The final model achieves a test PR-AUC
of 0.237406.

At the selected threshold, the estimated
classification cost is INR 5869.57 per
1000 test orders.

This represents approximately 25.48%
lower estimated classification cost than
a policy that never flags an order.

However, the model produces 288 false
positives and misses 81 actual cancellations
in the test dataset.

The threshold therefore requires human
oversight and periodic cost review.

---

## ADR-004 - Deterministic Grounded Support Assistant

Status: Accepted

### Context

The support assistant must answer questions
using the supplied help centre knowledge base
while reducing unsupported responses,
prompt injection and privacy risks.

The project also needs to support a
reproducible, low-cost implementation.

### Decision

Use a deterministic grounded generation
stub instead of a paid external LLM.

Use the all-MiniLM-L6-v2 embedding model
for semantic retrieval and a cross-encoder
for reranking.

Apply a retrieval similarity threshold
of 0.30 to refuse insufficiently supported
questions.

Implement input and output guardrails.

### Consequence

The approach reduces external API dependency,
generation costs and variability.

It supports reproducible demonstrations
and evaluation.

However, the deterministic assistant has
limited conversational flexibility and
cannot provide the same language generation
capabilities as a full generative model.

Retrieval and guardrail failures remain
possible and require continued evaluation.

---

## ADR-005 - Identifier-Free Prediction Logging

Status: Accepted

### Context

Prediction monitoring requires operational
metadata, latency measurements and
prediction values.

Recording complete customer requests or
identifiers would introduce unnecessary
privacy exposure.

### Decision

Exclude customer, user, restaurant,
order and ticket identifiers from
prediction logs.

Do not store raw request bodies,
support messages or credentials.

Retain only operational metadata required
for monitoring.

Exclude identifiers entirely rather than
pseudonymising them.

### Consequence

The approach reduces unnecessary personal
data collection and record-linkage risks.

It supports the implemented monitoring
requirements without maintaining additional
identifier mapping tables.

However, individual prediction tracing
and joining predictions with eventual
outcomes become more difficult.

Timestamps and prediction values may
still permit indirect linkage.

Therefore, the logs are not claimed
to be fully anonymous.

---

## ADR-006 - Automated Release Gates and Drift Monitoring

Status: Accepted

### Context

Model performance and data quality may
change over time.

Deploying a model without automated
validation may introduce operational
failures and degraded predictions.

### Decision

Implement automated release gates covering:

- Data-quality validation.
- Model-performance validation.
- Output validation.

Block release when a required gate fails.

Implement prediction monitoring and
feature drift evaluation using PSI and
KS statistics where applicable.

Investigate significant drift above
a PSI threshold of 0.20.

Consider retraining when sustained drift
is accompanied by degraded model performance.

### Consequence

The release gate implementation passed
the normal evaluation and blocked the
simulated data-quality failure.

The drift evaluation identified significant
drift in distance and weather under
the simulated distribution shift.

The approach improves operational
visibility and deployment discipline.

However, input drift does not necessarily
indicate degraded predictive performance.

The current monitoring implementation
does not establish a complete production
outcome-feedback system.

The predictive-performance gates also do
not automatically block deployment based
on the fairness screening result.

A separate Responsible AI review is
required before production deployment.

---

## Risk Register

### Risk Assessment Approach

Likelihood and impact are qualitative
engineering assessments for the proposed
production environment.

They are not statistically estimated
probabilities.

| Risk ID | Risk | Likelihood | Impact | Mitigation | Status |
|---|---|---|---|---|---|
| R01 | Missing delivery distance reduces ETA accuracy | High | High | Require valid positive distance at the API boundary and improve upstream data completeness | Partially mitigated |
| R02 | Missing weather increases ETA prediction error | Medium | Medium | Improve weather-data availability and monitor missing-value rates | Open |
| R03 | Geographical fairness disparity in cancellation predictions | Medium | High | Investigate city-and-class sample weighting and evaluate fairness-performance trade-offs | Open |
| R04 | Input distribution drift | Medium | High | Monitor PSI and KS statistics and investigate significant drift | Partially mitigated |
| R05 | False-positive cancellation predictions cause unnecessary customer contact | High | Medium | Apply proportionate interventions and human oversight | Open |
| R06 | False-negative cancellation predictions miss intervention opportunities | High | High | Use cost-sensitive thresholds and monitor recall | Partially mitigated |
| R07 | Personal information exposure through logs or support text | Medium | High | Exclude identifiers and raw requests, mask recognised PII and implement production access controls | Partially mitigated |
| R08 | Prompt injection or unsupported support answers | Medium | High | Apply input guardrails, retrieval thresholds and output validation | Partially mitigated |
| R09 | Generated training data does not represent production conditions | High | High | Validate models on representative real-world data before production deployment | Open |
| R10 | Docker build or runtime incompatibility | Medium | Medium | Validate container build, dependencies and health endpoint in a Docker-enabled environment | Open |
| R11 | Monitoring state resets or grows excessively | Medium | Medium | Introduce persistent monitoring storage and bounded latency aggregation | Open |
| R12 | Prediction probabilities are not adequately calibrated | Medium | High | Evaluate probability calibration and validate intervention thresholds | Open |

## Priority Risks

### Missing Delivery Distance

The missing-distance test segment contains
91 orders and has an RMSE of 13.7559 minutes.

This is approximately 2.75 times the
overall ETA model RMSE.

The API requires a positive delivery
distance, reducing exposure to missing
distance values during normal serving.

However, upstream data-quality failures
may prevent predictions from being
generated.

### Geographical Fairness

The cancellation model's selection ratio
is 0.6128, below the screening threshold
of 0.80.

The equal opportunity difference is 0.1862.

These results require further investigation
before unrestricted production deployment.

### Model Generalisation

Both models were evaluated using generated
data.

Successful capstone evaluation does not
establish equivalent performance under
real-world production conditions.

### Container Verification

A Dockerfile and pinned dependency
configuration were prepared.

Docker was unavailable in the local
development environment.

Container build and runtime execution
have therefore not been verified.

Local API and dependency verification
were performed instead.

## Risk Review and Governance

The risk register should be reviewed:

- Before deploying a new model version.
- Following significant feature drift.
- Following material performance degradation.
- When data schemas or business costs change.
- Following privacy or security incidents.
- When fairness disparities are identified.

High-impact unresolved risks should be
reviewed by the relevant operational,
engineering and governance stakeholders
before production deployment.

## Final Decision

The platform is suitable for demonstration
within the evaluated capstone environment.

Production deployment remains conditional
on representative data validation,
additional fairness investigation,
security and privacy controls,
container verification and human oversight.
