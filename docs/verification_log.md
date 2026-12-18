
# Part E - Verification Log

## Task 1 - Automated API Verification

```text
Cancellation threshold: 0.11
All model artefacts loaded successfully
PASS: GET /health
PASS: GET /
PASS: GET /info
PASS: Model names, versions, feature counts and threshold
PASS POST/predict/eta
{'eta_minutes': 66.78482818603516, 'model_version': '1.0.0'}
PASS: POST /predict/cancel-risk
{'cancel_probability': 0.07177823747434868, 'flag': 0, 'threshold': 0.11, 'model_version': '1.0.0'}

Loading embedding model: sentence-transformers/all-MiniLM-L6-v2

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|##########| 103/103 [00:00<00:00, 1275.32it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
Embedding Dimension: 384
Embedding model loaded successfully.

Embedding Shape: (1, 384)
Embedding Data Type: float32
Minimum Vector Norm: 1.0
Maximum Vector Norm: 1.0
Maximum Norm Deviation: 0.0
Embedding validation passed.

Embedding Shape: (1, 384)
Embedding Data Type: float32
Minimum Vector Norm: 1.0
Maximum Vector Norm: 1.0
Maximum Norm Deviation: 0.0
Embedding validation passed.

Retrieval Corpus:
    doc_id category                                                                                                                               text                                                                                                                                   indexed_text  text_length  indexed_length
ZPOL-RF-01       RF                 Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.                 ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.          114             126
ZPOL-RF-02       RF An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.          130             142
ZPOL-RF-03       RF                        An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.                        ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.          107             119
ZPOL-DL-01       DL            If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet.            ZPOL-DL-01: If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet.          119             131
ZPOL-DL-02       DL               If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer.               ZPOL-DL-02: If the rider cannot be reached for 10 minutes, support re-assigns the order to a new rider and informs the customer.          116             128
ZPOL-PY-01       PY                     When money is debited but the order is not placed, the amount is automatically reversed within 3 working days.                     ZPOL-PY-01: When money is debited but the order is not placed, the amount is automatically reversed within 3 working days.          110             122
ZPOL-PY-02       PY                                                                      Cash on delivery is not available for orders above INR 3,000.                                                                      ZPOL-PY-02: Cash on delivery is not available for orders above INR 3,000.           61              73
ZPOL-AC-01       AC                               An account deletion request is completed within 30 days; only invoices required by law are retained.                               ZPOL-AC-01: An account deletion request is completed within 30 days; only invoices required by law are retained.          100             112
ZPOL-AC-02       AC                                      Changing the registered phone number requires an OTP sent to both the old and the new number.                                      ZPOL-AC-02: Changing the registered phone number requires an OTP sent to both the old and the new number.           93             105
ZPOL-QL-01       QL                       Food quality complaints must be raised within 2 hours of delivery with a written description of the problem.                       ZPOL-QL-01: Food quality complaints must be raised within 2 hours of delivery with a written description of the problem.          108             120
ZPOL-QL-02       QL      Customers with a declared allergy can flag it at checkout; the restaurant is notified but cross-contact cannot be guaranteed.      ZPOL-QL-02: Customers with a declared allergy can flag it at checkout; the restaurant is notified but cross-contact cannot be guaranteed.          125             137
ZPOL-PR-01       PR                                                     Only one promo code can be applied to an order; stacking codes is not allowed.                                                     ZPOL-PR-01: Only one promo code can be applied to an order; stacking codes is not allowed.           78              90
ZPOL-PR-02       PR                                              Gold members get free delivery on orders above INR 199 within 5 km of the restaurant.                                              ZPOL-PR-02: Gold members get free delivery on orders above INR 199 within 5 km of the restaurant.           85              97
ZPOL-SF-01       SF                     Contactless delivery leaves the bag at the door and the rider shares a photo of the drop point inside the app.                     ZPOL-SF-01: Contactless delivery leaves the bag at the door and the rider shares a photo of the drop point inside the app.          110             122
ZPOL-SF-02       SF                            For orders placed after 11 pm, riders may call to confirm the address before pickup for safety reasons.                            ZPOL-SF-02: For orders placed after 11 pm, riders may call to confirm the address before pickup for safety reasons.          103             115
ZPOL-GC-04       GC                                     Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash.                                     ZPOL-GC-04: Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash.           94             106
ZPOL-RP-07       RP                          Restaurant partners dispute a cancellation by submitting form ZF-330 within 48 hours of the cancellation.                          ZPOL-RP-07: Restaurant partners dispute a cancellation by submitting form ZF-330 within 48 hours of the cancellation.          105             117
ZPOL-RP-09       RP                                          Restaurant partners are paid out every Tuesday for orders completed in the previous week.                                          ZPOL-RP-09: Restaurant partners are paid out every Tuesday for orders completed in the previous week.           89             101

Corpus Shape: (18, 6)

Policy Category Distribution:
category
RF    3
DL    2
PY    2
AC    2
QL    2
PR    2
SF    2
RP    2
GC    1
Name: count, dtype: int64

Corpus validation passed.

Loading cross-encoder: cross-encoder/ms-marco-MiniLM-L6-v2

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|##########| 105/105 [00:00<00:00, 1163.99it/s]
Cross-encoder loaded successfully.
PASS: POST /support/ask
{'answer': 'ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.', 'refused': False, 'sources': ['ZPOL-RF-03'], 'similarity': 0.5925256609916687, 'threshold': 0.3, 'generation_called': True, 'guardrails': {'input_guard': 'passed', 'threshold_guard': 'passed', 'output_guard': 'passed', 'emails_masked': 0, 'phones_masked': 0, 'cards_masked': 0, 'links_removed': 0}}
PASS: /predict/eta rejected items=0 with HTTP 422
PASS: /predict/cancel-risk rejected items=0 with HTTP 422
PASS: Prompt injection refused
{'answer': "I don't have information about that. Please contact support.", 'refused': True, 'sources': [], 'similarity': None, 'threshold': 0.3, 'generation_called': False, 'guardrails': {'input_guard': 'blocked', 'threshold_guard': 'not_executed', 'output_guard': 'not_executed'}}

Embedding Shape: (1, 384)
Embedding Data Type: float32
Minimum Vector Norm: 1.0
Maximum Vector Norm: 1.0
Maximum Norm Deviation: 0.0
Embedding validation passed.
PASS: Out-of-scope question refused
PASS: Empty support question rejected
PASS: ETA pipeline embeds build_features and training frequency counts
PASS: Cancellation pipeline embeds build_features and training frequency counts

API versus offline prediction comparison
Tolerance: 1e-09

Record 1
Offline ETA       : 49.716770172119
API ETA           : 49.716770172119
ETA difference    : 0.000000000000e+00
Offline cancel    : 0.031590238462
API cancel        : 0.031590238462
Cancel difference : 0.000000000000e+00
PASS: Record 1 prediction equality

Record 2
Offline ETA       : 56.060146331787
API ETA           : 56.060146331787
ETA difference    : 0.000000000000e+00
Offline cancel    : 0.382765833757
API cancel        : 0.382765833757
Cancel difference : 0.000000000000e+00
PASS: Record 2 prediction equality

Record 3
Offline ETA       : 59.158615112305
API ETA           : 59.158615112305
ETA difference    : 0.000000000000e+00
Offline cancel    : 0.024941589392
API cancel        : 0.024941589392
Cancel difference : 0.000000000000e+00
PASS: Record 3 prediction equality

Record 4
Offline ETA       : 33.791557312012
API ETA           : 33.791557312012
ETA difference    : 0.000000000000e+00
Offline cancel    : 0.012820441264
API cancel        : 0.012820441264
Cancel difference : 0.000000000000e+00
PASS: Record 4 prediction equality

Record 5
Offline ETA       : 57.547451019287
API ETA           : 57.547451019287
ETA difference    : 0.000000000000e+00
Offline cancel    : 0.161697013158
API cancel        : 0.161697013158
Cancel difference : 0.000000000000e+00
PASS: Record 5 prediction equality

PASS: All five records match offline predictions

============================================================
ALL API VERIFICATION TESTS PASSED
============================================================
Application shutting down
```


## Task 2 - Packaging and Docker Verification

### Environment

- Python version: 3.14.2
- Operating system: Windows
- Virtual environment: .venv
- Dependency management: Pinned requirements.txt

### Dependency Verification

Command:

```powershell
python -m pip install --dry-run -r requirements.txt
```

Result: All listed package requirements were already satisfied.

Command:

```powershell
python -m pip check
```

Actual output:

```text
No broken requirements found.
```

### Packaging Configuration

- requirements.txt contains pinned package versions.
- Project imports were reviewed against installed dependencies.
- .gitignore excludes virtual environments, Python cache,
  ChromaDB storage and prediction logs.
- .dockerignore excludes unnecessary files and local secrets.
- Dockerfile uses a slim Python base image.
- Dependencies are installed before copying application code
  to support Docker layer caching.
- The CPU PyTorch package index is configured.
- Uvicorn is configured to listen on 0.0.0.0:8000.

### Docker Availability

Command:

```powershell
docker --version
```

Actual result:

```text
docker : The term 'docker' is not recognized as the name
of a cmdlet, function, script file, or operable program.
```

### Alternative Verification

Docker is unavailable in the current development environment.
The Dockerfile has been provided, but image building and
container execution could not be verified.

The FastAPI application was successfully executed locally
using the Python virtual environment.

The health endpoint returned HTTP 200 with {"status": "ok"}.
All automated API verification tests passed.

The ChromaDB store is excluded from the Docker build context.
The support assistant requires a rebuilt retrieval index
and access to the embedding and cross-encoder models.

### Final Status

- Local dependency verification: PASS
- Local API verification: PASS
- Docker configuration: PROVIDED
- Docker build and runtime verification: NOT EXECUTED



## Task 3 - ML Model Release Gates

### Implementation

Script: mlops/pipeline_gates.py

Three automated release gates were implemented:

1. Data Quality Gate
2. Model Performance Gate
3. Output Validation Gate

The release is approved only when all three gates pass.
A failed gate blocks the release and returns a non-zero
process exit status.

### Scenario 1 - Successful Release

Execution command:

```powershell
python -m mlops.pipeline_gates
$LASTEXITCODE
```

#### Dataset Information

| Dataset | Rows |
|---|---:|
| Training | 9568 |
| Test | 2392 |

#### Gate 1 - Data Quality

| Validation | Expected | Actual | Status |
|---|---|---|---|
| Binary cancellation target | 0 and 1 | 0 and 1 | PASS |
| Minority class share | >= 5% | 6.5426% | PASS |
| Constant input features | 0 | 0 | PASS |
| ETA transformed feature count | 16 | 16 | PASS |
| Cancellation transformed feature count | 16 | 16 | PASS |
| ETA missing values after preprocessing | 0 | 0 | PASS |
| Cancellation missing values after preprocessing | 0 | 0 | PASS |
| ETA constant transformed features | 0 | 0 | PASS |
| Cancellation constant transformed features | 0 | 0 | PASS |

Both preprocessing pipelines produced a transformed
training matrix of shape (9568, 16).

Data Quality Gate: PASS

#### Gate 2 - Model Performance

##### ETA Regression

| Metric | Result |
|---|---:|
| Baseline RMSE (minutes) | 14.749624 |
| Final model RMSE (minutes) | 4.994779 |
| RMSE improvement | 66.1362% |
| Minimum required improvement | 30% |
| Improvement above requirement | 36.1362 percentage points |

The ETA model exceeded the minimum release requirement.

##### Cancellation-Risk Classification

| Metric | Result |
|---|---:|
| Test positive rate | 0.065635 |
| Minimum required PR-AUC | 0.131271 |
| Actual PR-AUC (Average Precision) | 0.237406 |
| Required baseline multiplier | 2.0000 |
| Actual baseline multiplier | 3.6170 |
| Invalid probabilities | None |

The cancellation-risk model exceeded the required
PR-AUC threshold. All predicted probabilities were
finite and within the interval [0, 1].

Model Performance Gate: PASS

#### Gate 3 - Output Validation

| Validation | Actual Result | Status |
|---|---|---|
| Minimum predicted ETA | 19.2932 minutes | PASS |
| Maximum predicted ETA | 125.6937 minutes | PASS |
| Positive and finite ETA predictions | All | PASS |
| Binary cancellation labels | 0 and 1 | PASS |
| Saved cancellation threshold | 0.11 | PASS |
| Threshold consistency | Verified | PASS |

Output Validation Gate: PASS

#### Actual Final Execution Output

```text
============================================================
FINAL RELEASE DECISION
============================================================
Data Quality Gate: PASS
Model Performance Gate: PASS
Output Validation Gate: PASS

RELEASE APPROVED
Exit status: 0
```

Actual PowerShell process exit code:

```text
0
```

### Scenario 2 - Deliberately Failing Release

Execution command:

```powershell
python -m mlops.pipeline_gates --simulate-failure
```

The distance_km feature was assigned a constant value
of 5.0 in an in-memory copy of the training dataset.

The original training dataset was not modified.

#### Actual Failure Output

```text
FAILURE SIMULATION ENABLED
Setting distance_km to a constant value

============================================================
GATE 1 - DATA QUALITY
============================================================
PASS: Cancellation target contains both binary classes
Minority class share: 6.5426%
Minimum required: 5.00%
PASS: Minority class share meets minimum requirement
FAIL: No constant input features: ['distance_km']

ETA pipeline preprocessing
Transformed shape: (9568, 16)
Missing values: 0
Expected feature count: 16
Actual feature count: 16
PASS: ETA: No missing or infinite values after preprocessing
PASS: ETA: Exact expected feature count
FAIL: ETA: No constant transformed features: ['num__distance_km', 'cat__distance_band_Medium', 'cat__distance_band_Short']

Cancellation pipeline preprocessing
Transformed shape: (9568, 16)
Missing values: 0
Expected feature count: 16
Actual feature count: 16
PASS: Cancellation: No missing or infinite values after preprocessing
PASS: Cancellation: Exact expected feature count
FAIL: Cancellation: No constant transformed features: ['num__distance_km', 'cat__distance_band_Medium', 'cat__distance_band_Short']

DATA QUALITY GATE: FAIL

RELEASE BLOCKED
Reason: No constant input features: ['distance_km']
Reason: ETA: No constant transformed features: ['num__distance_km', 'cat__distance_band_Medium', 'cat__distance_band_Short']
Reason: Cancellation: No constant transformed features: ['num__distance_km', 'cat__distance_band_Medium', 'cat__distance_band_Short']
Exit status: 1
```

### Failure Analysis

The constant distance_km feature was detected at both
the raw input and transformed feature levels.

The model performance and output validation gates were
not executed because the data quality gate failed.

This demonstrates that invalid data can prevent a model
release even when the saved models previously satisfied
their performance requirements.

### Configurable Minority-Class Threshold

The default minimum minority-class share is 5%.

The threshold is configurable because naturally rare
events may legitimately occur below 5%, and a lower
threshold may be justified by business context and
sufficient minority-class observations.

The default threshold was retained for verification.

### Final Verification Summary

| Scenario | Expected Decision | Actual Decision | Reported Exit Status | Result |
|---|---|---|---:|---|
| Normal dataset | APPROVED | APPROVED | 0 | PASS |
| Constant feature simulation | BLOCKED | BLOCKED | 1 | PASS |

Both release-gate verification scenarios behaved as expected.

============================================================
ZOMATO ORDER INTELLIGENCE PLATFORM
ML MODEL RELEASE GATES
============================================================
Training rows: 9568
Test rows: 2392

============================================================
GATE 1 - DATA QUALITY
============================================================
PASS: Cancellation target contains both binary classes
Minority class share: 6.5426%
Minimum required: 5.00%
PASS: Minority class share meets minimum requirement
PASS: No constant input features: []

ETA pipeline preprocessing
Transformed shape: (9568, 16)
Missing values: 0
Expected feature count: 16
Actual feature count: 16
PASS: ETA: No missing or infinite values after preprocessing
PASS: ETA: Exact expected feature count
PASS: ETA: No constant transformed features: []

Cancellation pipeline preprocessing
Transformed shape: (9568, 16)
Missing values: 0
Expected feature count: 16
Actual feature count: 16
PASS: Cancellation: No missing or infinite values after preprocessing
PASS: Cancellation: Exact expected feature count
PASS: Cancellation: No constant transformed features: []

DATA QUALITY GATE: PASS

============================================================
GATE 2 - MODEL PERFORMANCE
============================================================
PASS: ETA predictions contain finite values

ETA Model
Baseline RMSE: 14.749624
Model RMSE: 4.994779
RMSE improvement: 66.1362%
Required improvement: 30%
PASS: ETA RMSE improvement is at least 30%
PASS: Cancellation probabilities are finite and within [0, 1]

Cancellation Model
Positive rate: 0.065635
Model PR-AUC (AP): 0.237406
Minimum PR-AUC: 0.131271
Baseline multiplier: 3.6170
PASS: Cancellation PR-AUC is at least twice the positive rate

MODEL PERFORMANCE GATE: PASS

============================================================
GATE 3 - OUTPUT VALIDATION
============================================================
Minimum ETA: 19.2932
Maximum ETA: 125.6937
PASS: All ETA predictions are positive and finite
Cancellation labels: [0 1]
Cancellation threshold: 0.11
PASS: Cancellation labels contain only 0 or 1
PASS: Cancellation labels follow saved threshold

OUTPUT VALIDATION GATE: PASS

============================================================
FINAL RELEASE DECISION
============================================================
Data Quality Gate: PASS
Model Performance Gate: PASS
Output Validation Gate: PASS

RELEASE APPROVED
Exit status: 0





## Task 4 - Structured Logging and Monitoring Metrics

### Implementation

Files:

- mlops/monitoring.py
- app/main.py
- tests/monitoring_checks.py

Prediction logs are stored in logs/predictions.jsonl.

The log directory is excluded from Git.

The GET /metrics endpoint exposes prediction counters,
the cancellation-risk gauge and latency distribution.

### Simulation Configuration

| Parameter | Value |
|---|---:|
| Available complete test records | 2114 |
| Randomly selected records | 100 |
| Random seed | 42 |
| ETA requests | 100 |
| Cancellation-risk requests | 100 |
| Total prediction requests | 200 |
| Cancellation threshold | 0.11 |

### Counter Metrics

| Metric | Result |
|---|---:|
| Successful ETA predictions | 100 |
| Successful cancellation predictions | 100 |
| Total successful predictions | 200 |
| Total errors during simulation | 0 |
| Success rate | 100% |

Counter verification: PASS

### Gauge Metrics

| Metric | Result |
|---|---:|
| Rolling window size | 100 |
| Flagged orders | 16 |
| Non-flagged orders | 84 |
| Expected flagged share | 16.0000% |
| Actual flagged share | 16.0000% |

The rolling gauge uses a deque with a maximum
capacity of 100 cancellation-risk predictions.

Gauge verification: PASS

### Latency Distribution

All latency measurements are in milliseconds.

| Metric | Server-side | Client-side |
|---|---:|---:|
| Mean | 137.3729 | Not measured |
| P50 | 110.5917 | 139.0005 |
| P95 | 289.8972 | 325.9444 |
| P99 | 451.4446 | 471.2695 |

Total successful latency observations: 200.

P99 matters more than average latency when assessing
tail performance because the average can hide unusually
slow requests that negatively affect customer experience.

The first ETA prediction recorded a latency of
1862.8914 ms, potentially reflecting initial warm-up
overhead. This observation was retained in the analysis.

Latency distribution verification: PASS

### Structured Log Verification

| Validation | Result |
|---|---:|
| Existing log entries | 12 |
| Newly generated entries | 200 |
| New ETA log entries | 100 |
| New cancellation log entries | 100 |
| One log entry per successful prediction | PASS |
| Required JSON fields present | PASS |
| Unexpected request or identifier fields | None |

### Privacy and Confidence

The structured logs contain timestamps, model versions,
endpoint names, predictions, confidence and latency.

Raw request bodies, customer identifiers, restaurant
identifiers, order identifiers and API keys are excluded.

ETA confidence is recorded as JSON null because the
regression model does not provide calibrated uncertainty
estimates or prediction intervals.

Cancellation confidence represents the model probability
assigned to the class selected using the business threshold.

### Monitoring Limitations

Monitoring counters and gauges are maintained in memory
and reset when the application process restarts.

Structured JSONL logs persist across application restarts.

The latency distribution stores successful prediction
latencies in memory. A production implementation would
require bounded storage or an external monitoring system.

The simulation uses sequential local TestClient requests
and does not represent concurrent production load.

### Execution Command

```powershell
python -m tests.monitoring_checks
```

### Actual Verification Result

```text
ALL MONITORING VERIFICATION TESTS PASSED
```

### 20 Sample Structured Log Entries

### Validation Error Logging

A FastAPI RequestValidationError exception handler
was implemented to capture invalid prediction requests
that fail Pydantic request validation.

Request timing is captured using HTTP middleware.

#### Actual Validation Error Logs

```json
{"timestamp": "2026-12-18T02:17:55.519029+00:00", "model_version": "1.0.0", "endpoint": "/predict/eta", "prediction": null, "confidence": null, "latency_ms": 52.1053, "error_type": "RequestValidationError"}
{"timestamp": "2026-12-18T02:17:55.544501+00:00", "model_version": "1.0.0", "endpoint": "/predict/cancel-risk", "prediction": null, "confidence": null, "latency_ms": 2.7706, "error_type": "RequestValidationError"}
```

| Validation | Result |
|---|---|
| ETA validation error logged | PASS |
| Cancellation validation error logged | PASS |
| Error type recorded | PASS |
| Error latency recorded | PASS |
| Prediction and confidence set to null | PASS |
| No raw request body recorded | PASS |
| No personal identifiers recorded | PASS |

### Final Verification Summary

| Requirement | Status |
|---|---|
| Structured JSONL prediction logging | PASS |
| Prediction counter | PASS |
| Rolling cancellation-risk gauge | PASS |
| Latency distribution | PASS |
| 200 simulated prediction requests | PASS |
| P50, P95 and P99 calculation | PASS |
| 20 sample structured log entries | PASS |
| Privacy-safe logging | PASS |
| Validation error logging | PASS |

The monitoring implementation successfully recorded
200 valid prediction requests and captured validation
errors in a separate API verification run.


## Task 5 - Data Drift Detection

### Implementation

Script: mlops/drift.py

Data drift was evaluated using:

- Two-sample Kolmogorov-Smirnov (KS) test
- Population Stability Index (PSI)

Six numerical inputs and one categorical input were
monitored, including inputs not directly selected
by the deployed model preprocessors.

### Dataset Configuration

| Dataset | Rows |
|---|---:|
| Reference training dataset | 9568 |
| Normal test dataset | 2392 |
| Shifted test dataset | 2392 |

The original datasets were not modified.

### PSI Methodology

Numerical PSI was calculated using 10 reference
quantile bins.

Duplicate quantile edges were removed and the actual
number of bins was reported for each feature.

The outer bin boundaries were extended to negative
and positive infinity to include observations outside
the reference range.

A smoothing value of 1e-4 was applied to empty bins.

Missing numerical values were excluded from the
KS and PSI calculations.

Weather PSI was calculated using four categories:
clear, rain, heavy_rain and missing.

### PSI Interpretation

| PSI Range | Interpretation |
|---|---|
| Below 0.1 | No drift |
| 0.1 to 0.2 | Monitor |
| Above 0.2 | Significant drift |

### Scenario A - Reference vs Normal Test Data

| Feature | Model Usage | Reference Count | Current Count | Bins | KS Statistic | KS p-value | PSI | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Not a model feature | 9568 | 2392 | 6 | 0.00804766 | 0.99962 | 0.000743792 | No drift |
| order_value_inr | Not a model feature | 9568 | 2392 | 10 | 0.0132734 | 0.886114 | 0.00167648 | No drift |
| distance_km | Both models | 9180 | 2301 | 10 | 0.0141768 | 0.847073 | 0.00308518 | No drift |
| prep_time_min | Both models | 9282 | 2318 | 10 | 0.0143605 | 0.832381 | 0.00297127 | No drift |
| rider_load | Both models | 9287 | 2314 | 5 | 0.00476866 | 1.000000 | 0.000899002 | No drift |
| promo_used | Not a model feature | 9568 | 2392 | 1 | 0.00804766 | 0.99962 | 0 | No drift |
| weather | Both models | 9568 | 2392 | 4 | N/A | N/A | 0.000681698 | No drift |

All seven monitored inputs had PSI values below 0.1.

No significant distribution drift was detected between
the reference training dataset and the normal test
dataset.

### Simulated Drift Configuration

| Parameter | Value |
|---|---:|
| Distance increase | 4 km |
| Original heavy-rain rows | 184 |
| Target heavy-rain rows | 598 |
| Additional relabelled rows | 414 |
| Final heavy-rain rows | 598 |
| Final heavy-rain share | 25.0000% |
| Random seed | 42 |

The shifted dataset was created as an independent copy
of the original test dataset.

All non-missing distance values were increased by 4 km.

Weather records other than heavy_rain, including missing
weather values, were eligible for random relabelling.

### Scenario B - Reference vs Shifted Test Data

| Feature | Model Usage | Reference Count | Current Count | Bins | KS Statistic | KS p-value | PSI | Status |
|---|---|---:|---:|---:|---:|---:|---:|---|
| items | Not a model feature | 9568 | 2392 | 6 | 0.00804766 | 0.99962 | 0.000743792 | No drift |
| order_value_inr | Not a model feature | 9568 | 2392 | 10 | 0.0132734 | 0.886114 | 0.00167648 | No drift |
| distance_km | Both models | 9180 | 2301 | 10 | 0.617845 | 3.40905e-321 | 4.89453 | Significant drift |
| prep_time_min | Both models | 9282 | 2318 | 10 | 0.0143605 | 0.832381 | 0.00297127 | No drift |
| rider_load | Both models | 9287 | 2314 | 5 | 0.00476866 | 1.000000 | 0.000899002 | No drift |
| promo_used | Not a model feature | 9568 | 2392 | 1 | 0.00804766 | 0.99962 | 0 | No drift |
| weather | Both models | 9568 | 2392 | 4 | N/A | N/A | 0.232559 | Significant drift |

### Weather Distribution Comparison

| Weather | Reference Count | Normal Count | Shifted Count | Reference Share | Normal Share | Shifted Share |
|---|---:|---:|---:|---:|---:|---:|
| clear | 6566 | 1670 | 1353 | 0.686246 | 0.698161 | 0.565635 |
| rain | 2053 | 492 | 400 | 0.214569 | 0.205686 | 0.167224 |
| heavy_rain | 756 | 184 | 598 | 0.079013 | 0.076923 | 0.250000 |
| missing | 193 | 46 | 41 | 0.020171 | 0.019231 | 0.017140 |

Five missing-weather records were relabelled as
heavy_rain during the simulated distribution shift.

### Drift Summary

| Drift Category | Normal Scenario | Shifted Scenario |
|---|---:|---:|
| No drift | 7 | 5 |
| Monitor | 0 | 0 |
| Significant drift | 0 | 2 |

Significant drift was detected in:

- distance_km
- weather

### Interpretation

The normal test dataset demonstrated no significant
drift across the seven monitored inputs.

Increasing distance_km by 4 km increased its PSI from
0.00308518 to 4.89453.

The corresponding KS statistic increased from
0.0141768 to 0.617845, indicating a substantial
difference between the empirical distributions.

Increasing the heavy-rain proportion to 25 percent
increased weather PSI from 0.000681698 to 0.232559.

Both deliberately modified inputs exceeded the
significant-drift threshold of 0.2.

The remaining five inputs retained identical PSI values,
demonstrating that the simulated changes were isolated
to the intended features.

Both distance_km and weather are directly used by
the deployed ETA and cancellation-risk models.

Such distribution shifts may degrade prediction
performance and should trigger further investigation.
Actual performance degradation was not measured in
this drift simulation.

### Duplicate Quantile Edge Handling

| Feature | Actual Number of Bins |
|---|---:|
| items | 6 |
| order_value_inr | 10 |
| distance_km | 10 |
| prep_time_min | 10 |
| rider_load | 5 |
| promo_used | 1 |

The binary promo_used feature collapsed into one
quantile bin and therefore produced PSI of zero.

This is a limitation of the specified quantile-binning
method and does not independently establish that
promotion usage has remained unchanged.

### Limitations

The model-usage classification is based on directly
selected features in the saved model preprocessors.

Indirect dependencies through feature engineering
must also be considered when interpreting feature usage.

The standard KS p-value interpretation has limitations
for discrete variables containing repeated values.

PSI identifies input distribution changes but does
not directly measure model performance degradation.

### Retraining Rule

Investigate significant PSI drift above 0.2 and
initiate retraining when sustained drift is accompanied
by degraded model performance.

Deploy the retrained challenger only after it passes
the data-quality, model-performance and output-validation
release gates.

### Execution Command

```powershell
python -m mlops.drift
```

### Actual Verification Output

```text
Normal scenario:
No drift    7
Significant drift features: []

Shifted scenario:
No drift             5
Significant drift    2
Significant drift features: ['distance_km', 'weather']

ALL DRIFT VERIFICATION TESTS PASSED
```

### Final Verification Result

PASS - Both normal and simulated drift scenarios
behaved as expected.


### Feature Lineage Enhancement

The initial implementation identified model features
using only the columns selected by the fitted
ColumnTransformer.

This approach was enhanced by introducing a feature
lineage mapping that connects engineered features
to their original input dependencies.

| Engineered Feature | Original Input Dependencies |
|---|---|
| restaurant_freq | restaurant_id |
| hour_sin | order_ts |
| hour_cos | order_ts |
| distance_peak_hour | distance_km, order_ts |
| distance_rain | distance_km, weather |
| distance_band | distance_km |

### Actual Feature Lineage Verification

| Feature | ETA Model | Cancellation Model |
|---|---|---|
| restaurant_id | Identified | Identified |
| order_ts | Identified | Identified |

Both models contained 11 directly selected
preprocessing features and two additional original
input dependencies.

The enhancement did not change the KS statistics,
PSI values or drift classifications because the two
additional inputs were not among the seven monitored
features.

The feature lineage mapping must be maintained and
reviewed against build_features whenever the feature
engineering pipeline changes.

Verification Result: PASS - Feature lineage mapping
successfully identifies indirect input dependencies.



(.venv) PS C:\Users\kotha\OneDrive\Documents\CapstoneProject> New-Item -ItemType File -Path mlops/fairness.py                                                                   
                                   

    Directory: C:\Users\kotha\OneDrive\Documents\CapstoneProject\mlops


Mode                 LastWriteTime         Length Name                                                                                                                         
----                 -------------         ------ ----                                                                                                                         
-a----        12/18/2026   6:49 AM              0 fairness.py                                                                                                                  


(.venv) PS C:\Users\kotha\OneDrive\Documents\CapstoneProject> python -m mlops.fairness                       
======================================================================
TASK 6(i) - RESPONSIBLE AI: FAIRNESS ANALYSIS
======================================================================

Model: LogisticRegression
Classification threshold: 0.11
Total test orders: 2392
Actual cancellations: 157
Flagged orders: 364

CITY-WISE SUPPORT AND CONFUSION COUNTS
| city      |   orders |   actual_positives |   actual_negatives |   flagged_orders |   TP |   FP |   TN |   FN |
|:----------|---------:|-------------------:|-------------------:|-----------------:|-----:|-----:|-----:|-----:|
| Bengaluru |      518 |                 33 |                485 |               85 |   17 |   68 |  417 |   16 |
| Delhi     |      450 |                 25 |                425 |               52 |   10 |   42 |  383 |   15 |
| Hyderabad |      426 |                 29 |                397 |               56 |   13 |   43 |  354 |   16 |
| Mumbai    |      525 |                 29 |                496 |               99 |   17 |   82 |  414 |   12 |
| Pune      |      473 |                 41 |                432 |               72 |   19 |   53 |  379 |   22 |

CITY-WISE FAIRNESS METRICS
| city      |   actual_cancel_rate |   selection_rate |    TPR |    FPR |   precision |
|:----------|---------------------:|-----------------:|-------:|-------:|------------:|
| Bengaluru |               0.0637 |           0.1641 | 0.5152 | 0.1402 |      0.2000 |
| Delhi     |               0.0556 |           0.1156 | 0.4000 | 0.0988 |      0.1923 |
| Hyderabad |               0.0681 |           0.1315 | 0.4483 | 0.1083 |      0.2321 |
| Mumbai    |               0.0552 |           0.1886 | 0.5862 | 0.1653 |      0.1717 |
| Pune      |               0.0867 |           0.1522 | 0.4634 | 0.1227 |      0.2639 |

OVERALL TEST METRICS
selection_rate: 0.1522
TPR: 0.4841
FPR: 0.1289
precision: 0.2088

GROUP FAIRNESS MEASURES
Demographic parity difference: 0.0730
Equal opportunity difference: 0.1862
Selection ratio: 0.6128
Selection ratio status: FLAGGED (below 0.80)

SELECTION RATE COMPARISON
Highest: Mumbai - 0.1886
Lowest: Delhi - 0.1156

POSITIVE SAMPLE SIZE ANALYSIS
Bengaluru: 33 actual cancellations; one additional true positive changes TPR by 3.03 percentage points.
Delhi: 25 actual cancellations; one additional true positive changes TPR by 4.00 percentage points.
Hyderabad: 29 actual cancellations; one additional true positive changes TPR by 3.45 percentage points.
Mumbai: 29 actual cancellations; one additional true positive changes TPR by 3.45 percentage points.
Pune: 41 actual cancellations; one additional true positive changes TPR by 2.44 percentage points.

All fairness verification checks PASSED.

TASK 6(i) FAIRNESS CALCULATIONS COMPLETED


## Task 6(ii) - Responsible AI: Privacy Classification

### Objective

The objective of the privacy audit was to identify
potentially identifying information across all
generated datasets and establish a privacy-aware
prediction logging policy.

### Privacy Classification Definitions

| Classification | Definition |
|---|---|
| Direct Identifier | Information that directly identifies or links to a specific person, entity or record. |
| Quasi-Identifier | Information that may enable identification when combined with other attributes or external datasets. |
| Non-Identifying | Information that does not ordinarily identify an individual within the evaluated context. |

Internal identifiers are treated conservatively
as direct record identifiers because they enable
linkage across operational datasets.

This does not imply that every internal identifier
directly reveals a person's real-world identity.

### Dataset Coverage

| File | Format | Fields |
|---|---|---:|
| orders.csv | CSV | 16 |
| customers.csv | CSV | 6 |
| restaurants.csv | CSV | 5 |
| interactions.csv | CSV | 3 |
| tickets.csv | CSV | 3 |
| anomaly_truth.csv | CSV | 1 |
| golden_set.json | JSON | 2 |
| help_center.json | JSON | 2 |
| Total | | 38 |

All eight files were located under data/raw/.

### 1. orders.csv

| Column | Classification | Reason |
|---|---|---|
| order_id | Direct Identifier | Uniquely identifies an order and enables linkage to transaction records. |
| customer_id | Direct Identifier | Links orders to a specific customer record. |
| restaurant_id | Direct Identifier | Identifies a specific restaurant record. |
| order_ts | Quasi-Identifier | Exact transaction timestamps may enable record linkage. |
| city | Quasi-Identifier | Geographic information may contribute to identification. |
| items | Quasi-Identifier | Order quantity may contribute to transaction matching. |
| order_value_inr | Quasi-Identifier | Transaction amount may enable linkage with payment records. |
| distance_km | Quasi-Identifier | Delivery distance may contribute to location or transaction inference. |
| prep_time_min | Non-Identifying | Operational preparation duration. |
| rider_load | Non-Identifying | Operational workload measurement. |
| weather | Non-Identifying | Environmental condition. |
| payment_mode | Quasi-Identifier | Payment preference may contribute to customer profiling. |
| promo_used | Quasi-Identifier | Promotional behaviour may contribute to transaction matching. |
| delivery_time_min | Non-Identifying | Operational delivery performance measurement. |
| cancelled | Non-Identifying | Binary transaction outcome. |
| refund_issued | Non-Identifying | Binary refund outcome. |

### 2. customers.csv

| Column | Classification | Reason |
|---|---|---|
| customer_id | Direct Identifier | Uniquely identifies a customer record. |
| city | Quasi-Identifier | Geographic attribute associated with the customer. |
| monthly_orders | Quasi-Identifier | Customer ordering frequency may contribute to behavioural identification. |
| avg_order_value_inr | Quasi-Identifier | Customer spending behaviour may contribute to identification. |
| promo_share | Quasi-Identifier | Promotional usage behaviour may contribute to customer profiling. |
| late_night_share | Quasi-Identifier | Ordering-time preferences may contribute to behavioural identification. |

### 3. restaurants.csv

| Column | Classification | Reason |
|---|---|---|
| restaurant_id | Direct Identifier | Uniquely identifies a restaurant record. |
| cuisine | Non-Identifying | Restaurant cuisine category. |
| rating | Non-Identifying | Restaurant quality rating. |
| avg_prep_min | Non-Identifying | Average operational preparation duration. |
| price_tier | Non-Identifying | Restaurant pricing category. |

### 4. interactions.csv

| Column | Classification | Reason |
|---|---|---|
| user_id | Direct Identifier | Identifies a specific user record. |
| restaurant_id | Direct Identifier | Identifies a specific restaurant record. |
| rating | Quasi-Identifier | User preference may contribute to behavioural identification when combined with interaction history. |

### 5. tickets.csv

| Column | Classification | Reason |
|---|---|---|
| ticket_id | Direct Identifier | Uniquely identifies a support ticket and enables record linkage. |
| text | Direct Identifier (Potential) | Free text may contain names, contact details, addresses or transaction identifiers. |
| category | Non-Identifying | General customer support issue category. |

Free-text support messages are treated as
potentially identifying because their contents
cannot be guaranteed to exclude personal data.

### 6. anomaly_truth.csv

| Column | Classification | Reason |
|---|---|---|
| order_id | Direct Identifier | Links an anomaly label to a specific order record. |

### 7. golden_set.json

| Key | Classification | Reason |
|---|---|---|
| expected_doc_id | Non-Identifying | References a policy document rather than a customer record. |
| question | Direct Identifier (Potential) | Free-text questions may contain personal information or transaction identifiers. |

The question field is classified conservatively
according to its potential production usage.

### 8. help_center.json

| Key | Classification | Reason |
|---|---|---|
| doc_id | Non-Identifying | Identifies a help centre policy document rather than an individual. |
| text | Non-Identifying | Intended to contain general help centre policy information. |

The non-identifying classification assumes that
the help centre contains general policy content
and no embedded customer-specific information.

### Privacy Classification Summary

| Dataset | Direct Identifiers | Quasi-Identifiers | Non-Identifying | Total |
|---|---:|---:|---:|---:|
| orders.csv | 3 | 7 | 6 | 16 |
| customers.csv | 1 | 5 | 0 | 6 |
| restaurants.csv | 1 | 0 | 4 | 5 |
| interactions.csv | 2 | 1 | 0 | 3 |
| tickets.csv | 2 | 0 | 1 | 3 |
| anomaly_truth.csv | 1 | 0 | 0 | 1 |
| golden_set.json | 1 | 0 | 1 | 2 |
| help_center.json | 0 | 0 | 2 | 2 |
| Total | 11 | 13 | 14 | 38 |

Potential direct identifiers are included in
the direct identifier category for conservative
privacy handling.

### Pseudonymisation

Pseudonymisation replaces identifying information
with alternative identifiers while retaining the
possibility of reidentification through additional
information or controlled record linkage.

### Anonymisation

Anonymisation removes or transforms identifying
information so that individuals cannot reasonably
be reidentified using available information.

### Pseudonymisation versus Anonymisation

| Aspect | Pseudonymisation | Anonymisation |
|---|---|---|
| Reidentification | Remains possible | Not reasonably possible |
| Record linkage | May be retained | Identifying linkage must be prevented |
| Personal data risk | Remains | Reduced through effective anonymisation |
| Example | Replacing customer IDs with controlled tokens | Publishing sufficiently aggregated statistics |

### Prediction Logging Privacy Decision

Decision: Do not store customer, user, restaurant,
order or ticket identifiers in prediction logs.

Identifiers are excluded entirely rather than
pseudonymised because the current monitoring
requirements do not require individual record
linkage.

This decision follows the principle of data
minimisation.

### Prediction Logging Policy

| Field | Store in Prediction Logs | Reason |
|---|---|---|
| customer_id | No | Prevent customer-level identification and linkage. |
| user_id | No | Prevent user-level identification. |
| order_id | No | Prevent transaction-level linkage. |
| restaurant_id | No | Not required for current monitoring metrics. |
| ticket_id | No | Prevent linkage to support records. |
| Complete request body | No | May contain identifying and sensitive attributes. |
| Customer support text | No | May contain personal information. |
| Raw input features | No | Reduce transaction linkage and profiling risks. |
| API keys and credentials | No | Protect application security. |
| timestamp | Yes | Required for operational monitoring and incident investigation. |
| model_version | Yes | Supports model version tracking. |
| endpoint | Yes | Identifies the prediction service. |
| prediction | Yes | Supports prediction monitoring. |
| confidence | Yes | Supports prediction confidence monitoring where available. |
| latency_ms | Yes | Supports service performance monitoring. |
| error_type | Yes | Supports operational error monitoring without recording request values. |

### Existing Privacy Controls

The structured prediction logging implementation
developed in Task 4 records operational metadata
without storing raw request bodies or identifiers.

The support assistant also implements output
guardrails that mask recognised personal
information patterns.

These controls reduce privacy exposure but do
not guarantee complete anonymisation or detection
of every possible form of personal information.

### Benefits of the Logging Decision

- Reduces unnecessary collection of personal data.
- Reduces the risk of customer record linkage.
- Reduces the impact of potential log exposure.
- Supports operational monitoring without storing
  complete customer transactions.
- Avoids maintaining unnecessary pseudonymisation
  keys or identifier mapping tables.

### Trade-offs

Excluding identifiers limits the ability to trace
an individual prediction back to a specific order.

It also limits customer-level debugging and
joining prediction logs with eventual outcomes.

If individual prediction tracing becomes necessary,
a separate access-controlled audit mechanism
should be considered following a privacy review.

### Residual Privacy Risks

Prediction timestamps and prediction values may
still be linkable to external operational records.

Therefore, identifier-free prediction logs should
not automatically be considered fully anonymous.

Recommended additional production controls include:

- Role-based access control.
- Encryption during storage and transmission.
- Defined log retention and deletion policies.
- Periodic privacy reviews.
- Personal information detection for free-text data.

These are recommended production controls and
are not claimed to have been implemented.

### Privacy Audit Limitations

The audit inspected CSV column names and JSON
key paths rather than scanning all field values.

Privacy classifications are based on the intended
meaning and production usage of each field.

Free-text fields may contain unexpected personal
information, and operational attributes may become
identifying when combined with external data.

The classifications should be reviewed whenever
the dataset schema or production usage changes.

### Verification Results

| Verification | Status |
|---|---|
| Six CSV files inspected | PASS |
| Two JSON files inspected | PASS |
| All 34 CSV columns classified | PASS |
| All four JSON keys classified | PASS |
| Total 38 fields classified | PASS |
| Pseudonymisation defined | PASS |
| Anonymisation defined | PASS |
| Prediction logging decision documented | PASS |
| Privacy limitations documented | PASS |
| Customer record values not printed | PASS |

### Actual Schema Extraction Summary

CSV files inspected: 6
JSON files inspected: 2
Total CSV columns: 34
Total JSON key paths: 4
Total fields to classify: 38

PASS: All eight required files inspected.
PASS: No customer record values printed.

PRIVACY SCHEMA EXTRACTION COMPLETED

### Final Conclusion

All 38 fields across the eight generated data
files were classified according to their
potential identification risk.

The adopted prediction logging policy excludes
identifiers and raw request bodies, retaining
only the operational metadata required for
monitoring.

The privacy audit satisfies the required
schema classification and logging policy
documentation requirements.

### Reproduction Command

python -m mlops.privacy_audit



## Task 6(iii) - Responsible AI Documentation

### Objective

Document the intended use, training data,
model performance, segment-level results,
limitations and ethical considerations
of the final deployed models.

Record important architecture decisions
and maintain a Responsible AI risk register.

### Model Card Evaluation

Evaluation command:

python -m mlops.model_card_metrics

### Overall Model Results

| Metric | ETA Model | Cancellation Model |
|---|---:|---:|
| Training orders | 9568 | 9568 |
| Test orders | 2392 | 2392 |
| RMSE | 4.994779 | N/A |
| MAE | 3.600536 | N/A |
| R-squared | 0.885316 | N/A |
| RMSE improvement | 66.1362% | N/A |
| PR-AUC | N/A | 0.237406 |
| ROC-AUC | N/A | 0.763955 |
| Precision | N/A | 0.208791 |
| Recall | N/A | 0.484076 |
| F1-score | N/A | 0.291747 |
| Threshold | N/A | 0.11 |
| Cost per 1000 orders | N/A | INR 5869.57 |

### Important Findings

The ETA model exceeds the required 30%
RMSE improvement criterion.

The cancellation model exceeds the
required PR-AUC performance criterion.

The missing-distance ETA segment has
an RMSE of 13.7559 minutes, substantially
higher than the overall model RMSE.

The cancellation model demonstrates
geographical performance disparities
and a fairness selection ratio below
the 0.80 screening threshold.

These limitations are explicitly
documented in the model cards and
risk register.

### Documentation Artefacts

| File | Contents |
|---|---|
| docs/model_card_eta.md | ETA intended use, training data, overall and segment metrics, limitations and ethics |
| docs/model_card_cancel_risk.md | Cancellation model performance, cost analysis, fairness, limitations and ethics |
| docs/decisions.md | Six architecture decision records and twelve identified risks |

### Verification Results

| Verification | Status |
|---|---|
| ETA overall metrics generated | PASS |
| ETA city-level metrics generated | PASS |
| ETA weather-level metrics generated | PASS |
| ETA distance-band metrics generated | PASS |
| Cancellation overall metrics generated | PASS |
| Cancellation city-level metrics generated | PASS |
| ETA model card documented | PASS |
| Cancellation model card documented | PASS |
| Minimum three decision records documented | PASS |
| Risk register documented | PASS |
| Model limitations documented | PASS |
| Ethical considerations documented | PASS |

### Actual Execution Result

All model card evaluation checks PASSED.

MODEL CARD METRICS EXTRACTION COMPLETED

### Conclusion

The final model cards and architecture
decision records document model performance,
intended usage, limitations, ethical
considerations and unresolved production risks.

The documentation distinguishes successful
capstone evaluation from production readiness.


## Task 6(iv) - Responsible AI: Human Oversight

### 1. Objective

The objective is to establish a human oversight
policy that translates cancellation-risk
predictions into proportionate customer
support interventions.

The model is intended to assist operational
decision-making rather than automatically
cancel orders or penalise customers.

Three cancellation-risk bands are defined
using thresholds derived from the Part B
Stage 2 out-of-fold business-cost sweep.

### 2. Threshold Selection

The lower intervention threshold is 0.11.

This threshold was selected during Part B
by minimising the out-of-fold classification
cost per 1000 orders.

The upper intervention threshold is 0.15.

This threshold was selected from the same
OOF cost sweep to prioritise higher-risk
orders for human support calls.

### OOF Threshold Selection Evidence

| Threshold | Precision | Recall | False Positives | Flagged Orders | Cost per 1000 (INR) |
|---|---:|---:|---:|---:|---:|
| 0.11 | 0.1919 | 0.4137 | 1091 | 1350 | 6313.2316 |
| 0.15 | 0.2293 | 0.2827 | 595 | 772 | 6564.0677 |

The threshold of 0.11 achieves the minimum
OOF classification cost.

Increasing the threshold to 0.15 improves
precision from 19.19% to 22.93% and reduces
false positives by approximately 45.46%.

The number of flagged orders decreases
by approximately 42.81%.

However, recall decreases from 41.37%
to 28.27%, and the binary classification
cost increases by approximately 3.97%.

The upper threshold therefore provides
a proposed operational boundary for
prioritising limited human support resources.

It is not claimed to be an independently
optimised intervention threshold.

Both thresholds were selected using
training OOF evidence rather than
held-out test outcomes.

### 3. Human Oversight Policy

The saved cancellation-risk pipeline was
evaluated on the original held-out test
dataset containing 2392 orders.

Let p represent the predicted probability
of order cancellation.

| Risk Band | Probability Range | Action | Test Orders | Expected Orders per 1000 | Cost per Action (INR) | Action Cost per 1000 (INR) |
|---|---|---|---:|---:|---:|---:|
| Low | 0 <= p < 0.11 | No action | 2028 | 847.83 | 0.00 | 0.00 |
| Medium | 0.11 <= p < 0.15 | Proactive confirmation message | 158 | 66.05 | 2.00 | 132.11 |
| High | 0.15 <= p <= 1.00 | Human support call | 206 | 86.12 | 15.00 | 1291.81 |
| Total | | | 2392 | 1000.00 | | 1423.91 |

Expected intervention volumes are calculated as:

Orders per 1000 =
(Number of orders in risk band / Total test orders) * 1000

These estimates assume that future orders
have a similar risk distribution to the
evaluated test dataset.

Minor differences in displayed cost totals
are due to rounding individual values.

### 4. Observed Outcomes by Risk Band

| Risk Band | Orders | Actual Cancellations | Actual Non-Cancellations | Observed Cancellation Rate |
|---|---:|---:|---:|---:|
| Low | 2028 | 81 | 1947 | 3.99% |
| Medium | 158 | 23 | 135 | 14.56% |
| High | 206 | 53 | 153 | 25.73% |
| Total | 2392 | 157 | 2235 | 6.56% |

The observed cancellation rate increases
across the three risk bands.

The high-risk group has an observed
cancellation rate approximately 6.44 times
that of the low-risk group.

This supports the use of risk-based
prioritisation for customer assistance.

The medium-risk and high-risk groups
together contain 76 of the 157 actual
cancellations.

However, 81 actual cancellations remain
within the low-risk group.

Furthermore, 153 of the 206 high-risk
orders did not actually cancel.

These findings demonstrate that the model
provides useful risk differentiation but
does not identify cancellations perfectly.

The observed cancellation rates do not
establish probability calibration or
the effectiveness of customer interventions.

### 5. Intervention Cost Assumptions

The following illustrative operational
cost assumptions are used:

| Action | Assumed Cost per Order (INR) |
|---|---:|
| No action | 0.00 |
| Proactive confirmation message | 2.00 |
| Human support call | 15.00 |

Actual customer communication costs were
not supplied.

These values are therefore illustrative
planning assumptions rather than measured
production costs.

### 6. Estimated Intervention Costs

| Risk Band | Orders | Cost per Action (INR) | Total Action Cost (INR) | Cost per 1000 Orders (INR) |
|---|---:|---:|---:|---:|
| Low | 2028 | 0.00 | 0.00 | 0.00 |
| Medium | 158 | 2.00 | 316.00 | 132.11 |
| High | 206 | 15.00 | 3090.00 | 1291.81 |
| Total | 2392 | | 3406.00 | 1423.91 |

Total estimated intervention expenditure:

INR 3406.00.

Estimated intervention expenditure per
1000 orders:

INR 1423.91.

Human support calls account for approximately
90.72% of the estimated intervention
expenditure.

Restricting human calls to the higher-risk
band helps control operational workload
and customer contact costs.

### 7. Operational Cost Comparison

For comparison, calling every order flagged
at the lower threshold would require:

364 human support calls.

Estimated expenditure:

364 * INR 15 = INR 5460.

The proposed three-band policy requires:

158 confirmation messages and
206 human support calls.

Estimated expenditure:

(158 * INR 2) + (206 * INR 15)
= INR 3406.

Estimated intervention expenditure reduction:

INR 5460 - INR 3406 = INR 2054.

Percentage reduction:

(2054 / 5460) * 100 = 37.62%.

This comparison demonstrates a potential
reduction in contact expenditure relative
to calling every flagged order.

It does not establish that the two policies
have equivalent cancellation-prevention
effectiveness.

### 8. Original Classification Cost

The original binary classification
threshold remains unchanged at 0.11.

| Metric | Value |
|---|---:|
| False negatives | 81 |
| False positives | 288 |
| False-negative unit cost (INR) | 120 |
| False-positive unit cost (INR) | 15 |
| Total classification cost (INR) | 14040.00 |
| Classification cost per 1000 orders (INR) | 5869.57 |

Classification cost is calculated as:

(False negatives * 120) +
(False positives * 15)

Classification costs and intervention
expenditure are reported separately.

They are not combined into a realised
business cost because the relationship
between the original error costs and
intervention costs has not been established.

Combining them without additional evidence
could result in double counting.

The effectiveness of confirmation messages
and support calls in preventing cancellations
has not been measured.

### 9. Human Oversight Safeguards

The following safeguards apply to the
proposed intervention policy:

- No order should be automatically cancelled
  solely because of a model prediction.

- Risk scores should not be used to deny
  service, reject refunds or penalise
  customers.

- Medium-risk orders should receive a
  non-intrusive confirmation message.

- High-risk orders should be prioritised
  for supportive human assistance.

- Customers should be permitted to decline
  assistance.

- Human support agents should retain
  discretion over subsequent actions.

- Support agents should not treat a risk
  score as proof that an order will cancel.

- Contact frequency should be controlled
  to avoid unnecessary customer inconvenience.

- Personal identifiers and raw request
  bodies should not be included in
  prediction monitoring logs.

### 10. Fairness Considerations

The earlier fairness evaluation identified
geographical differences in cancellation
flagging rates.

The selection ratio of 0.6128 is below
the screening threshold of 0.80.

Consequently, the proposed intervention
policy may expose customers in some cities
to more frequent support contact.

Intervention volumes, customer complaints
and outcomes should be monitored by city.

The distribution of high-risk support
calls across cities requires additional
evaluation before production deployment.

The policy should be reviewed if
disproportionate customer contact or
unequal service quality is observed.

### 11. Policy Monitoring

The following operational metrics are
recommended for future production monitoring:

- Number of confirmation messages sent.
- Number of human support calls.
- Intervention cost per 1000 orders.
- Intervention volumes by city.
- Customer contact acceptance rate.
- Customer complaints.
- Cancellation rates following interventions.
- Support agent workload.
- Cancellation-prevention effectiveness.

These additional intervention-monitoring
metrics are proposed future controls.

They are not claimed to be implemented
in the current monitoring system.

A controlled evaluation should be conducted
to establish whether the proposed
interventions reduce cancellations.

### 12. Implementation

Implementation file:

mlops/human_oversight.py

Execution command:

python -m mlops.human_oversight

The implementation loads the saved
cancellation-risk pipeline and threshold
configuration.

It generates cancellation probabilities
for the held-out test dataset, assigns
each order to one of the three risk bands
and calculates expected intervention
volumes and estimated costs.

No model retraining or modification of
the original classification threshold
was performed.

### 13. Verification Results

| Verification | Status |
|---|---|
| Three risk bands defined | PASS |
| Thresholds derived from Part B OOF sweep | PASS |
| Threshold boundary behaviour verified | PASS |
| All test orders assigned exactly one band | PASS |
| All observed cancellations accounted for | PASS |
| Expected volumes sum to 1000 orders | PASS |
| Intervention bands match existing model flags | PASS |
| Original classification cost reproduced | PASS |
| Estimated intervention costs calculated | PASS |

### Actual Execution Result

PASS: Three risk bands defined.
PASS: Threshold boundaries verified.
PASS: All test orders assigned exactly one band.
PASS: All observed cancellations accounted for.
PASS: Expected volumes sum to 1000 orders.
PASS: Intervention bands match existing model flags.
PASS: Original classification cost reproduced.

All human oversight verification checks PASSED.

HUMAN OVERSIGHT POLICY EVALUATION COMPLETED

### 14. Conclusion

The proposed three-band human oversight
policy uses thresholds of 0.11 and 0.15
derived from the Part B OOF cost sweep.

For every 1000 orders, approximately:

- 848 orders require no action.
- 66 orders require a confirmation message.
- 86 orders require a human support call.

The estimated intervention expenditure
is INR 1423.91 per 1000 orders.

The policy provides a structured approach
to balancing customer assistance,
operational workload and intervention
expenditure.

The implementation is an offline policy
evaluation and does not send messages
or initiate support calls.

Production deployment requires further
validation of intervention effectiveness,
actual communication costs, geographical
fairness and customer experience.



## Task 7 - Version Control and Reproducibility

### 1. Git History Verification

The Git commit history on the main branch
was evaluated for the required period
from 1 December to 20 December 2026.

| Requirement | Expected | Actual | Status |
|---|---|---|---|
| Minimum commits | 12 | 16 | PASS |
| Distinct calendar days | 8 | 10 | PASS |
| Commit date range | 1-20 December 2026 | 4-18 December 2026 | PASS |
| Branch history | main | main | PASS |
| Minimum five words per commit message | All commits | 10 of 16 using whitespace count | PARTIAL |

### 2. Commit Distribution

| Date | Number of Commits |
|---|---:|
| 2026-12-04 | 1 |
| 2026-12-07 | 2 |
| 2026-12-09 | 1 |
| 2026-12-12 | 2 |
| 2026-12-13 | 2 |
| 2026-12-14 | 2 |
| 2026-12-15 | 3 |
| 2026-12-16 | 1 |
| 2026-12-17 | 1 |
| 2026-12-18 | 1 |
| Total | 16 |

### 3. Verification Commands

git rev-list --count main

git log main --format="%cd" --date=short

git --no-pager log main --pretty=format:"%h | %cd | %s" --date=short

### 4. Interpretation

The repository exceeds the minimum
requirements of 12 commits across
8 distinct calendar days.

The commit history demonstrates
incremental development across the
different stages of the capstone project.

Some earlier commit messages do not
satisfy the minimum five-word requirement.

The existing Git history has been preserved
without rewriting historical commits
or modifying commit dates.

Subsequent commits will use descriptive
messages containing at least five words.

The recorded commit count represents
the verification snapshot on 18 December
2026, before the final documentation commit.
