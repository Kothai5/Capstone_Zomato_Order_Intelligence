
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



