# Capstone Project

## 1. Project Overview

This is a capstone project for the AI / ML course. The project is to build a end to end AI ML model for Zomato. In the Zomato order delivery intelligence project we have to implement solutions inorder to predict the delivery time required to deliver the order before hand, which will help them to avoid any inconviniences. Similary they can also predict the risk of an order getting cancelled. This will help them to be prepared to handle those situations. Finally a support assistant to help the customers navigate the website and order the food. In this project we are going to analyse all these three topics in detail , build various models, compare and decide which one will be better and low cost and implement the same along with a support assistant bot.

### Project Components

| Part | Description |
| --- | --- |
| Part A | Data cleaning, validation, preprocessing, exploratory data analysis and hypothesis testing |
| Part B – Stage 1 | Delivery-time prediction using regression models |
| Part B – Stage 2 | Cancellation-risk prediction using classification models |
| Part B – Stage 3 | PyTorch neural network challenger |
| Part C | Customer segmentation, anomaly detection and restaurant recommendation |
| Part D | Ticket classification, document retrieval, grounded support assistant, evaluation and security guardrails |
| Part E | FastAPI serving, application packaging, release gates, monitoring, drift detection and Responsible AI |

### Repository Structure

```text
CapstoneProject/
├── app/
│   ├── main.py
│   ├── PartD_ticket_triage.py
│   ├── PartD_retrieval.py
│   ├── PartD_rag_assistant.py
│   ├── PartD_judge.py
│   └── retrieval_strategies.py
├── data/
│   ├── raw/
│   ├── generated_data.py
│   ├── oos_questions.json
│   ├── train.csv
│   ├── test.csv
│   ├── train_imputed.csv
│   └── test_imputed.csv
├── src/
│   ├── PartA_main.py
│   ├── Cleaning.py
│   ├── AssertValidation.py
│   ├── Analysis.py
│   ├── Exploratory_Analysis_hypothesis.py
│   ├── features.py
│   ├── PartB_stage1_train_eta.py
│   ├── PartB_stage2_train_cancel.py
│   ├── cancel_mlp.py
│   ├── customer_segmentation.py
│   ├── anamoly_detection.py
│   ├── restaurant_recommender.py
│   └── Supporting modelling modules
├── scripts/
│   └── partD_build_index.py
├── guardrails/
│   ├── input_guard.py
│   └── output_guard.py
├── prompts/
├── experiments/
├── models/
├── reports/
├── mlops/
│   ├── pipeline_gates.py
│   ├── monitoring.py
│   ├── drift.py
│   ├── fairness.py
│   ├── privacy_audit.py
│   ├── model_card_metrics.py
│   └── human_oversight.py
├── tests/
│   ├── api_checks.py
│   └── monitoring_checks.py
├── docs/
│   ├── model_card_eta.md
│   ├── model_card_cancel_risk.md
│   ├── decisions.md
│   └── verification_log.md
├── Dockerfile
├── .dockerignore
├── .gitignore
├── requirements.txt
└── README.md
```

The repository structure above highlights the active implementation files. Supporting modules and retained legacy scripts are not individually listed.

## 2. Installation Instructions

### Prerequisites

- Python 3.14.2
- Git
- Visual Studio Code or another Python IDE
- Internet access for dependency installation and initial embedding model downloads
- Docker Desktop (optional)

### Create a Virtual Environment

Open PowerShell from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
```

Expected dependency verification result: `No broken requirements found.`

### Configure Python Module Path

All execution commands must be run from the repository root.

```powershell
$env:PYTHONPATH = "."
```

### Technology Stack and Free-Path Choices

| Component | Technology |
| --- | --- |
| Data processing | Pandas and NumPy |
| Statistical analysis | SciPy |
| Machine learning | Scikit-learn and XGBoost |
| Deep learning | PyTorch |
| Model explainability | SHAP |
| Embedding model | all-MiniLM-L6-v2 |
| Cross-encoder | ms-marco-MiniLM-L6-v2 |
| Vector database | ChromaDB |
| Sparse retrieval | BM25 |
| Support answer generation | Deterministic grounded stub |
| API framework | FastAPI |
| Request validation | Pydantic |
| Application server | Uvicorn |
| Model persistence | Joblib and PyTorch |
| Monitoring | Structured JSONL logs and application metrics |
| Version control | Git and GitHub |

The support assistant uses a deterministic grounded generation stub rather than requiring a paid LLM API. Also the RAM available was 0.53 GB so went with the stub. Embedding and cross-encoder models are executed locally after their initial download. The application was verified using a local Python virtual environment. A Dockerfile is provided, but Docker build and container execution were not verified because Docker was unavailable in the development environment.

## 3. Execution Sequence

The following sequence describes the intended full project reproduction workflow. 

### Part A – Data Preparation and Exploratory Analysis

| Command | Expected result |
| --- | --- |
| `python -m data.generated_data` | Generate synthetic input datasets |
| `python -m src.PartA_main` | Clean, validate, split and prepare the order datasets and associated analysis |

#### Data Dictionary

##### orders.csv (raw, deliberately dirty)

| Column            | Meaning                                               | Data quality notes                                                       |
| :---------------- | :---------------------------------------------------- | :----------------------------------------------------------------------- |
| order_id          | Order identifier                                      |                                                                          |
| customer_id       | Joins to `customers.csv`                              |                                                                          |
| restaurant_id     | Joins to `restaurants.csv`                            |                                                                          |
| order_ts          | Order time                                            | Stored as text in two formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` |
| city              | City of the order                                     | Inconsistent case, stray spaces, and the spelling "Bangalore"            |
| items             | Number of items                                       |                                                                          |
| order_value_inr   | Basket value in Indian Rupees                         | Some rows stored as text, such as `INR 1,240`                            |
| distance_km       | Restaurant-to-customer distance                       |                                                                          |
| prep_time_min     | Kitchen preparation time                              |                                                                          |
| rider_load        | Orders already assigned to the rider                  |                                                                          |
| weather           | Weather at order time (`clear`, `rain`, `heavy_rain`) | May contain the text `NA`                                                |
| payment_mode      | Payment method used                                   |                                                                          |
| promo_used        | Whether a promo was used (0/1)                        |                                                                          |
| delivery_time_min | Target of Part B, Stage 1 (ETA)                       |                                                                          |
| cancelled         | Target of Part B, Stage 2 (cancellation risk), 0/1    |                                                                          |
| refund_issued     | Whether a refund was issued (0/1)                     | Recorded after the order outcome                                         |

#### Other Files

- **restaurants.csv**: `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3).
- **customers.csv**: `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; used in Part C).
- **interactions.csv**: `user_id`, `restaurant_id`, `rating` (1 to 5). A separate rating panel: `user_id` is not the `customer_id` of `customers.csv`.
- **tickets.csv**: `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`).
- **help_center.json, golden_set.json**: 18 policy documents (`doc_id`, `text`) and 16 questions with the `expected_doc_id` that answers each.
- **anomaly_truth.csv**: `order_id` of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Used only to score anomaly detectors in Part C.

Data preparation produces:

- 11,960 cleaned orders
- 9,568 training orders
- 2,392 test orders
- Training and test datasets with imputed features
- Data quality audit and exploratory analysis reports Reports:
- `reports/partA_data_audit.md`
- `reports/partA_eda.md`
 

### Part B – Predictive Modelling

| Command | Expected result |
| --- | --- |
| `python -m src.PartB_stage1_train_eta` | Train and evaluate ETA regression models and persist the selected pipeline |
| `python -m src.PartB_stage2_train_cancel` | Train cancellation classifiers, optimise the threshold and persist the selected pipeline |
| `python -m src.cancel_mlp` | Train and evaluate the neural network challenger |

Saved artefacts:

- `models/eta_pipeline.joblib`
- `models/cancel_pipeline.joblib`
- `models/cancel_threshold.json`
- `models/cancel_mlp_threshold.json`

Reports:

- `reports/partB_eta_model.md`
- `reports/partB_cancel_risk.md`
- `reports/partB_neural_challenger.md`
 

### Part C – Customer Intelligence

| Command | Expected result |
| --- | --- |
| `python -m src.customer_segmentation` | Identify three customer segments |
| `python -m src.anamoly_detection` | Detect unusual orders and evaluate anomaly detection methods |
| `python -m src.restaurant_recommender` | Generate and evaluate restaurant recommendations |

Report: `reports/partC_customer_intelligence.md`
 

### Part D – Support Assistant

| Command | Expected result |
| --- | --- |
| `python -m app.PartD_ticket_triage` | Evaluate support ticket classification |
| `python -m scripts.partD_build_index` | Build the persistent document retrieval index |
| `python -m app.PartD_retrieval` | Evaluate document retrieval |
| `python -m app.retrieval_strategies` | Compare retrieval and reranking strategies |
| `python -m app.PartD_rag_assistant` | Evaluate grounded answers and out-of-scope refusal |
| `python -m app.PartD_judge` | Evaluate support assistant response quality |
| `python -m guardrails.input_guard` | Evaluate prompt injection and harmful-input detection |
| `python -m guardrails.output_guard` | Evaluate PII masking and output security |

Saved threshold: `models/rag_threshold.json`

Report: `reports/partD_support_assistant.md`
 ### Part E – Application Serving and MLOps

#### Start the API

```powershell
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

 The application loads the saved ETA and cancellation-risk pipelines during startup. Access the interactive API documentation: [http://localhost:8000/docs](http://localhost:8000/docs) 

#### API Endpoints

| Method | Endpoint | Description |
| --- | --- | --- |
| GET | `/` | Application welcome message |
| GET | `/health` | Application health status |
| GET | `/info` | Model metadata and feature information |
| POST | `/predict/eta` | Predict delivery time in minutes |
| POST | `/predict/cancel-risk` | Predict cancellation probability and risk flag |
| POST | `/support/ask` | Generate grounded customer support answers |
| GET | `/metrics` | Retrieve application monitoring metrics |

#### Verify Application Health

```powershell
Invoke-RestMethod -Uri http://localhost:8000/health
```

Expected response:

```json
{"status": "ok"}
```

 #### Example ETA Prediction

```powershell
$body = @'
{
  "customer_id": 101,
  "restaurant_id": 25,
  "order_ts": "2026-04-15T19:30:00",
  "city": "Mumbai",
  "items": 3,
  "order_value_inr": 750.0,
  "distance_km": 5.2,
  "prep_time_min": 20.0,
  "rider_load": 2,
  "weather": "rain",
  "payment_mode": "UPI",
  "promo_used": 1,
  "is_value_outlier": false
}
'@
Invoke-RestMethod -Uri http://localhost:8000/predict/eta -Method Post -ContentType "application/json" -Body $body
```

Example response:

```json
{
  "eta_minutes": 68.06776428222656,
  "model_version": "1.0.0"
}
```

#### Example Cancellation-Risk Prediction

```powershell
$body = @'
{
  "customer_id": 105,
  "restaurant_id": 42,
  "order_ts": "2026-04-15T20:30:00",
  "city": "Mumbai",
  "items": 5,
  "order_value_inr": 1200.0,
  "distance_km": 12.5,
  "prep_time_min": 45.0,
  "rider_load": 8,
  "weather": "heavy_rain",
  "payment_mode": "COD",
  "promo_used": 0,
  "is_value_outlier": false
}
'@
Invoke-RestMethod -Uri http://localhost:8000/predict/cancel-risk -Method Post -ContentType "application/json" -Body $body
```

Example response:

```json
{
  "cancel_probability": 0.8536418777920748,
  "flag": 1,
  "threshold": 0.11,
  "model_version": "1.0.0"
}
```

#### Example Support Assistant Request

```powershell
$supportBody = @'
{
  "question": "What is the refund policy if I cancel my order after the restaurant starts preparing it?"
}
'@
Invoke-RestMethod -Uri http://localhost:8000/support/ask -Method Post -ContentType "application/json" -Body $supportBody
```

Example response:

```json
{
  "answer": "ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.",
  "refused": false,
  "sources": [
    "ZPOL-RF-03"
  ],
  "similarity": 0.6442019939422607,
  "threshold": 0.3,
  "generation_called": true,
  "guardrails": {
    "input_guard": "passed",
    "threshold_guard": "passed",
    "output_guard": "passed",
    "emails_masked": 0,
    "phones_masked": 0,
    "cards_masked": 0,
    "links_removed": 0
  }
}
```

#### API Verification and MLOps Execution

 Run the following commands from the repository root in an activated virtual environment. 

| Command | Result from development verification |
| --- | --- |
| `python -m tests.api_checks` | API validation, offline prediction equality and refusal checks passed |
| `python -m mlops.pipeline_gates` | Data quality, model performance and output validation gates passed |
| `python -m mlops.pipeline_gates --simulate-failure` | Release blocked with named data-quality failures and exit status 1 |
| `python -m tests.monitoring_checks` | 200 successful prediction requests and monitoring checks passed |
| `python -m mlops.drift` | Significant distance and weather drift detected in shifted data |
| `python -m mlops.fairness` | City-level fairness metrics calculated and selection-ratio disparity flagged |
| `python -m mlops.privacy_audit` | Eight generated data files and 38 columns or keys inspected |
| `python -m mlops.model_card_metrics` | Overall and segment-level model metrics calculated |
| `python -m mlops.human_oversight` | Three cancellation-risk bands and intervention costs calculated |

The simulated failure command intentionally returns a non-zero exit status.

#### Optional Docker Execution

The following commands are provided for environments with Docker installed.

```powershell
docker build -t zomato-order-intelligence .
docker run --rm -p 8000:8000 zomato-order-intelligence
```

In a second terminal:

```powershell
Invoke-RestMethod -Uri http://localhost:8000/health
```

Docker execution remains unverified. Local API execution and application verification were completed successfully.

## 4. Models and Key Results

### Part A – Data Preparation

| Metric | Result |
| --- | --- |
| Cleaned orders | 11,960 |
| Training orders | 9,568 |
| Test orders | 2,392 |
| Training proportion | 80% |
| Test proportion | 20% |

### Part B – Stage 1: Delivery-Time Regression

Selected model: XGBoost Regressor 

| Metric | Result |
| --- | --- |
| Baseline test RMSE | 14.7496 minutes |
| Final test RMSE | 4.9948 minutes |
| Test MAE | 3.6005 minutes |
| Test R² | 0.8853 |
| RMSE reduction | 66.14% |
| Required improvement | 30% |
| Performance gate | Passed |

The selected model exceeds the required improvement over the training-mean baseline. 

### Part B – Stage 2: Cancellation-Risk Classification

Selected model: Logistic Regression 

| Metric | Result |
| --- | --- |
| Test cancellation prevalence | 6.56% |
| Test PR-AUC | 0.2374 |
| Test ROC-AUC | 0.7640 |
| Classification threshold | 0.11 |
| Precision | 0.2088 |
| Recall | 0.4841 |
| F1-score | 0.2917 |
| True positives | 76 |
| False positives | 288 |
| True negatives | 1,947 |
| False negatives | 81 |
| Cost per 1,000 orders | INR 5,869.57 |

The classification threshold was selected using out-of-fold predictions and asymmetric business costs. The test PR-AUC exceeds twice the positive-class prevalence. 

### Part B – Stage 3: Neural Network Challenger

A PyTorch multilayer perceptron was implemented as a challenger to the cancellation-risk classifier. 

| Component | Configuration |
| --- | --- |
| Input features | 16 |
| First hidden layer | 64 neurons |
| Second hidden layer | 32 neurons |
| Output layer | 1 logit |
| Activation | ReLU |
| Normalisation | Batch normalisation |
| Trainable parameters | 3,393 |
| Loss | BCEWithLogitsLoss |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Batch size | 256 |

Detailed neural network evaluation results are available in reports/partB_neural_challenger.md. 

### Part C – Customer Intelligence

#### Customer Segmentation

Selected algorithm: K-Means Selected number of clusters: 3 

| Customer segment | Customers | Percentage |
| --- | --- | --- |
| Premium Late-Night Customers | 338 | 18.78% |
| Occasional Budget Customers | 842 | 46.78% |
| Frequent Promotion-Driven Customers | 620 | 34.44% |
| Total | 1,800 | 100% |

#### Anomaly Detection

| Metric | Result |
| --- | --- |
| Orders evaluated | 11,960 |
| Ground-truth anomalies | 120 |
| Z-score anomalies detected | 120 |
| Z-score precision | 1.0000 |
| Z-score recall | 1.0000 |
| Z-score F1-score | 1.0000 |
| IQR anomalies detected | 156 |
| Isolation Forest anomalies detected | 120 |

These results reflect the synthetic dataset and should not be interpreted as guaranteed real-world anomaly detection performance. Restaurant recommendation evaluation results are documented in reports/partC_customer_intelligence.md. 

### Part D – Support Assistant

| Component | Configuration |
| --- | --- |
| Embedding model | all-MiniLM-L6-v2 |
| Retrieval strategies | Dense retrieval, BM25 and hybrid retrieval |
| Reranking | Cross-encoder |
| Knowledge base | 18 policy documents |
| Generation | Deterministic grounded stub |
| Refusal similarity threshold | 0.30 |
| Input security | Prompt injection detection |
| Output security | PII masking and URL validation |

The assistant successfully demonstrated grounded policy responses, prompt injection refusal and out-of-scope refusal during API verification. Detailed retrieval, ticket classification and response evaluation results are available in reports/partD_support_assistant.md. 

### Part E – Serving and Responsible AI

#### API and Release Verification

| Verification | Result |
| --- | --- |
| API health check | Passed |
| Offline and API prediction equality | Passed |
| Invalid input validation | Passed |
| Prompt injection refusal | Passed |
| Out-of-scope refusal | Passed |
| Normal release gates | Passed |
| Simulated failure release gates | Release blocked as expected |
| Local dependency verification | Passed |
| Docker execution | Not verified |

#### Application Monitoring

| Metric | Result |
| --- | --- |
| Successful prediction requests | 200 |
| Errors during monitoring load test | 0 |
| Mean server latency | 137.37 ms |
| P50 server latency | 110.59 ms |
| P95 server latency | 289.90 ms |
| P99 server latency | 451.44 ms |
| Cancellation flagged share | 16% |

The application implements prediction counters, error counters, latency distributions and a rolling cancellation-risk gauge. Monitoring metrics are process-local and the reported latency measurements were obtained through sequential local testing. 

#### Data Drift Detection

| Feature | Normal PSI | Shifted PSI |
| --- | --- | --- |
| Distance | 0.0031 | 4.8945 |
| Weather | 0.0007 | 0.2326 |

No significant drift was observed in the normal comparison. Significant drift was detected for distance and weather in the simulated shifted dataset. 

#### Fairness Evaluation

| Metric | Result |
| --- | --- |
| Demographic parity difference | 0.0730 |
| Equal opportunity difference | 0.1862 |
| Selection ratio | 0.6128 |
| Minimum selection ratio criterion | 0.80 |
| Fairness assessment | Disparity flagged |

The selection ratio indicates differences in cancellation-risk flagging across cities. This result requires investigation and does not independently establish discrimination. 

#### Privacy

The privacy audit classified 38 columns or JSON keys across eight generated data files. 

| Classification | Count |
| --- | --- |
| Direct identifiers or potentially identifying fields | 11 |
| Quasi-identifiers | 13 |
| Non-identifying fields | 14 |

Prediction logs exclude customer identifiers, raw request bodies and other unnecessary personal information. 

#### Human Oversight

| Risk band | Action | Orders per 1,000 |
| --- | --- | --- |
| Probability below 0.11 | No action | 847.83 |
| Probability from 0.11 to below 0.15 | Proactive confirmation message | 66.05 |
| Probability of 0.15 or above | Human support call | 86.12 |

The estimated intervention cost is INR 1,423.91 per 1,000 orders, based on assumed contact costs. These actions represent a proposed human oversight policy. Actual intervention effectiveness has not been evaluated. 

#### Version Control and Reproducibility

The Git verification snapshot on 18 December 2026 recorded 16 commits across 10 distinct calendar days. 

#### Supporting Documentation

- `docs/model_card_eta.md`
- `docs/model_card_cancel_risk.md`
- `docs/decisions.md`
- `docs/verification_log.md`
- `reports/partE_serving_and_responsible_ai.md`

 The project demonstrates the integration of predictive modelling, customer intelligence, grounded support automation, application serving, operational monitoring and Responsible AI practices within a single modular platform.
