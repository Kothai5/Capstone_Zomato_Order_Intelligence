# Capstone Project

## Data Dictionary

### orders.csv (raw, deliberately dirty)

| Column | Meaning | Data quality notes |
|---|---|---|
| order_id | Order identifier | |
| customer_id | Joins to `customers.csv` | |
| restaurant_id | Joins to `restaurants.csv` | |
| order_ts | Order time | Stored as text in two formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` |
| city | City of the order | Inconsistent case, stray spaces, and the spelling "Bangalore" |
| items | Number of items | |
| order_value_inr | Basket value in Indian Rupees | Some rows stored as text, such as `INR 1,240` |
| distance_km | Restaurant-to-customer distance | |
| prep_time_min | Kitchen preparation time | |
| rider_load | Orders already assigned to the rider | |
| weather | Weather at order time (`clear`, `rain`, `heavy_rain`) | May contain the text `NA` |
| payment_mode | Payment method used | |
| promo_used | Whether a promo was used (0/1) | |
| delivery_time_min | Target of Part B, Stage 1 (ETA) | |
| cancelled | Target of Part B, Stage 2 (cancellation risk), 0/1 | |
| refund_issued | Whether a refund was issued (0/1) | Recorded after the order outcome |

## Other Files

- **restaurants.csv**: `restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier` (1 to 3).
- **customers.csv**: `customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share` (three hidden behavioural segments; used in Part C).
- **interactions.csv**: `user_id`, `restaurant_id`, `rating` (1 to 5). A separate rating panel: `user_id` is not the `customer_id` of `customers.csv`.
- **tickets.csv**: `ticket_id`, `text`, `category` (`delivery_delay`, `refund`, `wrong_item`, `payment_failure`, `food_quality`, `account`).
- **help_center.json, golden_set.json**: 18 policy documents (`doc_id`, `text`) and 16 questions with the `expected_doc_id` that answers each.
- **anomaly_truth.csv**: `order_id` of the 120 orders into which an abnormal basket (25 to 39 items, INR 14,000 to 40,000) was injected. Use it only to score anomaly detectors in Part C.

## Part C — Customer Intelligence

### Objective

Develop customer intelligence capabilities using unsupervised learning, anomaly detection and collaborative filtering to support customer segmentation, unusual order identification and personalised restaurant recommendations.

### Implementation

| Component | Method |
|---|---|
| Customer segmentation | K-Means clustering |
| Cluster evaluation | WCSS and Dunn Index |
| Dimensionality reduction | Principal Component Analysis (PCA) |
| Anomaly detection | Z-score, IQR and Isolation Forest |
| Restaurant recommendation | Collaborative filtering |

### Reproduction Steps

Run the following commands from the project root with the virtual environment activated.

```powershell
$env:PYTHONPATH = "."
```

#### Customer Segmentation

```powershell
python -m src.customer_segmentation
```

Result: Identifies three customer segments using K-Means clustering and evaluates cluster quality.

#### Anomaly Detection

```powershell
python -m src.anomaly_detection
```

Result: Compares Z-score, IQR and Isolation Forest against the provided anomaly ground truth.

#### Restaurant Recommendation

```powershell
python -m src.restaurant_recommender
```

Result: Evaluates collaborative filtering against a baseline and generates personalised top-five restaurant recommendations.

### Key Results

#### Customer Segmentation

| Metric | Result |
|---|---:|
| Selected number of clusters | 3 |
| WCSS | 900.642647 |
| Dunn Index | 0.334182 |
| Selected PCA components | 3 |
| Cumulative explained variance | 97.24% |

#### Anomaly Detection

| Method | F1 Score |
|---|---:|
| Z-score | 1.0000 |
| IQR | 0.8696 |
| Isolation Forest | 0.9750 |

Z-score achieved the highest F1 score on the provided anomaly ground truth.

#### Restaurant Recommendation

| Metric | Result |
|---|---:|
| Number of users | 2,996 |
| Number of restaurants | 80 |
| Number of ratings | 19,694 |
| Rating matrix sparsity | 91.78% |
| Baseline RMSE | 1.175105 |
| Collaborative filtering RMSE | 1.005450 |
| RMSE improvement | 14.44% |

Collaborative filtering outperformed the baseline. The final recommender was fitted using all available interactions after evaluation.

#### Top-Five Restaurant Recommendations

| User ID | Recommended Restaurant IDs |
|---|---|
| 1 | 71, 58, 56, 46, 6 |
| 2 | 42, 68, 10, 8, 59 |
| 3 | 1, 11, 12, 13, 14 |

All three recommendation lists matched the assignment's reference restaurant IDs.

### Implementation Files

- `src/customer_segmentation.py`
- `src/anomaly_detection.py`
- `src/restaurant_recommender.py`

### Detailed Report

[Part C — Customer Intelligence Report](reports/partC_customer_intelligence.md)

### Completion Status

Completed.

## Part D — Support Assistant

### Objective

Develop a customer support assistant capable of classifying customer complaints, retrieving relevant support policies, generating grounded answers, detecting unsafe inputs and evaluating answer quality.

### Implementation Status

| Task | Component | Status |
|---|---|---|
| Task 1 | Prompt-engineered ticket triage | Completed |
| Task 2 | Sentence embeddings and vector store | Pending |
| Task 3 | Dense, BM25, hybrid retrieval and reranking | Pending |
| Task 4 | Grounded answer generation and refusal threshold | Pending |
| Task 5 | Input and output guardrails | Pending |
| Task 6 | Answer quality evaluation | Pending |

### Task 1 — Prompt-Engineered Ticket Triage

Two prompt templates were implemented to classify customer support complaints into six predefined categories.

- Account
- Delivery delay
- Food quality
- Payment failure
- Refund
- Wrong item

The zero-shot prompt contains classification instructions, constraints and a structured JSON output format.

The few-shot prompt additionally contains six worked examples, one per category.

Both prompts were evaluated on the same 100 tickets selected using random seed 42. Text-level disjointness between the few-shot examples and evaluation tickets was verified to prevent evaluation leakage.

### Reproduction Steps

Run the following commands from the project root with the virtual environment activated.

```powershell
$env:PYTHONPATH = "."
python -m app.ticket_triage
```

Result: Generates both prompt templates, verifies text-disjointness, validates JSON responses, evaluates both prompt configurations and generates the Task 1 Markdown report.

### Ticket Classification Results

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Evaluation tickets | 100 | 100 |
| Correct predictions | 86 | 86 |
| Incorrect predictions | 14 | 14 |
| Accuracy | 86.00% | 86.00% |
| Invalid outputs | 0 | 0 |
| Invalid-output rate | 0.00% | 0.00% |

Both prompt configurations produced identical predictions because the deterministic fallback uses fixed keyword rules rather than in-context learning.

All 14 misclassified complaints were predicted as account. This highlights a limitation of the keyword-based classifier and its default category selection.

### Free Resources and Language Model Fallback

The project uses free, locally executable resources. No paid language model API is required.

The development machine has the following configuration:

| Component | Configuration |
|---|---|
| Operating system | Windows |
| Python | 3.14.2 |
| PyTorch | 2.15.0+cpu |
| Transformers | 5.27.1 |
| Total physical RAM | 7.83 GB |
| Available physical RAM at assessment | 0.53 GB |
| CUDA availability | False |

The available physical memory was below the 4 GB example guideline specified in the assignment's dependency table.

Therefore, the permitted deterministic language model fallback was selected.

| Component | Selected implementation |
|---|---|
| Ticket classification | Deterministic keyword-based classifier |
| Grounded answer generation | Retrieved policy text fallback — planned |
| Answer quality evaluation | Overlap-based scorer — planned |

The fallback preserves the required callable interfaces, structured output validation, evaluation protocols and reporting requirements.

Other dependencies, including sentence embeddings, ChromaDB and cross-encoder reranking, are assessed independently before applying any additional fallback.

### Environment Compatibility

The development environment uses Python 3.14.2, which differs from the assignment's specified Python 3.11 or 3.12 environment.

Compatibility with the specified Python environment remains to be verified. Exact dependency versions will be recorded in `requirements.txt`.

### Implementation Files

- `app/ticket_triage.py`
- `prompts/triage_zero_shot.txt`
- `prompts/triage_few_shot.txt`

### Detailed Report

[Part D — Support Assistant Report](reports/partD_support_assistant.md)

### Completion Status

Task 2 — Retrieval Index

Embedding model: sentence-transformers/all-MiniLM-L6-v2

Execution environment: Local CPU

Embedding dimension: 384

Policy documents: 18

Chunk size: 300 characters

Chunk overlap: 0

Maximum original policy length: 130 characters

Maximum indexed policy length: 142 characters

Vector database: Persistent ChromaDB

Collection: zomato_policies

Distance metric: Cosine

Maximum embedding norm deviation: 1.1920929e-07

Metadata-filtered retrieval: Passed

The sentence embedding model executed successfully on the local CPU. No TF-IDF fallback was required.

The generated chroma_store/ directory is excluded from Git and can be recreated using:

python -m scripts.partD_build_index

Expected result: A persistent collection containing 18 normalised 384-dimensional policy embeddings and a successful metadata-filtered refund query.
