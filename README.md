# Capstone Project

##Project Overview:
This is a capstone project for the AI / ML course. The project is to build a end to end AI ML model for Zomato. In the Zomato order delivery intelligence project we have to implement solutions inorder to predict the delivery time required to deliver the order before hand, which will help them to avoid any inconviniences. Similary they can also predict the risk of an order getting cancelled. This will help them to be prepared to handle those situations. Finally a support assistant to help the customers navigate the website and order the food. In this project we are going to analyse all these three topics in detail , build various models, compare and decide which one will be better and low cost and implement the same along with a support assistant bot.

The project is organised into five parts:

| Part | Description |

| Part A | Data Cleaning, Preparation and Exploratory Data Analysis |
| Part B | Delivery-Time Prediction, Cancellation-Risk Classification and Neural Network Challenger |
| Part C | Customer Segmentation, Anomaly Detection and Restaurant Recommendation |
| Part D | Ticket Triage, Retrieval-Augmented Support Assistant and Guardrails |
| Part E | API Deployment, MLOps, Monitoring and Responsible AI |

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


## 2. Installation Instructions

### 2.1 Clone the repository

Clone the GitHub repository and navigate to the project root directory.

### 2.2 Create a virtual environment

```powershell
python -m venv .venv
```

### 2.3 Activate the virtual environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### 2.4 Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 2.5 Configure the Python path

Execute all commands from the project root directory.

```powershell
$env:PYTHONPATH = "."
```

### 2.6 Environment and resource requirements

- Python 3.14.2 — development environment.
- CPU-based model execution.
- Internet connection for the initial Hugging Face model downloads.
- No paid LLM API or API key required.
- Deterministic generation fallback used due to available memory constraints.
- Actual MiniLM embedding and cross-encoder models used for retrieval.
- ChromaDB used for local persistent vector storage.

The development Python version differs from the assignment-recommended Python 3.11 or 3.12.

## 3. Execution Sequence

Execute the following parts in the specified order to reproduce the project results.

### Part A — Data Preparation and EDA

Execute the data generation, cleaning, splitting, imputation and exploratory data analysis scripts in sequence.

Expected outputs:

- Cleaned and imputed training and test datasets.
- Data quality audit report.
- Exploratory data analysis report.

### Part B — Predictive Modelling

Execute the modelling stages in the following order:

1. Delivery-time regression.
2. Cancellation-risk classification.
3. Neural network challenger.

The cancellation-risk pipeline must be generated before executing the neural network challenger because the challenger reuses the fitted preprocessing pipeline.

Expected outputs: Trained model artefacts, classification thresholds and model evaluation reports.

### Part C — Customer Intelligence

#### Tasks 1 and 2 — Customer Segmentation

```powershell
python -m src.customer_segmentation
```

Expected output: Customer segments, cluster profiles, PCA results and Tasks 1–2 Markdown report.

#### Tasks 3 and 4 — Anomaly Detection

```powershell
python -m src.anomaly_detection
```

Expected output: Anomaly detection results and Tasks 3–4 Markdown report.

#### Intermediate Report Consolidation

Before executing Task 5, merge the Markdown reports generated for Tasks 1–2 and Tasks 3–4 into:

`reports/partC_customer_intelligence.md`

This step ensures that the final Part C report contains the results of the first four tasks.

#### Task 5 — Restaurant Recommendation

```powershell
python -m src.restaurant_recommender
```

Expected output: Collaborative filtering evaluation, restaurant recommendations and Task 5 results appended to the consolidated Part C report.

### Part D — Support Assistant

Execute the scripts in the following order.

| Sequence | Command | Expected output |
|---|---|---|
| 1 | `python -m app.PartD_ticket_triage` | Ticket classification evaluation and Task 1 report |
| 2 | `python -m scripts.partD_build_index` | Persistent ChromaDB retrieval index and Task 2 report |
| 3 | `python -m app.PartD_retrieval_strategies` | Retrieval comparison and Task 3 report |
| 4 | `python -m app.PartD_rag_assistant` | Grounded answers, optimised refusal threshold and Task 4 report |
|5	| `python -m guardrails.output_guard` |	Injection, harmful-content and output evaluations
|6	| `python -m app.PartD_judge`	|Mean accuracy: 4.25/5; human–judge agreement: 100% within one point

The retrieval index must be created before executing the retrieval evaluation and grounded answer scripts.

The embedding and cross-encoder models are downloaded during their initial execution and reused from the local cache.

The consolidated report is available at:

`reports/partD_support_assistant.md`



## 4. Key Results and Selected Models

| Part | Component | Selected Model / Key Result |
|---|---|---|
| A | Data preparation | 11,960 cleaned orders |
| A | Dataset split | 9,568 training and 2,392 test orders |
| B | Delivery-time prediction | Final ETA regression pipeline |
| B | Cancellation-risk prediction | Logistic Regression |
| B | Cancellation threshold | 0.11 |
| B | Neural challenger | PyTorch MLP — experimental challenger |
| C | Customer segmentation | K-Means, K = 3 |
| C | Anomaly detection | Z-score, F1 = 1.00 |
| C | Restaurant recommendation | Collaborative Filtering, RMSE improvement = 14.44% |
| D | Ticket triage | Deterministic stub, accuracy = 86% |
| D | Embedding model | all-MiniLM-L6-v2 |
| D | Selected retriever | Cross-Encoder, Hit Rate@3 = 87.50% |
| D | Retrieval MRR | 0.863095 |
| D | Similarity threshold | 0.30 |
| D | Answer/refusal decision accuracy | 87.50% |
| E | Deployment and monitoring | In progress |

Detailed methodologies, experimental comparisons, evaluation metrics, failure analyses and limitations are documented in the respective Markdown reports under the `reports/` directory.






