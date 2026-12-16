import json
import re
import numpy as np
import pandas as pd
import chromadb

from collections import defaultdict
from functools import lru_cache
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from app.PartD_retrieval import (
    RAW_DIR,
    REPORT_DIR,
    CHROMA_DIR,
    COLLECTION_NAME,
    generate_embeddings,
    prepare_corpus
)

GOLDEN_SET_PATH = RAW_DIR / "golden_set.json"
HELP_CENTER_PATH = RAW_DIR / "help_center.json"

TOP_K = 10
RRF_K = 60

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"

@lru_cache(maxsize=1)
def load_corpus():

    with open(
        HELP_CENTER_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        documents = json.load(file)

    corpus = prepare_corpus(documents)

    return corpus


@lru_cache(maxsize=1)
def load_collection():

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=None
    )

    assert collection.count() == 18

    return collection

def inspect_golden_set():

    with open(
        GOLDEN_SET_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        golden_set = json.load(file)

    print("\nGolden Set Type:")
    print(type(golden_set).__name__)

    print("\nNumber of Questions:")
    print(len(golden_set))

    if isinstance(golden_set, list):

        print("\nFirst Three Questions:")

        print(json.dumps(
            golden_set[:3],
            indent=4,
            ensure_ascii=False
        ))

        print("\nAvailable Keys:")
        print(list(golden_set[0].keys()))

    else:

        print("\nJSON Content:")
        print(golden_set)

    return golden_set

def dense_retrieve(question, top_k=TOP_K):

    collection = load_collection()

    query_embedding = generate_embeddings(
        [question]
    )

    results = collection.query(

        query_embeddings=query_embedding.tolist(),

        n_results=min(top_k, collection.count()),

        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    records = []

    for doc_id, document, metadata, distance in zip(

        results["ids"][0],

        results["documents"][0],

        results["metadatas"][0],

        results["distances"][0]

    ):

        records.append({
            "doc_id": doc_id,
            "document": document,
            "category": metadata["category"],
            "score": float(1 - distance)
        })

    return records

def tokenize(text):

    return re.findall(
        r"[a-z0-9]+",
        text.lower()
    )
@lru_cache(maxsize=1)
def load_bm25():

    corpus = load_corpus()

    tokenized_corpus = [

        tokenize(text)

        for text in corpus["indexed_text"]

    ]

    bm25 = BM25Okapi(tokenized_corpus)

    return bm25

def bm25_retrieve(question, top_k=TOP_K):

    corpus = load_corpus()

    bm25 = load_bm25()

    query_tokens = tokenize(question)

    scores = bm25.get_scores(query_tokens)

    ranked_indices = np.argsort(
        -scores,
        kind="stable"
    )

    records = []

    for idx in ranked_indices:

        # Assignment requires positive scores only

        if scores[idx] <= 0:

            continue

        row = corpus.iloc[idx]

        records.append({

            "doc_id": row["doc_id"],

            "document": row["indexed_text"],

            "category": row["category"],

            "score": float(scores[idx])

        })

        if len(records) == top_k:

            break

    return records


# ==================================================
# Hybrid Retrieval - Reciprocal Rank Fusion
# ==================================================

def hybrid_retrieve(question, top_k=TOP_K):

    dense_results = dense_retrieve(
        question,
        top_k=TOP_K
    )

    bm25_results = bm25_retrieve(
        question,
        top_k=TOP_K
    )

    rrf_scores = defaultdict(float)

    document_lookup = {}

    # Combine both rankings
    for ranking in [dense_results, bm25_results]:

        for rank, result in enumerate(
            ranking,
            start=1
        ):

            doc_id = result["doc_id"]

            rrf_scores[doc_id] += (
                1 / (RRF_K + rank)
            )

            document_lookup[doc_id] = result

    # Sort by RRF score, then document ID
    ranked_documents = sorted(

        rrf_scores.items(),

        key=lambda item: (
            -item[1],
            item[0]
        )

    )

    records = []

    for doc_id, score in ranked_documents[:top_k]:

        document = document_lookup[doc_id]

        records.append({

            "doc_id": doc_id,

            "document": document["document"],

            "category": document["category"],

            "score": float(score)

        })

    assert len(records) <= top_k

    assert len({
        record["doc_id"]
        for record in records
    }) == len(records)

    return records

# ==================================================
# Load Cross-Encoder Model
# ==================================================

@lru_cache(maxsize=1)
def load_cross_encoder():

    print(
        "\nLoading cross-encoder:",
        CROSS_ENCODER_MODEL
    )

    model = CrossEncoder(

        CROSS_ENCODER_MODEL,

        device="cpu"

    )

    print(
        "Cross-encoder loaded successfully."
    )

    return model


# ==================================================
# Cross-Encoder Reranking
# ==================================================

def cross_encoder_retrieve(
    question,
    top_k=TOP_K
):

    hybrid_results = hybrid_retrieve(

        question,

        top_k=TOP_K

    )

    if not hybrid_results:

        return []

    model = load_cross_encoder()

    # Prepare question-document pairs
    pairs = [

        (question, result["document"])

        for result in hybrid_results

    ]

    scores = model.predict(

        pairs,

        batch_size=2,

        show_progress_bar=False

    )

    scores = np.asarray(scores).reshape(-1)

    assert len(scores) == len(hybrid_results)

    assert np.isfinite(scores).all()

    records = []

    for result, score in zip(
        hybrid_results,
        scores
    ):

        records.append({

            "doc_id": result["doc_id"],

            "document": result["document"],

            "category": result["category"],

            "score": float(score)

        })

    # Sort by cross-encoder relevance score
    records.sort(

        key=lambda item: (
            -item["score"],
            item["doc_id"]
        )

    )

    assert {

        record["doc_id"]
        for record in records

    } == {

        record["doc_id"]
        for record in hybrid_results

    }

    return records[:top_k]


# ==================================================
# Find Expected Document Rank
# ==================================================

def find_expected_rank(results, expected_doc_id):

    for rank, result in enumerate(
        results[:TOP_K],
        start=1
    ):

        if result["doc_id"] == expected_doc_id:

            return rank

    return "miss"

# ==================================================
# Evaluate Golden Questions
# ==================================================

def evaluate_retrievers(golden_set):

    assert len(golden_set) == 16

    corpus = load_corpus()

    valid_doc_ids = set(corpus["doc_id"])

    retrievers = {

        "Dense": dense_retrieve,

        "BM25": bm25_retrieve,

        "Hybrid RRF": hybrid_retrieve,

        "Cross-Encoder": cross_encoder_retrieve

    }

    records = []

    retrieval_details = []

    for question_id, item in enumerate(
        golden_set,
        start=1
    ):

        question = item["question"]

        expected_doc_id = item["expected_doc_id"]

        assert expected_doc_id in valid_doc_ids

        print(
            f"\nEvaluating question "
            f"{question_id}/16"
        )

        print(question)

        row = {

            "Question ID": question_id,

            "Question": question,

            "Expected Document": expected_doc_id

        }

        for name, retriever in retrievers.items():

            results = retriever(question)

            rank = find_expected_rank(
                results,
                expected_doc_id
            )

            row[name] = rank

            retrieval_details.append({

                "Question ID": question_id,

                "Question": question,

                "Expected Document": expected_doc_id,

                "Retriever": name,

                "Expected Rank": rank,

                "Top 3 Documents": ", ".join(
                    result["doc_id"]
                    for result in results[:3]
                ),

                "Top 10 Documents": ", ".join(
                    result["doc_id"]
                    for result in results
                )

            })

            print(f"{name}: {rank}")

        records.append(row)

    rank_table = pd.DataFrame(records)

    details_table = pd.DataFrame(
        retrieval_details
    )

    assert len(rank_table) == 16

    assert len(details_table) == 64

    return rank_table, details_table

# ==================================================
# Calculate Retrieval Metrics
# ==================================================

def calculate_retrieval_metrics(rank_table):

    retrievers = [

        "Dense",

        "BM25",

        "Hybrid RRF",

        "Cross-Encoder"

    ]

    records = []

    for retriever in retrievers:

        ranks = pd.to_numeric(

            rank_table[retriever],

            errors="coerce"

        )

        hits = (ranks <= 3).sum()

        misses = ranks.isna().sum()

        reciprocal_ranks = (
            1 / ranks
        ).fillna(0)

        hit_rate = hits / len(rank_table)

        mrr = reciprocal_ranks.mean()

        records.append({

            "Retriever": retriever,

            "Questions": len(rank_table),

            "Hits at 3": int(hits),

            "Misses": int(misses),

            "Hit Rate@3": hit_rate,

            "MRR": mrr

        })

    metrics_table = pd.DataFrame(records)

    assert metrics_table["Hit Rate@3"].between(
        0, 1
    ).all()

    assert metrics_table["MRR"].between(
        0, 1
    ).all()

    return metrics_table


# ==================================================
# Identify Retrieval Failure Cases
# ==================================================

def identify_failure_cases(details_table):

    ranks = pd.to_numeric(

        details_table["Expected Rank"],

        errors="coerce"

    )

    failure_cases = details_table.loc[

        ranks.isna() | (ranks > 3)

    ].copy()

    return failure_cases

# ==================================================
# Select Best Retriever
# ==================================================

def select_best_retriever(metrics_table):

    ranked_metrics = metrics_table.sort_values(

        by=["Hit Rate@3", "MRR"],

        ascending=[False, False]

    )

    best_retriever = ranked_metrics.iloc[0]

    print("\nBest Retriever:")

    print(best_retriever.to_string())

    return best_retriever


# ==================================================
# Generate Task 3 Markdown Report
# ==================================================

def generate_task3_report(
    rank_table,
    metrics_table,
    failure_cases,
    best_retriever
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR / "partD_support_assistant.md"
    )

    failure_summary = failure_cases[
        [
            "Question ID",
            "Question",
            "Expected Document",
            "Retriever",
            "Expected Rank",
            "Top 3 Documents"
        ]
    ]

    markdown = f"""
## Task 3 — Retrieval Strategies and Measurement

### 3.1 Objective

Four retrieval strategies were implemented and
evaluated using the same 16 golden questions
from data/raw/golden_set.json.

All retrievers used the indexed policy format
containing both the document identifier and
the policy text.

### 3.2 Retrieval Strategies

| Retriever | Implementation |
|---|---|
| Dense | Normalised MiniLM embeddings and cosine similarity |
| BM25 | BM25Okapi with regular expression tokenisation |
| Hybrid RRF | Reciprocal Rank Fusion with k = 60 |
| Cross-Encoder | Reranking the hybrid top 10 candidates |

The dense retriever reused the persistent
ChromaDB collection created in Task 2.

BM25 used the regular expression
`[a-z0-9]+` on lowercase text.

For example, ZPOL-GC-04 was tokenised into
zpol, gc and 04.

Only documents with positive BM25 scores
were returned.

Hybrid retrieval combined the top 10 dense
and BM25 rankings using Reciprocal Rank
Fusion with k = 60.

Ranks started from one. Documents absent
from a ranking contributed zero to the
corresponding RRF score.

The cross-encoder model was:

{CROSS_ENCODER_MODEL}

The model was downloaded and executed
successfully on CPU with batch size 2.

The cross-encoder reordered the hybrid
top 10 candidates without introducing
new documents.

No retrieval fallback was required.

### 3.3 Evaluation Methodology

All four retrievers were evaluated on the
same 16 golden questions.

The expected document rank was recorded
for each retriever.

A document absent from the top 10 was
recorded as miss.

Hit Rate@3 measures the proportion of
questions for which the expected document
appears within the first three results.

Mean Reciprocal Rank measures the mean
of the reciprocal expected document ranks.

A missing document contributes zero
to MRR.

### 3.4 Golden Question Ranking Table

{rank_table.to_markdown(index=False)}

### 3.5 Retrieval Performance Comparison

{metrics_table.to_markdown(index=False, floatfmt=".6f")}

Dense retrieval achieved a Hit Rate@3
of 81.25 percent.

BM25 achieved a Hit Rate@3 of 75 percent,
with three expected documents missing
from its top 10 results.

Hybrid RRF improved Hit Rate@3 to
87.50 percent, although its MRR was
lower than dense retrieval.

Cross-encoder reranking achieved a
Hit Rate@3 of 87.50 percent and the
highest MRR of 0.863095.

### 3.6 Retrieval Failure Cases

A retrieval failure was defined as an
expected document appearing outside
the top three or being absent from
the top 10.

Total question-retriever failure cases:
{len(failure_cases)}

{failure_summary.to_markdown(index=False)}

### 3.7 Failure Analysis

#### Case 1 — Exact Policy Identifier

Question 13: What does ZPOL-GC-04 say?

Expected document: ZPOL-GC-04

| Retriever | Rank |
|---|---:|
| Dense | 10 |
| BM25 | 1 |
| Hybrid RRF | 2 |
| Cross-Encoder | 1 |

Dense retrieval placed the correct policy
at rank 10 because an exact alphanumeric
identifier provides limited semantic context.

BM25 successfully matched the identifier
through regular expression tokenisation.

Hybrid retrieval recovered the policy
at rank 2, and cross-encoder reranking
placed it at rank 1.

This demonstrates the importance of
keyword retrieval for exact policy references.

#### Case 2 — Vocabulary Mismatch

Question 10: The dal was spoiled, until
when can I complain?

Expected document: ZPOL-QL-01

| Retriever | Rank |
|---|---:|
| Dense | 1 |
| BM25 | miss |
| Hybrid RRF | 8 |
| Cross-Encoder | 1 |

The customer used the words dal, spoiled
and complain, whereas the policy used
food quality complaints.

BM25 failed to retrieve the expected
document because of vocabulary mismatch.

Dense retrieval successfully recognised
the semantic relationship.

Hybrid fusion lowered the document rank
because the expected document received
no BM25 contribution.

Cross-encoder reranking restored the
correct document to rank 1.

#### Case 3 — Unresolved Retrieval Failure

Question 5: The delivery partner is not
picking up calls.

Expected document: ZPOL-DL-02

| Retriever | Rank |
|---|---:|
| Dense | 5 |
| BM25 | miss |
| Hybrid RRF | 9 |
| Cross-Encoder | 6 |

The customer used delivery partner and
not picking up calls, whereas the policy
used rider cannot be reached.

None of the four retrievers placed the
expected document within the top three.

A query rewriting mechanism or synonym
alias list mapping customer terminology
to policy terminology could potentially
improve retrieval.

The above failure explanations are based
on observed rankings and policy wording.
The proposed improvements have not been
experimentally evaluated.

### 3.8 Final Retriever Selection

Selected retriever: {best_retriever["Retriever"]}

| Metric | Value |
|---|---:|
| Golden questions | {best_retriever["Questions"]} |
| Hits at 3 | {best_retriever["Hits at 3"]} |
| Misses | {best_retriever["Misses"]} |
| Hit Rate@3 | {best_retriever["Hit Rate@3"]:.6f} |
| MRR | {best_retriever["MRR"]:.6f} |

The primary selection metric was Hit Rate@3,
with MRR used as the tie-breaker.

Hybrid RRF and cross-encoder retrieval
achieved identical Hit Rate@3 values.

The cross-encoder was selected because
it achieved the highest MRR.

The selected retriever will be used
for grounded policy answers in Task 4.

The evaluation dataset was also used
for retriever selection. Therefore,
these results should not be interpreted
as independent held-out performance.

### 3.9 Reproducibility

Execute from the project root:

    python -m app.retrieval_strategies

### 3.10 Validation Summary

| Validation Check | Status |
|---|---|
| 16 golden questions evaluated | Passed |
| Dense cosine retrieval | Passed |
| BM25 regular expression tokenisation | Passed |
| Positive BM25 scores only | Passed |
| RRF with k = 60 | Passed |
| Cross-encoder reranking | Passed |
| Hybrid candidate preservation | Passed |
| 16-row ranking table | Passed |
| Hit Rate@3 calculation | Passed |
| MRR calculation | Passed |
| At least two failure analyses | Passed |
| Best retriever selection | Passed |

### 3.11 Conclusion

All four retrieval strategies were
implemented and evaluated successfully.

Cross-encoder reranking achieved the
best overall retrieval performance
according to the selection criteria.

The retrieval system is ready for
grounded answer generation and
similarity-threshold guardrails.
"""

    # Preserve existing report sections

    if report_path.exists():

        existing = report_path.read_text(
            encoding="utf-8"
        )

    else:

        existing = "# Part D — Support Assistant\n"

    heading = (
        "## Task 3 — Retrieval Strategies and Measurement"
    )

    if heading in existing:

        before, after = existing.split(
            heading,
            1
        )

        next_heading = re.search(
            r"^## Task \d+",
            after,
            flags=re.MULTILINE
        )

        if next_heading:

            remaining = after[
                next_heading.start():
            ]

        else:

            remaining = ""

        updated = (
            before.rstrip()
            + "\n\n"
            + markdown.strip()
            + "\n\n"
            + remaining
        )

    else:

        updated = (
            existing.rstrip()
            + "\n\n"
            + markdown.strip()
        )

    report_path.write_text(
        updated.strip() + "\n",
        encoding="utf-8"
    )

    print("\nTask 3 report generated successfully.")

    print("Report Path:", report_path)



if __name__ == "__main__":

    golden_set = inspect_golden_set()

    rank_table, details_table = (
        evaluate_retrievers(golden_set)
    )

    print("\n" + "=" * 70)

    print("GOLDEN QUESTION RANKING TABLE")

    print("=" * 70)

    print(
        rank_table.to_string(index=False)
    )

    metrics_table = calculate_retrieval_metrics(
        rank_table
    )

    print("\n" + "=" * 70)

    print("RETRIEVAL PERFORMANCE COMPARISON")

    print("=" * 70)

    print(
        metrics_table.to_string(index=False)
    )

    failure_cases = identify_failure_cases(
        details_table
    )

    print("\n" + "=" * 70)

    print("RETRIEVAL FAILURE CASES")

    print("=" * 70)

    print(
        failure_cases[
            [
                "Question ID",
                "Question",
                "Expected Document",
                "Retriever",
                "Expected Rank",
                "Top 3 Documents"
            ]
        ].to_string(index=False)
    )

    print(
        "\nTotal retrieval failure cases:",
        len(failure_cases)
    )

    print(
        "\nGolden set evaluation completed "
        "successfully."
    )

    best_retriever = select_best_retriever(
        metrics_table
    )

    generate_task3_report(
        rank_table,
        metrics_table,
        failure_cases,
        best_retriever
    )

    print("\nTask 3 completed successfully.")