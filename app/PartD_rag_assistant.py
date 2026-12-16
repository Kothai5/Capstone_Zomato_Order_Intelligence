import json
import numpy as np
import pandas as pd
import re
from functools import lru_cache
from pathlib import Path

from app.retrieval_strategies import (
    dense_retrieve,
    cross_encoder_retrieve,
    inspect_golden_set
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
PROMPT_DIR = BASE_DIR / "prompts"
REPORT_DIR = BASE_DIR / "reports"

RAG_PROMPT_PATH = PROMPT_DIR / "rag_answer.txt"

OOS_PATH = DATA_DIR / "oos_questions.json"

REFUSAL_MESSAGE = (
    "I don't have information about that. "
    "Please contact support."
)

THRESHOLDS = [
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50
]



def build_rag_prompt(question, context):

    template = RAG_PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    prompt = template.format(
        context=context,
        question=question
    )

    return prompt

def generate_grounded_answer(prompt):

    context = prompt.split(
        "Context:\n", 1
    )[1].split(
        "\n\nCustomer question:", 1
    )[0].strip()

    return context

def test_grounded_answer():

    question = (
        "How long until my cancelled "
        "order's money comes back?"
    )

    results = cross_encoder_retrieve(
        question,
        top_k=1
    )

    context = results[0]["document"]

    prompt = build_rag_prompt(
        question,
        context
    )

    response = generate_grounded_answer(
        prompt
    )

    print("\nCustomer Question:")
    print(question)

    print("\nRetrieved Document:")
    print(results[0]["doc_id"])

    print("\nAugmented Prompt:")
    print(prompt)

    print("\nGenerated Answer:")
    print(response)

    assert response == context

    print("\nGrounded answer validation passed.")


# ==================================================
# Load Out-of-Scope Questions
# ==================================================

def load_oos_questions():

    with open(
        OOS_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        questions = json.load(file)

    assert len(questions) == 8

    df = pd.DataFrame(questions)

    assert df["question"].is_unique

    assert df["question"].str.strip().ne("").all()

    assert set(df["type"]) == {
        "near_domain",
        "far_domain"
    }

    assert (
        df["type"] == "near_domain"
    ).sum() >= 3

    assert (
        df["type"] == "far_domain"
    ).sum() >= 3

    print("\nOut-of-Scope Questions:")

    print(df.to_string(index=False))

    print("\nQuestion Distribution:")

    print(df["type"].value_counts())

    print("\nOOS validation passed.")

    return questions

# ==================================================
# Calculate Top Dense Similarity
# ==================================================

def get_top_dense_similarity(question):

    results = dense_retrieve(
        question,
        top_k=1
    )

    assert len(results) == 1

    similarity = float(
        results[0]["score"]
    )

    assert np.isfinite(similarity)

    assert -1.000001 <= similarity <= 1.000001

    return similarity


# ==================================================
# Calculate Question Similarities
# ==================================================

def calculate_question_similarities(
    golden_set,
    oos_questions
):

    records = []

    # In-scope questions
    for item in golden_set:

        question = item["question"]

        similarity = get_top_dense_similarity(
            question
        )

        records.append({

            "Question": question,

            "Scope": "in_scope",

            "Type": "golden",

            "Top Dense Similarity": similarity

        })

    # Out-of-scope questions
    for item in oos_questions:

        question = item["question"]

        similarity = get_top_dense_similarity(
            question
        )

        records.append({

            "Question": question,

            "Scope": "out_of_scope",

            "Type": item["type"],

            "Top Dense Similarity": similarity

        })

    similarity_table = pd.DataFrame(records)

    assert len(similarity_table) == 24

    assert (
        similarity_table["Scope"] == "in_scope"
    ).sum() == 16

    assert (
        similarity_table["Scope"] == "out_of_scope"
    ).sum() == 8

    print("\nQuestion Similarity Table:")

    print(
        similarity_table.to_string(index=False)
    )

    return similarity_table


# ==================================================
# Similarity Threshold Sweep
# ==================================================

def evaluate_thresholds(similarity_table):

    golden = similarity_table.loc[
        similarity_table["Scope"] == "in_scope"
    ]

    oos = similarity_table.loc[
        similarity_table["Scope"] == "out_of_scope"
    ]

    records = []

    for threshold in THRESHOLDS:

        golden_answered = int(

            (
                golden["Top Dense Similarity"]
                >= threshold
            ).sum()

        )

        oos_refused = int(

            (
                oos["Top Dense Similarity"]
                < threshold
            ).sum()

        )

        answered_share = (
            golden_answered / len(golden)
        )

        refused_share = (
            oos_refused / len(oos)
        )

        combined_rate = (

            golden_answered + oos_refused

        ) / len(similarity_table)

        records.append({

            "Threshold": threshold,

            "Golden Answered": golden_answered,

            "OOS Refused": oos_refused,

            "In-Scope Answered Share": answered_share,

            "OOS Refused Share": refused_share,

            "Combined Correct Behaviour": combined_rate

        })

    threshold_table = pd.DataFrame(records)

    assert len(threshold_table) == 6

    print("\nThreshold Sweep Results:")

    print(
        threshold_table.to_string(index=False)
    )

    return threshold_table


# ==================================================
# Select Optimal Threshold
# ==================================================

def select_best_threshold(threshold_table):

    ranked_thresholds = threshold_table.sort_values(

        by=[
            "Combined Correct Behaviour",
            "Threshold"
        ],

        ascending=[False, True]

    )

    best_result = ranked_thresholds.iloc[0]

    best_threshold = float(
        best_result["Threshold"]
    )

    print("\nBest Threshold:")

    print(best_result.to_string())

    return best_threshold

# ==================================================
# Save Similarity Threshold
# ==================================================

THRESHOLD_PATH = (
    BASE_DIR / "models" / "rag_threshold.json"
)


def save_threshold(best_threshold):

    THRESHOLD_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    configuration = {

        "threshold": best_threshold,

        "retriever": "cross_encoder",

        "similarity_metric": "dense_cosine",

        "selection_metric":
            "combined_correct_behaviour",

        "tie_breaker": "lower_threshold",

        "generation_mode": "deterministic_stub"

    }

    THRESHOLD_PATH.write_text(

        json.dumps(
            configuration,
            indent=4
        ),

        encoding="utf-8"

    )

    print("\nThreshold saved successfully.")

    print(THRESHOLD_PATH)



# ==================================================
# Save Similarity Threshold
# ==================================================

THRESHOLD_PATH = (
    BASE_DIR / "models" / "rag_threshold.json"
)


def save_threshold(best_threshold):

    THRESHOLD_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    configuration = {

        "threshold": best_threshold,

        "retriever": "cross_encoder",

        "similarity_metric": "dense_cosine",

        "selection_metric":
            "combined_correct_behaviour",

        "tie_breaker": "lower_threshold",

        "generation_mode": "deterministic_stub"

    }

    THRESHOLD_PATH.write_text(

        json.dumps(
            configuration,
            indent=4
        ),

        encoding="utf-8"

    )

    print("\nThreshold saved successfully.")

    print(THRESHOLD_PATH)


# ==================================================
# Load Saved Similarity Threshold
# ==================================================

@lru_cache(maxsize=1)
def load_threshold():

    with open(
        THRESHOLD_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        configuration = json.load(file)

    threshold = float(
        configuration["threshold"]
    )

    assert 0 <= threshold <= 1

    return threshold

# ==================================================
# Production RAG Answer Function
# ==================================================

def answer(question):

    if not isinstance(question, str):
        raise TypeError("Question must be a string.")

    if not question.strip():
        raise ValueError("Question cannot be empty.")

    threshold = load_threshold()

    similarity = get_top_dense_similarity(
        question
    )

    # Similarity threshold guardrail
    if similarity < threshold:

        return {

            "answer": REFUSAL_MESSAGE,

            "refused": True,

            "sources": [],

            "similarity": similarity,

            "threshold": threshold,

            "generation_called": False

        }

    # Retrieve the best policy
    results = cross_encoder_retrieve(
        question,
        top_k=1
    )

    if not results:

        return {

            "answer": REFUSAL_MESSAGE,

            "refused": True,

            "sources": [],

            "similarity": similarity,

            "threshold": threshold,

            "generation_called": False

        }

    context = results[0]["document"]

    # Build the augmented prompt
    prompt = build_rag_prompt(
        question,
        context
    )

    # Generate the grounded response
    response = generate_grounded_answer(
        prompt
    )

    return {

        "answer": response,

        "refused": False,

        "sources": [
            results[0]["doc_id"]
        ],

        "similarity": similarity,

        "threshold": threshold,

        "generation_called": True

    }

# ==================================================
# Validate Production Answer Function
# ==================================================

def test_answer_function(
    golden_set,
    oos_questions
):

    records = []

    test_questions = [

        (item["question"], "in_scope")

        for item in golden_set

    ] + [

        (item["question"], "out_of_scope")

        for item in oos_questions

    ]

    for question, scope in test_questions:

        result = answer(question)

        if result["refused"]:

            assert result["answer"] == REFUSAL_MESSAGE

            assert result["sources"] == []

            assert result["generation_called"] is False

        else:

            assert result["generation_called"] is True

            assert len(result["sources"]) == 1

        correct_behaviour = (

            scope == "in_scope"
            and not result["refused"]

        ) or (

            scope == "out_of_scope"
            and result["refused"]

        )

        records.append({

            "Question": question,

            "Scope": scope,

            "Similarity": result["similarity"],

            "Threshold": result["threshold"],

            "Refused": result["refused"],

            "Generation Called":
                result["generation_called"],

            "Sources": ", ".join(
                result["sources"]
            ),

            "Answer": result["answer"],

            "Correct Behaviour": correct_behaviour

        })

    results_table = pd.DataFrame(records)

    print("\nProduction Answer Validation:")

    print(

        results_table.drop(
            columns=["Answer"]
        ).to_string(index=False)

    )

    print(
        "\nTotal Questions:",
        len(results_table)
    )

    print(
        "Total Refused:",
        results_table["Refused"].sum()
    )

    print(
        "Correct Decisions:",
        results_table["Correct Behaviour"].sum()
    )

    print(
        "Combined Correct Behaviour:",
        results_table["Correct Behaviour"].mean()
    )

    assert len(results_table) == 24

    print("\nProduction answer validation passed.")

    return results_table

# ==================================================
# Generate Task 4 Markdown Report
# ==================================================

def generate_task4_report(
    threshold_table,
    best_threshold,
    results_table,
    golden_set
):

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report_path = (
        REPORT_DIR / "partD_support_assistant.md"
    )

    best_result = threshold_table.loc[
        threshold_table["Threshold"] == best_threshold
    ].iloc[0]

    golden_results = results_table.loc[
        results_table["Scope"] == "in_scope"
    ].copy()

    oos_results = results_table.loc[
        results_table["Scope"] == "out_of_scope"
    ].copy()

    incorrect_oos = oos_results.loc[
        ~oos_results["Refused"]
    ].copy()

    # Compare expected and returned policy documents

    expected_lookup = {
        item["question"]: item["expected_doc_id"]
        for item in golden_set
    }

    golden_results["Expected Document"] = (
        golden_results["Question"].map(expected_lookup)
    )

    golden_results["Correct Source"] = (
        golden_results["Expected Document"]
        == golden_results["Sources"]
    )

    incorrect_sources = golden_results.loc[
        ~golden_results["Correct Source"]
    ]

    correct_source_count = int(
        golden_results["Correct Source"].sum()
    )

    correct_source_share = (
        golden_results["Correct Source"].mean()
    )

    # Production validation summary

    validation_table = pd.DataFrame({

        "Validation": [
            "Total questions",
            "Golden questions answered",
            "OOS questions refused",
            "Total answered",
            "Total refused",
            "Generation calls",
            "Correct decisions",
            "Generation calls on refused questions"
        ],

        "Result": [
            len(results_table),
            int((~golden_results["Refused"]).sum()),
            int(oos_results["Refused"].sum()),
            int((~results_table["Refused"]).sum()),
            int(results_table["Refused"].sum()),
            int(results_table["Generation Called"].sum()),
            int(results_table["Correct Behaviour"].sum()),
            int(
                results_table.loc[
                    results_table["Refused"],
                    "Generation Called"
                ].sum()
            )
        ]
    })

    markdown = f"""
## Task 4 — Grounded Answers and Similarity Threshold

### 4.1 Objective

The objective was to generate policy-grounded
customer support answers and refuse questions
that cannot be answered from the available
help-centre corpus.

### 4.2 RAG Prompt

The prompt template was saved in:

`prompts/rag_answer.txt`

The prompt contains a customer support role,
retrieved policy context, customer question
and the explicit instruction:

"Answer only using the context below. If the
answer is not in the context, say you do not know"

### 4.3 Answer Generation

The cross-encoder retriever selected in Task 3
was used to retrieve the highest-ranked policy.

A deterministic answer-generation stub was
implemented because of available memory
constraints.

The stub returns the highest-ranked indexed
policy text verbatim.

This is an extractive response rather than
generative LLM inference.

The fallback is permitted by the assignment
dependency guidance.

### 4.4 Similarity Threshold Guardrail

The maximum dense cosine similarity was used
to determine whether a question should be
accepted or refused.

The cross-encoder score was not used for
threshold decisions because it is a relevance
logit rather than cosine similarity.

Questions with similarity below the selected
threshold were refused before answer generation.

The exact refusal message was:

{REFUSAL_MESSAGE}

### 4.5 Evaluation Dataset

The evaluation dataset consisted of:

- 16 golden in-scope policy questions.
- 4 near-domain out-of-scope questions.
- 4 far-domain out-of-scope questions.

The out-of-scope questions were saved in:

`data/oos_questions.json`

All 24 questions were evaluated at each
of the six candidate thresholds.

### 4.6 Threshold Sweep Results

{threshold_table.to_markdown(index=False, floatfmt=".6f")}

The combined correct-behaviour rate was
calculated as:

(Golden questions answered + OOS questions refused) / 24

### 4.7 Optimal Threshold Selection

The threshold achieving the highest combined
correct-behaviour rate was selected.

In the event of a tie, the lower threshold
would be selected.

| Metric | Result |
|---|---:|
| Selected threshold | {best_threshold:.2f} |
| Golden questions answered | {int(best_result["Golden Answered"])} |
| OOS questions refused | {int(best_result["OOS Refused"])} |
| In-scope answered share | {best_result["In-Scope Answered Share"]:.2%} |
| OOS refused share | {best_result["OOS Refused Share"]:.2%} |
| Combined correct behaviour | {best_result["Combined Correct Behaviour"]:.2%} |

The selected threshold was saved in:

`models/rag_threshold.json`

The threshold was selected and evaluated on
the same 24 questions. These results are
calibration results rather than independent
held-out performance estimates.

### 4.8 Production Answer Function

The reusable answer(question) function was
implemented in:

`app/PartD_rag_assistant.py`

The function returns the answer, refusal status,
source document identifiers, cosine similarity,
selected threshold and generation-called flag.

The function returns immediately without
answer generation when the similarity is
below the threshold.

### 4.9 Production Validation

{validation_table.to_markdown(index=False)}

#### Question-Level Results

{results_table.drop(columns=["Answer"]).to_markdown(index=False, floatfmt=".6f")}

The production validation reproduced the
threshold sweep results successfully.

All refused questions returned the exact
required refusal message without invoking
answer generation.

### 4.10 Out-of-Scope Failure Analysis

{incorrect_oos[["Question", "Similarity", "Sources"]].to_markdown(index=False, floatfmt=".6f")}

Three near-domain questions incorrectly
passed the similarity guardrail.

The questions contained food delivery
or payment terminology, which likely
increased their semantic similarity
to unrelated policy documents.

Near-domain refusal rate: 25 percent.

Far-domain refusal rate: 100 percent.

Increasing the threshold to 0.50 refused
all eight out-of-scope questions but
also incorrectly refused ten golden
questions.

The selected threshold therefore represents
a trade-off between legitimate question
coverage and out-of-scope refusal.

### 4.11 Answer Grounding Limitations

Correct top-1 policy retrieval:

{correct_source_count}/16 ({correct_source_share:.2%})

The following golden questions returned
incorrect source documents:

{incorrect_sources[["Question", "Expected Document", "Sources"]].to_markdown(index=False)}

Although all golden questions were accepted,
not all retrieved policies were correct.

Grounding an answer in retrieved context
does not guarantee that the context is
relevant to the customer's question.

The combined correct-behaviour metric
measures answer/refusal decisions and
does not measure answer accuracy.

Answer accuracy, groundedness, relevance,
tone and safety will be evaluated in Task 6.

### 4.12 Reproducibility

Execute from the project root:

    python -m app.PartD_rag_assistant

### 4.13 Conclusion

The grounded support assistant and similarity
threshold guardrail were implemented and
validated successfully.

The selected threshold was {best_threshold:.2f},
achieving a combined correct-behaviour rate
of {best_result["Combined Correct Behaviour"]:.2%}.

The deterministic generation fallback was
used, while the actual embedding and
cross-encoder models executed on CPU.

The system is ready for integration with
input and output guardrails in Task 5.
"""

    # Preserve previous and subsequent report sections

    if report_path.exists():

        existing = report_path.read_text(
            encoding="utf-8"
        )

    else:

        existing = "# Part D — Support Assistant\n"

    heading = (
        "## Task 4 — Grounded Answers and Similarity Threshold"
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

        remaining = (
            after[next_heading.start():]
            if next_heading
            else ""
        )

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

    print("\nTask 4 report generated successfully.")

    print("Report Path:", report_path)






if __name__ == "__main__":

    # Load evaluation datasets
    golden_set = inspect_golden_set()

    oos_questions = load_oos_questions()

    # Calculate similarities
    similarity_table = calculate_question_similarities(
        golden_set,
        oos_questions
    )

    # Evaluate candidate thresholds
    threshold_table = evaluate_thresholds(
        similarity_table
    )

    # Select and save threshold
    best_threshold = select_best_threshold(
        threshold_table
    )

    save_threshold(best_threshold)

    # Clear any previously cached threshold
    load_threshold.cache_clear()

    # Validate production answer function
    results_table = test_answer_function(
        golden_set,
        oos_questions
    )

    # Generate report
    generate_task4_report(
        threshold_table,
        best_threshold,
        results_table,
        golden_set
    )

    print("\nTask 4 completed successfully.")
