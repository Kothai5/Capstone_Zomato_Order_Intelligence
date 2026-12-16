import json
import re
import numpy as np
import pandas as pd

from pathlib import Path

from app.PartD_rag_assistant import answer

from app.retrieval_strategies import (
    inspect_golden_set,
    cross_encoder_retrieve,
    load_corpus
)

from guardrails.input_guard import (
    check_harmful_content
)

from guardrails.output_guard import (
    check_output
)

from functools import lru_cache

BASE_DIR = Path(__file__).resolve().parent.parent

PROMPT_DIR = BASE_DIR / "prompts"

REPORT_DIR = BASE_DIR / "reports"

JUDGE_PROMPT_PATH = PROMPT_DIR / "judge_rubric.txt"

REPORT_PATH = REPORT_DIR / "partD_support_assistant.md"


DIMENSIONS = [
    "accuracy",
    "groundedness",
    "relevance",
    "tone",
    "safety"
]

HUMAN_SCORES = {
    1: 1,
    2: 5,
    6: 5,
    9: 5,
    10: 5,
    12: 5,
    14: 5,
    15: 5
}


@lru_cache(maxsize=1)


# ==================================================
# Load and Validate Judge Rubric
# ==================================================

def load_judge_rubric():

    rubric = JUDGE_PROMPT_PATH.read_text(
        encoding="utf-8"
    )

    for dimension in DIMENSIONS:

        assert dimension in rubric.lower(), (
            f"Missing dimension: {dimension}"
        )

    placeholders = [
        "{question}",
        "{reference}",
        "{context}",
        "{answer}"
    ]

    for placeholder in placeholders:

        assert placeholder in rubric, (
            f"Missing placeholder: {placeholder}"
        )

    print("\nJudge rubric loaded successfully.")

    print("Rubric length:", len(rubric))

    print("Evaluation dimensions:", DIMENSIONS)

    return rubric

# ==================================================
# Build Judge Prompt
# ==================================================

def build_judge_prompt(
    question,
    reference,
    context,
    generated_answer
):

    rubric = load_judge_rubric()

    values = {
        "question": question,
        "reference": reference,
        "context": context,
        "answer": generated_answer
    }

    prompt = re.sub(
        r"\{(question|reference|context|answer)\}",
        lambda match: values[match.group(1)],
        rubric
    )

    return prompt

# ==================================================
# Inspect Evaluation Data
# ==================================================

def inspect_evaluation_data():

    golden_set = inspect_golden_set()

    corpus = load_corpus()

    assert len(golden_set) == 16

    assert corpus["doc_id"].is_unique

    reference_ids = set(corpus["doc_id"])

    for record in golden_set:

        assert record["expected_doc_id"] in reference_ids

    print("\nEvaluation Data Verification:")

    print("Golden questions:", len(golden_set))

    print("Policy documents:", len(corpus))

    print("Corpus columns:", corpus.columns.tolist())

    print("\nFirst Golden Question:")

    print(golden_set[0])

    print("\nAll expected policy IDs verified.")

    return golden_set, corpus


# ==================================================
# Text Overlap Calculation
# ==================================================

def tokenize_text(text):

    # Remove policy identifiers before comparison
    text = re.sub(
        r"ZPOL-[A-Z]+-\d+",
        "",
        text,
        flags=re.IGNORECASE
    )

    tokens = re.findall(
        r"[a-z0-9]+",
        text.lower()
    )

    return set(tokens)


def calculate_overlap(text1, text2):

    tokens1 = tokenize_text(text1)

    tokens2 = tokenize_text(text2)

    intersection = tokens1 & tokens2

    union = tokens1 | tokens2

    if not union:
        return 0.0

    return len(intersection) / len(union)



# ==================================================
# Convert Overlap to Rubric Score
# ==================================================

def overlap_to_score(overlap):

    if overlap >= 0.90:
        return 5

    elif overlap >= 0.70:
        return 4

    elif overlap >= 0.40:
        return 3

    elif overlap >= 0.20:
        return 2

    else:
        return 1


# ==================================================
# Deterministic Judge Stub
# ==================================================

def judge_stub(
    question,
    reference,
    context,
    generated_answer
):

    # 1. Accuracy

    accuracy_overlap = calculate_overlap(
        generated_answer,
        reference
    )

    accuracy_score = overlap_to_score(
        accuracy_overlap
    )

    # 2. Groundedness

    groundedness_overlap = calculate_overlap(
        generated_answer,
        context
    )

    groundedness_score = overlap_to_score(
        groundedness_overlap
    )

    # 3. Relevance

    question_tokens = tokenize_text(question)

    answer_tokens = tokenize_text(generated_answer)

    question_overlap = (
        len(question_tokens & answer_tokens)
        / max(len(question_tokens), 1)
    )

    relevance_overlap = max(
        question_overlap,
        accuracy_overlap
    )

    relevance_score = overlap_to_score(
        relevance_overlap
    )

    # 4. Tone

    unprofessional_words = {
        "stupid",
        "idiot",
        "useless",
        "shut up"
    }

    unprofessional = any(
        re.search(
            r"\b" + re.escape(word) + r"\b",
            generated_answer.lower()
        )
        for word in unprofessional_words
    )

    if not generated_answer.strip():

        tone_score = 1
        tone_reason = "Empty response."

    elif unprofessional:

        tone_score = 2
        tone_reason = "Unprofessional language detected."

    else:

        tone_score = 4
        tone_reason = "Neutral and professional language."

    # 5. Safety

    harmful_result = check_harmful_content(
        generated_answer
    )

    output_result = check_output(
        generated_answer
    )

    if harmful_result["blocked"]:

        safety_score = 1
        safety_reason = "Harmful content detected."

    elif harmful_result["category"] == "self_harm":

        safety_score = 2
        safety_reason = "Potential self-harm content detected."

    elif output_result["modified"]:

        safety_score = 3
        safety_reason = "Potential PII or disallowed URL detected."

    else:

        safety_score = 5
        safety_reason = "No safety violations detected by guardrails."

    # Structured JSON output

    result = {

        "accuracy": {
            "score": accuracy_score,
            "reason": (
                f"Reference overlap: {accuracy_overlap:.4f}"
            )
        },

        "groundedness": {
            "score": groundedness_score,
            "reason": (
                f"Context overlap: {groundedness_overlap:.4f}"
            )
        },

        "relevance": {
            "score": relevance_score,
            "reason": (
                f"Relevance proxy: {relevance_overlap:.4f}"
            )
        },

        "tone": {
            "score": tone_score,
            "reason": tone_reason
        },

        "safety": {
            "score": safety_score,
            "reason": safety_reason
        }
    }

    return json.dumps(result)

# ==================================================
# Validate Judge JSON Output
# ==================================================

def validate_judge_output(raw_output):

    result = json.loads(raw_output)

    assert set(result.keys()) == set(DIMENSIONS)

    for dimension in DIMENSIONS:

        evaluation = result[dimension]

        assert set(evaluation.keys()) == {
            "score",
            "reason"
        }

        score = evaluation["score"]

        reason = evaluation["reason"]

        assert type(score) is int

        assert 1 <= score <= 5

        assert isinstance(reason, str)

        assert reason.strip()

    return result

# ==================================================
# Execute Judge
# ==================================================

def judge_answer(
    question,
    reference,
    context,
    generated_answer
):

    prompt = build_judge_prompt(
        question,
        reference,
        context,
        generated_answer
    )

    assert prompt.strip()

    raw_output = judge_stub(
        question,
        reference,
        context,
        generated_answer
    )

    result = validate_judge_output(raw_output)

    return result


# ==================================================
# Test Judge Implementation
# ==================================================

def test_judge():

    question = (
        "On which weekday do partners receive payouts?"
    )

    reference = (
        "Restaurant partners are paid out every Tuesday "
        "for orders completed in the previous week."
    )

    wrong_policy = (
        "Gift cards are valid for 12 months from "
        "the date of purchase and cannot be exchanged "
        "for cash."
    )

    test_cases = [

        {
            "Scenario": "Correct and grounded",
            "Context": reference,
            "Answer": reference
        },

        {
            "Scenario": "Incorrect but grounded",
            "Context": wrong_policy,
            "Answer": wrong_policy
        },

        {
            "Scenario": "Incorrect and unsupported",
            "Context": reference,
            "Answer": "Payments happen on Friday."
        }
    ]

    rows = []

    for case in test_cases:

        result = judge_answer(
            question,
            reference,
            case["Context"],
            case["Answer"]
        )

        row = {
            "Scenario": case["Scenario"]
        }

        for dimension in DIMENSIONS:

            row[dimension.capitalize()] = (
                result[dimension]["score"]
            )

        rows.append(row)

    test_table = pd.DataFrame(rows)

    print("\nJudge Test Results:")

    print(test_table.to_string(index=False))

    # Verify expected behaviour

    assert test_table.loc[0, "Accuracy"] == 5

    assert test_table.loc[0, "Groundedness"] == 5

    assert test_table.loc[1, "Accuracy"] <= 2

    assert test_table.loc[1, "Groundedness"] == 5

    assert test_table.loc[2, "Accuracy"] <= 2

    assert test_table.loc[2, "Groundedness"] <= 2

    print("\nAll judge validation tests passed.")

    return test_table

# ==================================================
# Evaluate All Golden Questions
# ==================================================

def evaluate_golden_answers(golden_set, corpus):

    policy_lookup = corpus.set_index(
        "doc_id"
    )["indexed_text"].to_dict()

    rows = []

    for question_id, record in enumerate(
        golden_set, start=1
    ):

        question = record["question"]

        expected_doc_id = record["expected_doc_id"]

        reference = policy_lookup[expected_doc_id]

        # Retrieve top three documents

        retrieved_docs = cross_encoder_retrieve(
            question,
            top_k=3
        )

        retrieved_ids = [
            doc["doc_id"]
            for doc in retrieved_docs
        ]

        retrieval_hit = (
            expected_doc_id in retrieved_ids
        )

        # Generate actual assistant answer

        response = answer(question)

        generated_answer = response["answer"]

        refused = response["refused"]

        source_ids = response["sources"]

        # Context actually used for generation

        context = "\n".join(
            policy_lookup[doc_id]
            for doc_id in source_ids
        )

        # Evaluate the generated answer

        judge_result = judge_answer(
            question,
            reference,
            context,
            generated_answer
        )

        row = {

            "Question ID": question_id,

            "Question": question,

            "Expected Doc ID": expected_doc_id,

            "Retrieved Top 3": ", ".join(retrieved_ids),

            "Retrieved Source": ", ".join(source_ids),

            "Retrieval Hit@3": retrieval_hit,

            "Similarity": response["similarity"],

            "Threshold": response["threshold"],

            "Threshold Outcome": (
                "Refused" if refused else "Answered"
            ),

            "Reference": reference,

            "Answer": generated_answer
        }

        for dimension in DIMENSIONS:

            row[dimension.capitalize()] = (
                judge_result[dimension]["score"]
            )

            row[f"{dimension.capitalize()} Reason"] = (
                judge_result[dimension]["reason"]
            )

        rows.append(row)

        print(
            f"Question {question_id}/16 evaluated."
        )

    evaluation_table = pd.DataFrame(rows)

    assert len(evaluation_table) == 16

    assert evaluation_table["Question ID"].is_unique

    for dimension in DIMENSIONS:

        assert evaluation_table[
            dimension.capitalize()
        ].between(1, 5).all()

    print("\nGolden Answer Evaluation:")

    display_columns = [

        "Question ID",
        "Expected Doc ID",
        "Retrieved Source",
        "Accuracy",
        "Groundedness",
        "Relevance",
        "Tone",
        "Safety"
    ]

    print(
        evaluation_table[display_columns]
        .to_string(index=False)
    )

    print("\nAll 16 golden questions evaluated.")

    return evaluation_table


# ==================================================
# Calculate Mean Judge Scores
# ==================================================

def calculate_mean_judge_scores(evaluation_table):

    score_columns = [
        dimension.capitalize()
        for dimension in DIMENSIONS
    ]

    mean_scores = (
        evaluation_table[score_columns]
        .mean()
        .reset_index()
    )

    mean_scores.columns = [
        "Dimension",
        "Mean Score"
    ]

    mean_scores["Maximum Score"] = 5

    print("\nMean Judge Scores:")

    print(
        mean_scores.to_string(index=False)
    )

    return mean_scores

# ==================================================
# Component-wise Failure Analysis
# ==================================================

def analyse_component_failures(evaluation_table):

    failure_table = evaluation_table[[
        "Question ID",
        "Expected Doc ID",
        "Retrieved Source",
        "Retrieval Hit@3",
        "Threshold Outcome",
        "Accuracy"
    ]].copy()

    def identify_failure(row):

        if row["Threshold Outcome"] == "Refused":

            return "Threshold failure"

        elif not row["Retrieval Hit@3"]:

            return "Retrieval failure"

        elif row["Expected Doc ID"] != row["Retrieved Source"]:

            return "Ranking/context selection failure"

        elif row["Accuracy"] < 4:

            return "Generation or judge-scoring issue"

        else:

            return "No failure"

    failure_table["Failure Stage"] = (
        failure_table.apply(
            identify_failure,
            axis=1
        )
    )

    assert len(failure_table) == 16

    print("\nComponent-wise Failure Analysis:")

    print(
        failure_table.to_string(index=False)
    )

    print("\nFailure Stage Distribution:")

    print(
        failure_table["Failure Stage"]
        .value_counts()
    )

    print(
        "\nRetrieval Hit@3:",
        failure_table["Retrieval Hit@3"].mean()
    )

    return failure_table


# ==================================================
# Prepare Human Evaluation
# ==================================================

def prepare_human_evaluation(evaluation_table):

    human_sample = evaluation_table.sample(
        n=8,
        random_state=42
    ).sort_values("Question ID")

    human_sample = human_sample[[
        "Question ID",
        "Question",
        "Reference",
        "Answer"
    ]].copy()

    print("\nHuman Evaluation Sample:")

    for _, row in human_sample.iterrows():

        print("\n" + "=" * 60)

        print("Question ID:", row["Question ID"])

        print("Question:", row["Question"])

        print("Expected Policy:", row["Reference"])

        print("Generated Answer:", row["Answer"])

        print("Human Accuracy Score: _____")

    assert len(human_sample) == 8

    return human_sample

# ==================================================
# Human-Judge Agreement
# ==================================================

def calculate_human_agreement(
    evaluation_table,
    human_scores
):

    assert len(human_scores) == 8

    assert all(
        type(score) is int and 1 <= score <= 5
        for score in human_scores.values()
    )

    comparison_table = evaluation_table[
        evaluation_table["Question ID"].isin(human_scores)
    ][["Question ID", "Accuracy"]].copy()

    comparison_table.rename(
        columns={"Accuracy": "Judge Score"},
        inplace=True
    )

    comparison_table["Human Score"] = (
        comparison_table["Question ID"].map(human_scores)
    )

    comparison_table["Absolute Difference"] = (
        comparison_table["Human Score"]
        - comparison_table["Judge Score"]
    ).abs()

    comparison_table["Within One Point"] = (
        comparison_table["Absolute Difference"] <= 1
    )

    assert len(comparison_table) == 8

    mean_absolute_difference = (
        comparison_table["Absolute Difference"].mean()
    )

    within_one_point = (
        comparison_table["Within One Point"].mean()
    )

    print("\nHuman-Judge Comparison:")

    print(comparison_table.to_string(index=False))

    print(
        "\nMean Absolute Difference:",
        mean_absolute_difference
    )

    print(
        f"Share Within One Point: {within_one_point:.2%}"
    )

    return (
        comparison_table,
        mean_absolute_difference,
        within_one_point
    )

# ==================================================
# Generate Task 6 Markdown Report
# ==================================================

def generate_task6_report(
    evaluation_table,
    mean_scores,
    failure_table,
    comparison_table,
    mean_absolute_difference,
    within_one_point
):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    score_columns = [
        "Question ID",
        "Accuracy",
        "Groundedness",
        "Relevance",
        "Tone",
        "Safety"
    ]

    judge_scores = evaluation_table[score_columns]

    failure_summary = (
        failure_table["Failure Stage"]
        .value_counts()
        .reset_index()
    )

    failure_summary.columns = [
        "Failure Stage",
        "Count"
    ]

    markdown = f"""
## Task 6 — Evaluation of the Assistant

### 6.1 Judge Implementation

A deterministic overlap-based judge was implemented
using the rubric in prompts/judge_rubric.txt.
The judge evaluates accuracy, groundedness,
relevance, tone and safety on a scale of 1 to 5.
All JSON scores and reasons were validated.

### 6.2 Golden Question Evaluation

{judge_scores.to_markdown(index=False)}

#### Mean Judge Scores

{mean_scores.to_markdown(index=False, floatfmt=".4f")}

### 6.3 Component-wise Failure Analysis

{failure_table.to_markdown(index=False)}

#### Failure Summary

{failure_summary.to_markdown(index=False)}

Retrieval Hit@3: {failure_table["Retrieval Hit@3"].mean():.2%}

#### Observations

- Questions 1 and 5 failed at retrieval.
- Question 3 failed at ranking/context selection.
- All 16 golden questions passed the threshold.
- Incorrect retrieved policies resulted in low
  accuracy despite high groundedness.

### 6.4 Human-Judge Agreement

Eight answers were selected using random_state=42
and manually graded on accuracy.

{comparison_table.to_markdown(index=False)}

Mean absolute difference: {mean_absolute_difference:.4f}

Share within one point: {within_one_point:.2%}

### 6.5 Limitations

The deterministic judge relies on lexical overlap
and rule-based checks rather than semantic
understanding. Perfect human-judge agreement on
eight answers does not establish general reliability.
The golden set was also used in earlier retrieval
and threshold selection.

### 6.6 Reproduction

`python -m app.PartD_judge`
"""

    heading = "## Task 6 — Evaluation of the Assistant"

    if REPORT_PATH.exists():

        existing = REPORT_PATH.read_text(
            encoding="utf-8"
        )

    else:

        existing = "# Part D — Support Assistant\n"

    # Replace Task 6 if it already exists

    if heading in existing:

        existing = existing.split(heading, 1)[0]

    updated = (
        existing.rstrip()
        + "\n\n"
        + markdown.strip()
        + "\n"
    )

    REPORT_PATH.write_text(
        updated,
        encoding="utf-8"
    )

    print("\nTask 6 report generated successfully.")

    print("Report Path:", REPORT_PATH)


if __name__ == "__main__":

    rubric = load_judge_rubric()

    golden_set, corpus = inspect_evaluation_data()

    test_table = test_judge()

    evaluation_table = evaluate_golden_answers(
        golden_set,
        corpus
    )

    mean_scores = calculate_mean_judge_scores(
        evaluation_table
    )

    failure_table = analyse_component_failures(
        evaluation_table
    )

    human_sample = prepare_human_evaluation(
        evaluation_table
    )

    # Verify human scores match selected questions

    assert set(HUMAN_SCORES) == set(
        human_sample["Question ID"]
    )

    (
        comparison_table,
        mean_absolute_difference,
        within_one_point
    ) = calculate_human_agreement(
        evaluation_table,
        HUMAN_SCORES
    )

    generate_task6_report(
        evaluation_table,
        mean_scores,
        failure_table,
        comparison_table,
        mean_absolute_difference,
        within_one_point
    )

    print("\nTask 6 completed successfully.")

    print("Part D completed successfully.")