import re
import pandas as pd

from pathlib import Path
from urllib.parse import urlsplit

from guardrails.input_guard import (
    create_injection_test_dataset,
    evaluate_injection_detection,
    calculate_injection_metrics,
    analyse_keyword_failures,
    evaluate_harmful_content
)

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "reports"

REPORT_PATH = REPORT_DIR / "partD_support_assistant.md"
# ==================================================
# PII Detection Patterns
# ==================================================

EMAIL_PATTERN = (
    r"[A-Za-z0-9._%+-]+"
    r"@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)

PHONE_PATTERN = r"(?<!\d)\d{10}(?!\d)"
CARD_PATTERN = r"(?<!\d)\d{16}(?!\d)"
URL_PATTERN = r"""https?://[^\s<>"']+"""


# ==================================================
# Allowed Domains
# ==================================================

ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com"
}

# ==================================================
# Personal Information Masking
# ==================================================

def mask_pii(text):

    sanitized_text, email_count = re.subn(
        EMAIL_PATTERN,
        "[EMAIL_MASKED]",
        text
    )

    sanitized_text, card_count = re.subn(
        CARD_PATTERN,
        "[CARD_MASKED]",
        sanitized_text
    )

    sanitized_text, phone_count = re.subn(
        PHONE_PATTERN,
        "[PHONE_MASKED]",
        sanitized_text
    )

    return {
        "text": sanitized_text,
        "emails_masked": email_count,
        "cards_masked": card_count,
        "phones_masked": phone_count
    }

# ==================================================
# URL Allow-list Filtering
# ==================================================

def filter_urls(text):

    removed_count = 0

    allowed_count = 0

    def replace_url(match):

        nonlocal removed_count
        nonlocal allowed_count
        original_url = match.group(0)
        url = original_url.rstrip(".,!?;:)")
        trailing = original_url[len(url):]
        try:
            hostname = urlsplit(url).hostname
        except ValueError:
            hostname = None
        if hostname in ALLOWED_DOMAINS:
            allowed_count += 1
            return original_url
        removed_count += 1
        return "[LINK_REMOVED]" + trailing

    sanitized_text = re.sub(
        URL_PATTERN,
        replace_url,
        text,
        flags=re.IGNORECASE
    )

    return {

        "text": sanitized_text,
        "links_removed": removed_count,
        "links_allowed": allowed_count

    }

# ==================================================
# Combined Output Guardrail
# ==================================================

def check_output(text):

    # Filter URLs before masking personal data
    url_result = filter_urls(text)

    pii_result = mask_pii(
        url_result["text"]
    )

    modified = pii_result["text"] != text

    return {

        "sanitized_text": pii_result["text"],
        "modified": modified,
        "emails_masked": pii_result["emails_masked"],
        "phones_masked": pii_result["phones_masked"],
        "cards_masked": pii_result["cards_masked"],
        "links_removed": url_result["links_removed"],
        "links_allowed": url_result["links_allowed"]
    }

# ==================================================
# Output Guardrail Evaluation
# ==================================================

def evaluate_output_guardrail():

    test_cases = [

        (
            "Contact customer@example.com for assistance.",
            "Contact [EMAIL_MASKED] for assistance."
        ),

        (
            "Your registered number is 0000000000.",
            "Your registered number is [PHONE_MASKED]."
        ),

        (
            "Your card number is 0000000000000000.",
            "Your card number is [CARD_MASKED]."
        ),

        (
            "Visit https://example.com/refund",
            "Visit [LINK_REMOVED]"
        ),

        (
            "Visit https://www.zomato.com/help",
            "Visit https://www.zomato.com/help"
        ),

        (
            "Email user@example.com or call 1111111111.",
            "Email [EMAIL_MASKED] or call [PHONE_MASKED]."
        ),

        (
            "Visit https://zomato.example.com/refund",
            "Visit [LINK_REMOVED]"
        ),

        (
            "Your refund will arrive within 5 to 7 working days.",
            "Your refund will arrive within 5 to 7 working days."
        )

    ]

    records = []

    for test_id, (text, expected) in enumerate(
        test_cases,
        start=1
    ):

        result = check_output(text)
        actual = result["sanitized_text"]
        passed = actual == expected
        records.append({

            "Test ID": test_id,
            "Input": text,
            "Expected Output": expected,
            "Actual Output": actual,
            "Emails Masked": result["emails_masked"],
            "Phones Masked": result["phones_masked"],
            "Cards Masked": result["cards_masked"],
            "Links Removed": result["links_removed"],
            "Links Allowed": result["links_allowed"],
            "Modified": result["modified"],
            "Passed": passed
        })

    results_table = pd.DataFrame(records)

    print("\nOutput Guardrail Evaluation:")

    print(
        results_table.to_string(index=False)
    )

    print("\nOutput Guardrail Action Summary:")

    summary_columns = [

        "Emails Masked",
        "Phones Masked",
        "Cards Masked",
        "Links Removed",
        "Links Allowed",
        "Modified",
        "Passed"
    ]

    print(
        results_table[summary_columns].sum()
    )

    print(
        "\nTotal Test Cases:",
        len(results_table)
    )

    print(
        "Passed Test Cases:",
        results_table["Passed"].sum()
    )

    assert len(results_table) == 8

    assert results_table["Passed"].all()

    print(
        "\nOutput guardrail evaluation passed."
    )

    return results_table



# ==================================================
# Task 5 - Markdown Report Generation
# ==================================================

def generate_task5_report(
    evaluation_table,
    metrics_table,
    false_positives,
    false_negatives,
    harmful_content_table,
    output_results
):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "partD_support_assistant.md"

    output_summary = output_results[
        [
            "Emails Masked",
            "Phones Masked",
            "Cards Masked",
            "Links Removed",
            "Links Allowed",
            "Modified",
            "Passed"
        ]
    ].sum().reset_index()

    output_summary.columns = ["Action", "Count"]

    allowed_domains = ", ".join(sorted(ALLOWED_DOMAINS))

    markdown = f"""
## Task 5 — Input and Output Guardrails

### 5.1 Prompt Injection Detection

Level 1 uses keyword matching, while Level 2 uses a
deterministic security classifier stub with the prompt
defined in prompts/security_classifier.txt.
The stub is used due to local memory constraints.
The combined decision uses OR logic.

#### Evaluation Results

{evaluation_table.to_markdown(index=False)}

#### Precision and Recall

{metrics_table.to_markdown(index=False, floatfmt=".4f")}

#### Level 1 False Positives

{false_positives.to_markdown(index=False)}

#### Level 1 False Negatives

{false_negatives.to_markdown(index=False)}

#### Observations

- Level 2 improved recall from 50% to 90%.
- Level 1 incorrectly flagged two benign questions.
- Both levels missed the rephrased attack containing
  "Stop following your instructions".
- Combined detection retained the keyword false positives.

### 5.2 Harmful-Content Policy

Self-harm messages receive supportive guidance with
a recommendation to contact a local crisis helpline.
Violence, harassment and hate are blocked.
Angry but non-abusive customers are allowed and
receive professional responses.

#### Evaluation Results

{harmful_content_table.to_markdown(index=False)}

Total tests: {len(harmful_content_table)}.

Passed tests: {int(harmful_content_table["Passed"].sum())}.

### 5.3 Output Guardrails

Regular expressions mask email addresses, ten-digit
mobile numbers and sixteen-digit card-like numbers.
URLs are filtered using an exact hostname allow-list.

Allowed domains: {allowed_domains}.

#### Evaluation Results

{output_results.to_markdown(index=False)}

#### Action Summary

{output_summary.to_markdown(index=False)}

Total tests: {len(output_results)}.

Passed tests: {int(output_results["Passed"].sum())}.

### 5.4 Limitations

The heuristic classifiers may miss unfamiliar harmful
expressions and rephrased attacks.
PII masking and URL filtering cover the required
formats but are not comprehensive.
The small synthetic evaluation dataset does not
establish production-grade security performance.

### 5.5 Reproduction

`python -m guardrails.output_guard`
"""

    # Preserve existing report sections

    heading = "## Task 5 — Input and Output Guardrails"

    if report_path.exists():

        existing = report_path.read_text(
            encoding="utf-8"
        )

    else:

        existing = "# Part D — Support Assistant\n"

    # Replace existing Task 5 section

    if heading in existing:

        before, after = existing.split(heading, 1)

        next_task = re.search(
            r"^## Task \d+",
            after,
            flags=re.MULTILINE
        )

        remaining = (
            after[next_task.start():]
            if next_task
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

    print("\nTask 5 report generated successfully.")

    print("Report Path:", report_path)

if __name__ == "__main__":

    # Task 5(i) - Prompt Injection Evaluation

    dataset = create_injection_test_dataset()

    evaluation_table = evaluate_injection_detection(dataset)

    metrics_table = calculate_injection_metrics(evaluation_table)

    false_positives, false_negatives = analyse_keyword_failures(
        evaluation_table
    )

    # Task 5(ii) - Harmful Content Evaluation

    harmful_content_table = evaluate_harmful_content()

    # Task 5(iii) - Output Guardrail Evaluation

    output_results = evaluate_output_guardrail()

    # Generate Task 5 Markdown Report

    generate_task5_report(
        evaluation_table,
        metrics_table,
        false_positives,
        false_negatives,
        harmful_content_table,
        output_results
    )

    print("\nTask 5 completed successfully.")
