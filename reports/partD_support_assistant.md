# Part D — Support Assistant

## Task 1 — Prompt-Engineered Ticket Triage

### 1. Objective

Classify customer support complaints into exactly
one of six predefined categories using zero-shot
and few-shot prompt templates.

### 2. Model Selection and Hardware Limitation

The deterministic keyword-based language model
fallback was selected because the development
machine had 7.83 GB of total RAM, only 0.53 GB
of available RAM at assessment, and no CUDA support.

This fallback is explicitly permitted by the
assignment dependency table.

Model identifier: `deterministic_keyword_stub`.

The stub uses fixed keyword rules and deterministic
tie-breaking. No model training or sampling is
performed.

The same callable interface is retained for future
replacement with a pretrained language model.

### 3. Dataset Summary

| Parameter | Value |
|---|---:|
| Total tickets | 600 |
| Distinct complaint texts | 172 |
| Number of categories | 6 |
| Missing values | 0 |
| Evaluation tickets | 100 |
| Distinct evaluation texts | 78 |
| Distinct unused complaint texts | 94 |
| Random seed | 42 |

### 4. Category Distribution

| Category        |   Count |
|:----------------|--------:|
| wrong_item      |     109 |
| payment_failure |     103 |
| refund          |     101 |
| account         |      97 |
| delivery_delay  |      96 |
| food_quality    |      94 |

### 5. Evaluation Sample Distribution

| Category        |   Count |
|:----------------|--------:|
| payment_failure |      23 |
| wrong_item      |      18 |
| delivery_delay  |      18 |
| food_quality    |      15 |
| account         |      13 |
| refund          |      13 |

Both prompts were evaluated using the same 100
tickets selected with:

`tickets.sample(100, random_state=42)`

### 6. Prompt Engineering

The following prompt templates were created:

- prompts/triage_zero_shot.txt
- prompts/triage_few_shot.txt

Both prompts contain an explicit role, task,
six allowed labels, classification constraints
and a JSON output schema containing exactly
one key named category.

The few-shot prompt additionally contains six
worked examples, one per category.

### 7. Leakage Prevention

Few-shot examples were selected only from complaint
texts absent from the evaluation dataset.

Text-disjointness was verified using a set-based
assertion rather than ticket IDs.

The selected examples were:

|   ticket_id | text                                                        | category        |
|------------:|:------------------------------------------------------------|:----------------|
|           8 | want to delete my account please help                       | account         |
|          21 | food arrived after an hour this is the third time           | delivery_delay  |
|         174 | the food was cold and stale very disappointed               | food_quality    |
|         112 | payment failed twice on UPI                                 | payment_failure |
|          19 | how do I get a refund for cancelled order very disappointed | refund          |
|         176 | half of the items are missing order placed yesterday        | wrong_item      |

Text-disjointness verification: Passed.

### 8. JSON Output Validation

Responses were parsed using json.loads and
validated against the required output schema.

Invalid JSON, unknown categories, additional keys
and non-string categories were counted as errors.

All 10 JSON validation unit tests passed.

### 9. Overall Performance Comparison

| Prompt    |   Tickets Evaluated |   Accuracy |   Accuracy (%) |   Invalid Outputs |   Invalid Output Rate (%) |
|:----------|--------------------:|-----------:|---------------:|------------------:|--------------------------:|
| Zero-shot |                 100 |     0.8600 |        86.0000 |                 0 |                    0.0000 |
| Few-shot  |                 100 |     0.8600 |        86.0000 |                 0 |                    0.0000 |

### 10. Zero-Shot Per-Class Metrics

| Category        |   Precision |   Recall |   Support |
|:----------------|------------:|---------:|----------:|
| account         |      0.4815 |   1.0000 |        13 |
| delivery_delay  |      1.0000 |   0.7222 |        18 |
| food_quality    |      1.0000 |   0.7333 |        15 |
| payment_failure |      1.0000 |   1.0000 |        23 |
| refund          |      1.0000 |   1.0000 |        13 |
| wrong_item      |      1.0000 |   0.7222 |        18 |

### 11. Zero-Shot Confusion Matrix

Rows represent actual categories and columns
represent predicted categories.

| Actual          |   account |   delivery_delay |   food_quality |   payment_failure |   refund |   wrong_item |
|:----------------|----------:|-----------------:|---------------:|------------------:|---------:|-------------:|
| account         |        13 |                0 |              0 |                 0 |        0 |            0 |
| delivery_delay  |         5 |               13 |              0 |                 0 |        0 |            0 |
| food_quality    |         4 |                0 |             11 |                 0 |        0 |            0 |
| payment_failure |         0 |                0 |              0 |                23 |        0 |            0 |
| refund          |         0 |                0 |              0 |                 0 |       13 |            0 |
| wrong_item      |         5 |                0 |              0 |                 0 |        0 |           13 |

Invalid outputs by actual category:

| actual_category   |   Invalid Count |
|:------------------|----------------:|
| account           |               0 |
| delivery_delay    |               0 |
| food_quality      |               0 |
| payment_failure   |               0 |
| refund            |               0 |
| wrong_item        |               0 |

### 12. Few-Shot Per-Class Metrics

| Category        |   Precision |   Recall |   Support |
|:----------------|------------:|---------:|----------:|
| account         |      0.4815 |   1.0000 |        13 |
| delivery_delay  |      1.0000 |   0.7222 |        18 |
| food_quality    |      1.0000 |   0.7333 |        15 |
| payment_failure |      1.0000 |   1.0000 |        23 |
| refund          |      1.0000 |   1.0000 |        13 |
| wrong_item      |      1.0000 |   0.7222 |        18 |

### 13. Few-Shot Confusion Matrix

Rows represent actual categories and columns
represent predicted categories.

| Actual          |   account |   delivery_delay |   food_quality |   payment_failure |   refund |   wrong_item |
|:----------------|----------:|-----------------:|---------------:|------------------:|---------:|-------------:|
| account         |        13 |                0 |              0 |                 0 |        0 |            0 |
| delivery_delay  |         5 |               13 |              0 |                 0 |        0 |            0 |
| food_quality    |         4 |                0 |             11 |                 0 |        0 |            0 |
| payment_failure |         0 |                0 |              0 |                23 |        0 |            0 |
| refund          |         0 |                0 |              0 |                 0 |       13 |            0 |
| wrong_item      |         5 |                0 |              0 |                 0 |        0 |           13 |

Invalid outputs by actual category:

| actual_category   |   Invalid Count |
|:------------------|----------------:|
| account           |               0 |
| delivery_delay    |               0 |
| food_quality      |               0 |
| payment_failure   |               0 |
| refund            |               0 |
| wrong_item        |               0 |

### 14. Impact of Few-Shot Examples

The number of changed predictions between the
zero-shot and few-shot prompts was
0 out of 100.

The accuracy difference was
0.0000 percentage points.

The deterministic fallback classifies the final
customer complaint using fixed keyword rules.
It does not perform in-context learning from the
worked examples.

Consequently, identical results are expected
under this implementation. These results do not
establish whether few-shot prompting would improve
the performance of an actual instruction-tuned
language model.

### 15. Limitations

- The classifier relies on manually defined keywords.
- It cannot reliably understand unseen paraphrases.
- Keyword overlap may cause incorrect classifications.
- Ties are resolved using dictionary insertion order.
- Complaints without matching keywords default to account.
- The deterministic stub does not demonstrate
  genuine LLM in-context learning.
- Zero invalid outputs would reflect the stub's
  controlled JSON generation rather than an LLM's
  ability to follow structured output instructions.

### 16. Conclusion

The ticket triage pipeline implements both prompt
templates, leakage-free example selection,
deterministic classification, structured JSON
validation and the required multiclass evaluation
protocol.

The permitted deterministic fallback was used
due to the available hardware limitations.

## Task 2 — Retrieval Index

### 2.1 Retrieval Corpus

The retrieval corpus was constructed from
`data/raw/help_center.json`, containing 18 unique
customer support policy documents.

Each document was indexed using the format:

`<doc_id>: <text>`

Including the policy identifier enables retrieval
using both natural language questions and explicit
policy references.

The two-letter policy category following ZPOL-
was extracted and stored as metadata.

| Category   |   Document Count |
|:-----------|-----------------:|
| RF         |                3 |
| DL         |                2 |
| PY         |                2 |
| AC         |                2 |
| QL         |                2 |
| PR         |                2 |
| SF         |                2 |
| RP         |                2 |
| GC         |                1 |

### 2.2 Document Length Analysis

| Document Format           |   Maximum Length |   Chunk Size |
|:--------------------------|-----------------:|-------------:|
| Policy text only          |              130 |          300 |
| Document ID + policy text |              142 |          300 |

The longest original policy contained
130 characters.

The longest indexed policy contained
142 characters.

Both lengths were below the configured chunk
size of 300 characters.

### 2.3 Recursive Character Chunking

A RecursiveCharacterTextSplitter was configured
with a chunk size of 300 characters and zero
chunk overlap.

| doc_id     |   text_length |   indexed_length |   original_chunks |   indexed_chunks |
|:-----------|--------------:|-----------------:|------------------:|-----------------:|
| ZPOL-RF-01 |           114 |              126 |                 1 |                1 |
| ZPOL-RF-02 |           130 |              142 |                 1 |                1 |
| ZPOL-RF-03 |           107 |              119 |                 1 |                1 |
| ZPOL-DL-01 |           119 |              131 |                 1 |                1 |
| ZPOL-DL-02 |           116 |              128 |                 1 |                1 |
| ZPOL-PY-01 |           110 |              122 |                 1 |                1 |
| ZPOL-PY-02 |            61 |               73 |                 1 |                1 |
| ZPOL-AC-01 |           100 |              112 |                 1 |                1 |
| ZPOL-AC-02 |            93 |              105 |                 1 |                1 |
| ZPOL-QL-01 |           108 |              120 |                 1 |                1 |
| ZPOL-QL-02 |           125 |              137 |                 1 |                1 |
| ZPOL-PR-01 |            78 |               90 |                 1 |                1 |
| ZPOL-PR-02 |            85 |               97 |                 1 |                1 |
| ZPOL-SF-01 |           110 |              122 |                 1 |                1 |
| ZPOL-SF-02 |           103 |              115 |                 1 |                1 |
| ZPOL-GC-04 |            94 |              106 |                 1 |                1 |
| ZPOL-RP-07 |           105 |              117 |                 1 |                1 |
| ZPOL-RP-09 |            89 |              101 |                 1 |                1 |

- Original documents: 18
- Original text chunks: 18
- Indexed text chunks: 18

All 18 documents remained single chunks in
both formats.

Further splitting would unnecessarily separate
policy conditions, exceptions and outcomes,
potentially reducing retrieval quality.

Therefore, one complete policy document was
treated as one retrieval chunk.

### 2.4 Sentence Embeddings

The sentence-transformers/all-MiniLM-L6-v2
embedding model was executed locally on CPU.

The same embedding model was used for both
documents and queries.

Embedding normalisation was enabled.

| Parameter              | Value                                  |
|:-----------------------|:---------------------------------------|
| Embedding model        | sentence-transformers/all-MiniLM-L6-v2 |
| Number of documents    | 18                                     |
| Embedding dimension    | 384                                    |
| Embedding shape        | (18, 384)                              |
| Data type              | float32                                |
| Minimum vector norm    | 0.9999999404                           |
| Maximum vector norm    | 1.0000001192                           |
| Maximum norm deviation | 1.1920928955e-07                       |
| Collection name        | zomato_policies                        |
| Collection count       | 18                                     |
| Distance metric        | Cosine                                 |

All document embedding vectors satisfied the
required unit-length tolerance of 1e-6.

The embedding dimension was verified as 384.

No TF-IDF fallback was required.

### 2.5 Persistent ChromaDB Collection

The embeddings, document identifiers, indexed
policy texts and category metadata were stored
in a persistent ChromaDB collection.

Collection name: zomato_policies

Persistence directory: chroma_store/

Distance metric: Cosine

The collection contained 18
policy documents.

ChromaDB returns cosine distance rather than
cosine similarity.

Cosine similarity was calculated using:

`similarity = 1 - distance`

### 2.6 Metadata-Filtered Retrieval

Query: When will I receive my refund?

Metadata filter: category = RF

| doc_id     | category   | document                                                                                                                                       |   cosine_distance |   cosine_similarity |
|:-----------|:-----------|:-----------------------------------------------------------------------------------------------------------------------------------------------|------------------:|--------------------:|
| ZPOL-RF-01 | RF         | ZPOL-RF-01: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app.                 |          0.421913 |            0.578087 |
| ZPOL-RF-02 | RF         | ZPOL-RF-02: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. |          0.516742 |            0.483258 |
| ZPOL-RF-03 | RF         | ZPOL-RF-03: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value.                        |          0.628078 |            0.371922 |

All three retrieved documents belonged to the
refund category.

The highest-ranked document was
ZPOL-RF-01, with a cosine
similarity of
0.578087.

The metadata-filtered query successfully
restricted retrieval to refund policies.

### 2.7 Reproducibility

The generated chroma_store directory is
excluded from Git using .gitignore.

The retrieval index can be rebuilt from the
project root using:

    python -m scripts.partD_build_index

### 2.8 Validation Summary

| Validation Check | Status |
|---|---|
| 18 unique policy documents | Passed |
| Document identifier included | Passed |
| Category metadata extraction | Passed |
| Maximum document length analysis | Passed |
| One chunk per document | Passed |
| Embedding dimension of 384 | Passed |
| Unit-length embedding assertion | Passed |
| Persistent ChromaDB collection | Passed |
| Cosine distance configuration | Passed |
| Collection count of 18 | Passed |
| Metadata-filtered query | Passed |

### 2.9 Conclusion

All retrieval index validation assertions passed.

The retrieval corpus contains 18 complete policy
documents represented by normalised
384-dimensional sentence embeddings.

The persistent cosine-based vector store is
ready for dense, BM25, hybrid and cross-encoder
retrieval evaluation in Task 3.
