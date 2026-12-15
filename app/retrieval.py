import json
from pathlib import Path

import re
import pandas as pd

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)


import numpy as np
import chromadb

from functools import lru_cache
from sentence_transformers import SentenceTransformer


# ==================================================
# Project Paths
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"

RAW_DIR = DATA_DIR / "raw"

REPORT_DIR = BASE_DIR / "reports"

CHROMA_DIR = BASE_DIR / "chroma_store"

HELP_CENTER_PATH = RAW_DIR / "help_center.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EMBEDDING_DIM = 384

COLLECTION_NAME = "zomato_policies"

CHUNK_SIZE = 300

# ==================================================
# Inspect Help Centre Dataset
# ==================================================

def inspect_help_center():

    with open(
        HELP_CENTER_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        documents = json.load(file)

    print("\nHelp Centre File:")

    print(HELP_CENTER_PATH)

    print("\nJSON Data Type:")

    print(type(documents).__name__)

    print("\nNumber of Top-Level Elements:")

    print(len(documents))

    if isinstance(documents, list):

        print("\nFirst Three Documents:")

        print(
            json.dumps(
                documents[:3],
                indent=4,
                ensure_ascii=False
            )
        )

        if documents:

            print("\nDocument Keys:")

            print(list(documents[0].keys()))

    elif isinstance(documents, dict):

        print("\nTop-Level Keys:")

        print(list(documents.keys()))

        print("\nSample Content:")

        print(
            json.dumps(
                documents,
                indent=4,
                ensure_ascii=False
            )[:2000]
        )

    return documents

# ==================================================
# Prepare Retrieval Corpus
# ==================================================

def prepare_corpus(documents):

    records = []

    assert isinstance(documents, list)

    assert len(documents) == 18

    for document in documents:

        doc_id = document["doc_id"]

        text = document["text"]

        assert isinstance(doc_id, str)

        assert isinstance(text, str)

        assert text.strip()

        assert re.fullmatch(
            r"ZPOL-[A-Z]{2}-\d{2}",
            doc_id
        )

        # Extract policy category
        category = doc_id.split("-")[1]

        # Combine document ID and policy text
        indexed_text = f"{doc_id}: {text}"

        records.append({

            "doc_id": doc_id,

            "category": category,

            "text": text,

            "indexed_text": indexed_text,

            "text_length": len(text),

            "indexed_length": len(indexed_text)

        })

    corpus = pd.DataFrame(records)

    assert corpus["doc_id"].is_unique

    assert corpus["indexed_text"].is_unique

    assert corpus.isna().sum().sum() == 0

    print("\nRetrieval Corpus:")

    print(corpus.to_string(index=False))

    print("\nCorpus Shape:", corpus.shape)

    print("\nPolicy Category Distribution:")

    print(corpus["category"].value_counts())

    print("\nCorpus validation passed.")

    return corpus


# ==================================================
# Document Length Analysis
# ==================================================

def analyse_document_lengths(corpus):

    max_text_length = int(
        corpus["text_length"].max()
    )

    max_indexed_length = int(
        corpus["indexed_length"].max()
    )

    length_summary = pd.DataFrame({

        "Document Format": [
            "Policy text only",
            "Document ID + policy text"
        ],

        "Maximum Length": [
            max_text_length,
            max_indexed_length
        ],

        "Chunk Size": [
            CHUNK_SIZE,
            CHUNK_SIZE
        ]

    })

    print("\nDocument Length Summary:")

    print(
        length_summary.to_string(
            index=False
        )
    )

    assert max_text_length <= CHUNK_SIZE

    assert max_indexed_length <= CHUNK_SIZE

    print("\nLongest Original Policy:")

    print(
        corpus.loc[
            corpus["text_length"].idxmax(),
            ["doc_id", "text", "text_length"]
        ]
    )

    print("\nLongest Indexed Policy:")

    print(
        corpus.loc[
            corpus["indexed_length"].idxmax(),
            ["doc_id", "indexed_text", "indexed_length"]
        ]
    )

    return length_summary


# ==================================================
# Recursive Character Chunking
# ==================================================

def verify_document_chunking(corpus):

    splitter = RecursiveCharacterTextSplitter(

        chunk_size=CHUNK_SIZE,

        chunk_overlap=0,

        length_function=len

    )

    records = []

    for row in corpus.itertuples(index=False):

        original_chunks = splitter.split_text(
            row.text
        )

        indexed_chunks = splitter.split_text(
            row.indexed_text
        )

        # Each document must remain one chunk

        assert len(original_chunks) == 1

        assert len(indexed_chunks) == 1

        # Verify that no content was lost

        assert original_chunks[0] == row.text

        assert indexed_chunks[0] == row.indexed_text

        records.append({

            "doc_id": row.doc_id,

            "text_length": row.text_length,

            "indexed_length": row.indexed_length,

            "original_chunks": len(original_chunks),

            "indexed_chunks": len(indexed_chunks)

        })

    chunk_summary = pd.DataFrame(records)

    print("\nDocument Chunking Summary:")

    print(
        chunk_summary.to_string(
            index=False
        )
    )

    total_original_chunks = int(
        chunk_summary["original_chunks"].sum()
    )

    total_indexed_chunks = int(
        chunk_summary["indexed_chunks"].sum()
    )

    print(
        "\nTotal Original Documents:",
        len(corpus)
    )

    print(
        "Total Original Text Chunks:",
        total_original_chunks
    )

    print(
        "Total Indexed Text Chunks:",
        total_indexed_chunks
    )

    assert total_original_chunks == 18

    assert total_indexed_chunks == 18

    print("\nChunking verification passed.")

    return chunk_summary

# ==================================================
# Load Sentence Embedding Model
# ==================================================

@lru_cache(maxsize=1)
def load_embedding_model():

    print("\nLoading embedding model:", MODEL_NAME)

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    dimension = model.get_sentence_embedding_dimension()

    print("Embedding Dimension:", dimension)

    assert dimension == EMBEDDING_DIM

    print("Embedding model loaded successfully.")

    return model

# ==================================================
# Generate Normalised Embeddings
# ==================================================

def generate_embeddings(texts):

    model = load_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=4,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    assert embeddings.shape == (
        len(texts),
        EMBEDDING_DIM
    )

    assert np.isfinite(embeddings).all()

    norms = np.linalg.norm(
        embeddings,
        axis=1
    )

    assert np.allclose(
        norms,
        1.0,
        atol=1e-6,
        rtol=0
    )

    print("\nEmbedding Shape:", embeddings.shape)

    print("Embedding Data Type:", embeddings.dtype)

    print("Minimum Vector Norm:", norms.min())

    print("Maximum Vector Norm:", norms.max())

    print("Maximum Norm Deviation:",
          np.max(np.abs(norms - 1.0)))

    print("Embedding validation passed.")

    return embeddings

# ==================================================
# Build Persistent ChromaDB Collection
# ==================================================

def build_chroma_collection(corpus, embeddings):

    CHROMA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR)
    )

    # Remove existing collection when rebuilding
    existing_collections = [
        collection.name
        for collection in client.list_collections()
    ]

    if COLLECTION_NAME in existing_collections:

        client.delete_collection(
            name=COLLECTION_NAME
        )

    # Create collection using cosine distance
    collection = client.create_collection(

        name=COLLECTION_NAME,

        configuration={
            "hnsw": {
                "space": "cosine"
            }
        },

        embedding_function=None

    )

    collection.add(

        ids=corpus["doc_id"].tolist(),

        documents=corpus["indexed_text"].tolist(),

        embeddings=embeddings.tolist(),

        metadatas=[
            {"category": category}
            for category in corpus["category"]
        ]

    )

    count = collection.count()

    print("\nChromaDB Path:", CHROMA_DIR)

    print("Collection Name:", collection.name)

    print("Collection Count:", count)

    assert count == len(corpus) == 18

    print("ChromaDB collection created successfully.")

    return collection


# ==================================================
# Metadata-Filtered Query
# ==================================================

def demonstrate_filtered_query(collection):

    question = "When will I receive my refund?"

    query_embedding = generate_embeddings(
        [question]
    )

    results = collection.query(

        query_embeddings=query_embedding.tolist(),

        n_results=3,

        where={
            "category": "RF"
        },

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

        similarity = 1 - distance

        assert metadata["category"] == "RF"

        records.append({

            "doc_id": doc_id,

            "category": metadata["category"],

            "document": document,

            "cosine_distance": distance,

            "cosine_similarity": similarity

        })

    query_results = pd.DataFrame(records)

    assert len(query_results) == 3

    print("\nMetadata-Filtered Query:")

    print(question)

    print("\nQuery Results:")

    print(
        query_results.to_string(index=False)
    )

    print("\nMetadata filtering verification passed.")

    return query_results

# ==================================================
# Generate Task 2 Markdown Report
# ==================================================


# ==================================================
# Generate Task 2 Markdown Report
# ==================================================

def generate_task2_report(
    corpus,
    length_summary,
    chunk_summary,
    embeddings,
    collection,
    query_results
):

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = REPORT_DIR / "partD_support_assistant.md"

    # --------------------------------------------------
    # Embedding statistics
    # --------------------------------------------------

    norms = np.linalg.norm(embeddings, axis=1)

    max_deviation = np.max(np.abs(norms - 1.0))

    embedding_summary = pd.DataFrame({
        "Parameter": [
            "Embedding model",
            "Number of documents",
            "Embedding dimension",
            "Embedding shape",
            "Data type",
            "Minimum vector norm",
            "Maximum vector norm",
            "Maximum norm deviation",
            "Collection name",
            "Collection count",
            "Distance metric"
        ],
        "Value": [
            MODEL_NAME,
            len(corpus),
            EMBEDDING_DIM,
            str(embeddings.shape),
            str(embeddings.dtype),
            f"{norms.min():.10f}",
            f"{norms.max():.10f}",
            f"{max_deviation:.10e}",
            collection.name,
            collection.count(),
            "Cosine"
        ]
    })

    # --------------------------------------------------
    # Category distribution
    # --------------------------------------------------

    category_summary = (
        corpus["category"]
        .value_counts()
        .rename_axis("Category")
        .reset_index(name="Document Count")
    )

    # --------------------------------------------------
    # Markdown content
    # --------------------------------------------------

    markdown = f"""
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

{category_summary.to_markdown(index=False)}

### 2.2 Document Length Analysis

{length_summary.to_markdown(index=False)}

The longest original policy contained
{corpus["text_length"].max()} characters.

The longest indexed policy contained
{corpus["indexed_length"].max()} characters.

Both lengths were below the configured chunk
size of 300 characters.

### 2.3 Recursive Character Chunking

A RecursiveCharacterTextSplitter was configured
with a chunk size of 300 characters and zero
chunk overlap.

{chunk_summary.to_markdown(index=False)}

- Original documents: {len(corpus)}
- Original text chunks: {chunk_summary["original_chunks"].sum()}
- Indexed text chunks: {chunk_summary["indexed_chunks"].sum()}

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

{embedding_summary.to_markdown(index=False)}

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

The collection contained {collection.count()}
policy documents.

ChromaDB returns cosine distance rather than
cosine similarity.

Cosine similarity was calculated using:

`similarity = 1 - distance`

### 2.6 Metadata-Filtered Retrieval

Query: When will I receive my refund?

Metadata filter: category = RF

{query_results.to_markdown(index=False, floatfmt=".6f")}

All three retrieved documents belonged to the
refund category.

The highest-ranked document was
{query_results.iloc[0]["doc_id"]}, with a cosine
similarity of
{query_results.iloc[0]["cosine_similarity"]:.6f}.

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
"""

    # --------------------------------------------------
    # Preserve existing report sections
    # --------------------------------------------------

    if report_path.exists():

        existing = report_path.read_text(
            encoding="utf-8"
        )

    else:

        existing = "# Part D — Support Assistant\n"

    heading = "## Task 2 — Retrieval Index"

    if heading in existing:

        before, after = existing.split(heading, 1)

        next_heading = re.search(
            r"^## Task \d+",
            after,
            flags=re.MULTILINE
        )

        if next_heading:

            remaining = after[next_heading.start():]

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

    # --------------------------------------------------
    # Save Markdown report
    # --------------------------------------------------

    report_path.write_text(
        updated.strip() + "\n",
        encoding="utf-8"
    )

    print("\nTask 2 report generated successfully.")

    print("Report Path:", report_path)




if __name__ == "__main__":

    # Inspect the source JSON

    documents = inspect_help_center()

    # Prepare the retrieval corpus

    corpus = prepare_corpus(documents)

    # Calculate document lengths

    length_summary = analyse_document_lengths(
        corpus
    )

    # Verify document chunking

    chunk_summary = verify_document_chunking(
        corpus
    )

    embeddings = generate_embeddings(
        corpus["indexed_text"].tolist()
    )

    collection = build_chroma_collection(
        corpus,
        embeddings
    )

    query_results = demonstrate_filtered_query(
        collection
    )

    print("\nRetrieval index completed successfully.")