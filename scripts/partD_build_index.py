
from app.PartD_retrieval import (
    inspect_help_center,
    prepare_corpus,
    analyse_document_lengths,
    verify_document_chunking,
    generate_embeddings,
    build_chroma_collection,
    demonstrate_filtered_query,
    generate_task2_report
)


def main():

    documents = inspect_help_center()

    corpus = prepare_corpus(documents)

    length_summary = analyse_document_lengths(
        corpus
    )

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

    generate_task2_report(
        corpus,
        length_summary,
        chunk_summary,
        embeddings,
        collection,
        query_results
    )

    print("\nTask 2 completed successfully.")


if __name__ == "__main__":

    main()
