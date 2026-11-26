import argparse
import json

from sqlalchemy import text

from app.database import engine
from app.rag.embeddings import generate_embeddings


def semantic_search(query: str, top_k: int = 3):

    if not query.strip():
        raise ValueError("Search query cannot be empty")

    if top_k < 1 or top_k > 20:
        raise ValueError("top_k must be between 1 and 20")

    # Step 1: Convert the question into an embedding
    query_embedding = generate_embeddings([query])[0]

    if len(query_embedding) != 384:
        raise ValueError("Expected 384-dimensional embedding")

    # Step 2: Find similar document chunks in PostgreSQL
    sql_query = text("""
        SELECT
            dc.chunk_id,
            dc.document_id,
            dc.chunk_index,
            dc.content,
            kd.filename,

            1 - (
                dc.embedding <=>
                CAST(:query_embedding AS vector)
            ) AS similarity

        FROM document_chunks dc

        JOIN knowledge_documents kd
          ON dc.document_id = kd.document_id

        WHERE dc.embedding IS NOT NULL

        ORDER BY
            dc.embedding <=>
            CAST(:query_embedding AS vector)

        LIMIT :top_k
    """)

    with engine.connect() as connection:
        result = connection.execute(
            sql_query,
            {
                "query_embedding": json.dumps(query_embedding),
                "top_k": top_k
            }
        )

        results = [
            dict(row)
            for row in result.mappings().all()
        ]

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("query", type=str)

    parser.add_argument(
        "--top-k",
        type=int,
        default=3
    )

    args = parser.parse_args()

    results = semantic_search(
        args.query,
        args.top_k
    )

    if not results:
        print("No document embeddings found.")

    for index, result in enumerate(results, start=1):

        print(f"\n--- Match {index} ---")
        print("Document:", result["filename"])
        print("Chunk ID:", result["chunk_id"])
        print(
            "Similarity:",
            round(result["similarity"], 4)
        )
        print("Content:", result["content"])