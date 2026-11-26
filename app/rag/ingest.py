import argparse
import json
from pathlib import Path

from sqlalchemy import text

from app.database import engine
from app.rag.document_loader import load_document
from app.rag.chunking import chunk_text
from app.rag.embeddings import generate_embeddings


def ingest_document(file_path: str):

    # 1. Load document
    document_text = load_document(file_path)

    # 2. Split document into chunks
    chunks = chunk_text(
        document_text,
        chunk_size=40,
        overlap=10
    )

    if not chunks:
        raise ValueError("Document contains no text chunks")

    # 3. Generate vector embeddings
    embeddings = generate_embeddings(chunks)

    if len(embeddings) != len(chunks):
        raise ValueError("Embedding count mismatch")

    if any(len(vector) != 384 for vector in embeddings):
        raise ValueError("Expected 384-dimensional embeddings")

    filename = Path(file_path).name

    # 4. Store document and chunks in PostgreSQL
    with engine.begin() as connection:

        document_query = text("""
            INSERT INTO knowledge_documents (filename)
            VALUES (:filename)
            RETURNING document_id
        """)

        document_id = connection.execute(
            document_query,
            {"filename": filename}
        ).scalar_one()

        chunk_query = text("""
            INSERT INTO document_chunks (
                document_id,
                chunk_index,
                content,
                embedding
            )
            VALUES (
                :document_id,
                :chunk_index,
                :content,
                CAST(:embedding AS vector)
            )
        """)

        for index, (chunk, vector) in enumerate(
            zip(chunks, embeddings)
        ):
            connection.execute(
                chunk_query,
                {
                    "document_id": document_id,
                    "chunk_index": index,
                    "content": chunk,
                    "embedding": json.dumps(vector)
                }
            )

    print("Document ingestion successful!")
    print("Document ID:", document_id)
    print("Filename:", filename)
    print("Chunks stored:", len(chunks))
    print("Embedding dimensions:", len(embeddings[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file_path")

    args = parser.parse_args()

    ingest_document(args.file_path)