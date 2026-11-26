import json
import hashlib
from functools import lru_cache
from pathlib import Path

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from sqlalchemy import text

from app.database import get_db
from app.rag.chunking import chunk_text


@lru_cache(maxsize=1)
def get_model():
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )


def ingest_s3_document(local_path: Path, bucket: str, key: str):

    # 1. Read the downloaded document
    if local_path.suffix.lower() == ".txt":
        content = local_path.read_text(encoding="utf-8-sig")

    elif local_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(local_path))
        content = "\n".join(
            page.extract_text() or "" for page in reader.pages
        )

    else:
        raise ValueError(
            "Only TXT and PDF files are supported"
        )

    if not content.strip():
        raise ValueError(
            "Document contains no readable text"
        )

    # 2. Generate SHA-256 hash
    file_hash = hashlib.sha256(
        local_path.read_bytes()
    ).hexdigest()

    source_uri = f"s3://{bucket}/{key}"

    # 3. Open PostgreSQL session
    db_generator = get_db()
    db = next(db_generator)

    try:
        # Lock this document's ingestion transaction
        db.execute(
            text(
                "SELECT pg_advisory_xact_lock("
                "hashtextextended(:uri, 0))"
            ),
            {"uri": source_uri}
        )

        # 4. Check if document is already indexed
        existing_hash = db.execute(
            text("""
                SELECT content_sha256
                FROM knowledge_documents
                WHERE source_uri = :uri
                LIMIT 1
            """),
            {"uri": source_uri}
        ).scalar_one_or_none()

        if existing_hash == file_hash:
            print(
                "Document already indexed. Skipping embeddings."
            )
            db.commit()
            return 0

        print("New or updated document detected.")

        # 5. Split document into chunks
        chunks = chunk_text(
            content,
            chunk_size=120,
            overlap=20
        )

        if not chunks:
            raise ValueError("No chunks generated")

        # 6. Generate embeddings
        embeddings = get_model().encode(
            chunks,
            normalize_embeddings=True
        )

        # 7. Remove previously indexed version
        db.execute(
            text("""
                DELETE FROM document_chunks
                WHERE document_id IN (
                    SELECT document_id
                    FROM knowledge_documents
                    WHERE source_uri = :uri
                )
            """),
            {"uri": source_uri}
        )

        db.execute(
            text("""
                DELETE FROM knowledge_documents
                WHERE source_uri = :uri
            """),
            {"uri": source_uri}
        )

        # 8. Insert document metadata with hash
        document_id = db.execute(
            text("""
                INSERT INTO knowledge_documents (
                    filename,
                    source_uri,
                    content_sha256
                )
                VALUES (
                    :filename,
                    :uri,
                    :hash
                )
                RETURNING document_id
            """),
            {
                "filename": Path(key).name,
                "uri": source_uri,
                "hash": file_hash
            }
        ).scalar_one()

        # 9. Store embeddings in pgvector
        for index, (chunk, vector) in enumerate(
            zip(chunks, embeddings)
        ):
            db.execute(
                text("""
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
                """),
                {
                    "document_id": document_id,
                    "chunk_index": index,
                    "content": chunk,
                    "embedding": json.dumps(
                        vector.tolist()
                    )
                }
            )

        # 10. Commit successful ingestion
        db.commit()

        print("Document indexed successfully.")
        print("SHA-256:", file_hash)
        print("Chunks stored:", len(chunks))

        return len(chunks)

    except Exception:
        db.rollback()
        raise

    finally:
        db_generator.close()