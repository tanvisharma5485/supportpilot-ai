from app.rag.chunking import chunk_text


def test_document_chunking():
    text = "Customers can request refunds within seven days."

    chunks = chunk_text(
        text,
        chunk_size=20,
        overlap=5
    )

    assert len(chunks) > 0
    assert "refunds" in " ".join(chunks).lower()
