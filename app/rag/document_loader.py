from pathlib import Path
from pypdf import PdfReader

def load_document(file_path: str) -> str:

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Document not found: {file_path}"
        )

    extension = path.suffix.lower()

    if extension == ".txt":
        text = path.read_text(encoding="utf-8-sig")

    elif extension == ".pdf":
        reader = PdfReader(path)

        pages = []

        for page in reader.pages:
            page_text = page.extract_text() or ""
            pages.append(page_text)

        text = "\\n\\n".join(pages)

    else:
        raise ValueError(
            "Unsupported file type. Only TXT and PDF allowed."
        )

    if not text.strip():
        raise ValueError(
            "No extractable text found in document."
        )

    return text.strip()